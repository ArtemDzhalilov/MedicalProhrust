"""Task-conditioned correction of fixed, training-only GPA directions."""

import copy

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from .alignment import SharedCorrector, gcpa_loss
from .classical import MASKS

MASK = torch.tensor(MASKS)


VARIANTS = ["E1", "E2", "E3", "E4", "NoAlign", "NoTrust", "Anchor", "E5"]
ATTEND = {"E3", "E4", "E5"}


class Fusion(nn.Module):
    def __init__(self, variant, cfg):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.cfg = cfg
        self.variant = variant
        self.project = nn.ModuleList(
            nn.Sequential(
                nn.Dropout(cfg["dropout"]),
                nn.Linear(384, 128),
                nn.GELU(),
                nn.Linear(128, 128, bias=False),
            )
            for _ in range(3)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(128),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(32, 1),
        )
        if variant not in ("E1", "Anchor"):
            self.correct = SharedCorrector(128, hidden_mult=0.5)

        if variant in ATTEND:
            self.attention = nn.Sequential(
                nn.LayerNorm(128), nn.Linear(128, 16), nn.Tanh(), nn.Linear(16, 1)
            )
            self.bias = nn.Parameter(torch.zeros(3))
        if variant == "E5":
            self.private = nn.ModuleList(nn.Linear(384, 1) for _ in range(3))

    def forward(self, x, anchor, mask, auxiliary=False):
        if not mask.any(-1).all():
            raise ValueError("Empty MRI subset")
        x = x.masked_fill(~mask[:, :, None], 0)
        z = torch.stack([net(x[:, j]) for j, net in enumerate(self.project)], 1)
        z = F.normalize(z, dim=-1)
        if self.variant != "E1":
            u = F.normalize(anchor.masked_fill(~mask[:, :, None], 0), dim=-1)
            z = u + self.cfg["residual"] * z
            z = F.normalize(z, dim=-1) if self.variant == "Anchor" else self.correct(z)
        w = mask.float() / mask.sum(1, keepdim=True)
        if self.variant in ATTEND:
            scores = self.attention(z).squeeze(-1) + self.bias
            w = scores.masked_fill(~mask, -torch.inf).softmax(1)
        logits = self.head((w[:, :, None] * z).sum(1)).flatten()
        private = None
        if self.variant == "E5":
            private = torch.cat([m(x[:, j]) for j, m in enumerate(self.private)], 1)
            logits = (logits + (private * w).sum(1)) / 2
        return (logits, z, private) if auxiliary else (logits, z)

    def objective(self, x, anchor, y):
        mask = MASK[-1].expand(len(x), 3)
        if self.variant in ("E4", "E5"):
            mask = MASK[torch.randint(7, (len(x),))]
        logits, z, private = self(x, anchor, mask, auxiliary=True)
        bce = F.binary_cross_entropy_with_logits(logits, y)
        if private is not None:
            per_view = F.binary_cross_entropy_with_logits(
                private, y[:, None].expand_as(private), reduction="none"
            )
            bce = (bce + ((per_view * mask).sum(1) / mask.sum(1)).mean()) / 2
        a = t = bce.new_zeros(())
        if self.variant not in ("E1", "Anchor"):
            target = (
                F.normalize(anchor.masked_fill(~mask[:, :, None], 0), dim=-1)
                .sum(1, keepdim=True)
                .expand_as(z)
            )
            _, a, t = gcpa_loss(z[mask], anchor[mask], target[mask], tau=self.cfg["tau"])
        if self.variant == "NoAlign":
            a = a * 0
        if self.variant == "NoTrust":
            t = t * 0
        return bce + self.cfg["alignment"] * a + self.cfg["trust"] * t, torch.stack(
            [bce, a, t]
        ).detach()


@torch.no_grad()
def predict(net, x, anchor):
    net.eval()
    return torch.stack([net(x, anchor, m.expand(len(x), 3))[0].sigmoid() for m in MASK], 1).numpy()


def score(y, p):
    pos = y.numpy() == 1
    n = pos.sum()
    ranks = rankdata(p[:, :6], axis=0)
    return float((ranks[pos].sum(0).mean() - n * (n + 1) / 2) / (n * (len(y) - n)))


def train(variant, cfg, seed, fit, valid):
    torch.manual_seed(seed)
    net = Fusion(variant, cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best = -np.inf
    history = []
    x, u, y = fit
    for epoch in range(cfg["epochs"]):
        net.train()
        sums = torch.zeros(3)
        for i in torch.randperm(len(x)).split(cfg["batch"]):
            loss, parts = net.objective(x[i], u[i], y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            sums += parts * len(i)
        value = score(valid[2], predict(net, *valid[:2]))
        history.append([*(sums / len(y)).tolist(), value])
        if value > best:
            best, selected, state = value, epoch, copy.deepcopy(net.state_dict())
        elif epoch - selected >= cfg["patience"]:
            break
    net.load_state_dict(state)
    return net, dict(history=history, epoch=selected + 1, validation=best)
