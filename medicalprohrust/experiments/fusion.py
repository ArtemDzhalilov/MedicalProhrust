"""Frozen-feature missing-sequence fusion, adapted to patient classification.

Fresh implementations from the mechanisms of HeMIS (arXiv:1607.05194),
EmbraceNet (1904.09078), ModDrop (1501.00102) and SFusion (2208.12776v2).
No upstream source code is copied. See docs/fusion_implementation.md for scope.
"""

from copy import deepcopy
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SUBSET_MASKS = (
    (True, False, False),
    (False, True, False),
    (False, False, True),
    (True, True, False),
    (True, False, True),
    (False, True, True),
    (True, True, True),
)
SUBSET_NAMES = ("t2w", "hbv", "adc", "t2w+hbv", "t2w+adc", "hbv+adc", "t2w+hbv+adc")


def subset_masks(device=None):
    """The fixed seven nonempty subsets, in registered experiment order."""
    return torch.tensor(SUBSET_MASKS, dtype=torch.bool, device=device)


class FusionClassifier(nn.Module):
    """One binary head for any observed subset of three patient vectors.

    Inputs are already standardized with train-only statistics. Unavailable
    values (including NaN sentinels) never reach learned layers. SFusion has the
    paper's eight pre-LN CE blocks and modal/coordinate softmax MA; projection
    to a small common dimension adapts its feature-map input to patient vectors.
    """

    KINDS = {"concat_mlp", "hemis", "embracenet", "sfusion", "mean_mlp"}

    def __init__(self, kind, input_dim=384, hidden_size=64, dropout=0.2):
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"Unknown fusion kind: {kind}")
        if input_dim < 1 or hidden_size < 1 or not 0 <= dropout < 1:
            raise ValueError("Invalid dimensions or dropout")
        if kind == "sfusion" and hidden_size % 4:
            raise ValueError("SFusion hidden_size must be divisible by four heads")
        self.kind = kind
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.dropout_rate = dropout
        self.config = dict(kind=kind, input_dim=input_dim, hidden_size=hidden_size, dropout=dropout)
        if kind in {"hemis", "embracenet", "sfusion"}:
            self.docking = nn.ModuleList(
                [nn.Sequential(nn.Linear(input_dim, hidden_size), nn.ReLU()) for _ in range(3)]
            )
        if kind == "concat_mlp":
            head_dim = input_dim * 3 + 3
        elif kind == "hemis":
            head_dim = hidden_size * 2
        elif kind == "mean_mlp":
            head_dim = input_dim
        else:
            head_dim = hidden_size
        if kind == "sfusion":
            self.correlation = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        d_model=hidden_size,
                        nhead=4,
                        dim_feedforward=hidden_size * 4,
                        dropout=dropout,
                        activation="relu",
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(8)
                ]
            )
        self.head = nn.Sequential(
            nn.Linear(head_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def _prepare(self, x, available):
        if x.ndim != 3 or x.shape[1:] != (3, self.input_dim):
            raise ValueError(f"Expected [B,3,{self.input_dim}] features")
        available = torch.as_tensor(available, device=x.device)
        if available.shape != x.shape[:2] or available.dtype != torch.bool:
            raise ValueError("available must be boolean [B,3]")
        if not available.any(dim=1).all():
            raise ValueError("Each patient must have at least one available sequence")
        if not x.is_floating_point() or not torch.isfinite(x[available]).all():
            raise ValueError("Observed features must be finite floating-point values")
        return torch.where(available[:, :, None], x, 0.0), available

    def _docked(self, x, available):
        projected = torch.stack([layer(x[:, i]) for i, layer in enumerate(self.docking)], 1)
        return torch.where(available[:, :, None], projected, 0.0)

    @staticmethod
    def _moments(docked, available):
        count = available.sum(1, keepdim=True).to(docked.dtype)
        mean = docked.sum(1) / count
        centered = torch.where(available[:, :, None], docked - mean[:, None], 0.0)
        # HeMIS Sec.2.1 uses sample variance (|K|-1), explicitly zero for |K|=1.
        variance = centered.square().sum(1) / (count - 1).clamp_min(1)
        return torch.cat((mean, variance), dim=1)

    @staticmethod
    def _embrace(docked, available, samples=1):
        # One independently selected available modality per output coordinate.
        n, _, width = docked.shape
        probabilities = available.to(docked.dtype)
        probabilities = probabilities / probabilities.sum(1, keepdim=True)
        indices = torch.multinomial(probabilities, num_samples=width * samples, replacement=True)
        indices = indices.reshape(n, samples, width)
        expanded = docked[:, None].expand(-1, samples, -1, -1)
        return expanded.gather(2, indices[:, :, None]).squeeze(2)

    def _sfusion(self, docked, available):
        context = docked
        # Masked keys cannot contribute to any observed query. Unobserved query
        # outputs are discarded again in the modal attention softmax below.
        for block in self.correlation:
            context = block(context, src_key_padding_mask=~available)
        scores = context.masked_fill(~available[:, :, None], float("-inf"))
        weights = scores.softmax(dim=1)
        return (docked * weights).sum(1)

    def forward(self, x, available):
        x, available = self._prepare(x, available)
        if self.kind == "concat_mlp":
            fused = torch.cat((x.flatten(1), available.to(x.dtype)), dim=1)
        elif self.kind == "mean_mlp":
            fused = x.sum(1) / available.sum(1, keepdim=True)
        else:
            docked = self._docked(x, available)
            if self.kind == "hemis":
                fused = self._moments(docked, available)
            elif self.kind == "embracenet":
                fused = self._embrace(docked, available)[:, 0]
            else:
                fused = self._sfusion(docked, available)
        return self.head(fused).squeeze(-1)

    def probabilities(self, x, available, embrace_samples=32):
        """Mean probabilities across stochastic embracements, never mean logits."""
        if self.kind != "embracenet":
            return self(x, available).sigmoid()
        if embrace_samples < 1:
            raise ValueError("embrace_samples must be positive")
        x, available = self._prepare(x, available)
        draws = self._embrace(self._docked(x, available), available, samples=embrace_samples)
        return self.head(draws).squeeze(-1).sigmoid().mean(1)


def _auc(y, score):
    """Tie-correct Mann-Whitney AUROC, kept dependency-light for the trainer."""
    y = np.asarray(y)
    score = np.asarray(score)
    positive = y == 1
    n_positive = positive.sum()
    n_negative = len(y) - n_positive
    if not n_positive or not n_negative:
        raise ValueError("AUROC selection requires both classes")
    order = np.argsort(score, kind="stable")
    sorted_scores = score[order]
    _, starts, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    ranks = np.empty(len(y), dtype=float)
    for start, count in zip(starts, counts, strict=True):
        ranks[order[start : start + count]] = start + (count + 1) / 2
    return float(
        (ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative)
    )


@torch.inference_mode()
def predict_fusion(model, x, embrace_samples=32, batch_size=256, seed=1729):
    """Predict [N,7] probabilities with a fixed inference RNG and subset order.

    Inference does not change the caller's CPU RNG state. For availability masks
    varying by patient use model.probabilities directly; this helper evaluates
    the registered seven fixed subsets for every patient.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = next(model.parameters()).device
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    previous_mode = model.training
    model.eval()
    result = np.empty((len(x), 7), dtype=np.float64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        masks = subset_masks(device)
        for start in range(0, len(x), batch_size):
            chunk = x[start : start + batch_size]
            # All masks are evaluated together, retaining [patient,subset] order.
            expanded_x = chunk[:, None].expand(-1, 7, -1, -1).reshape(-1, 3, x.shape[-1])
            expanded_masks = masks[None].expand(len(chunk), -1, -1).reshape(-1, 3)
            prediction = model.probabilities(expanded_x, expanded_masks, embrace_samples)
            result[start : start + len(chunk)] = prediction.reshape(len(chunk), 7).cpu().numpy()
    model.train(previous_mode)
    return result


@torch.inference_mode()
def predict_available(model, x, available, embrace_samples=32, batch_size=256, seed=1729):
    """Predict [N] for one patient-specific availability pattern per row."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = next(model.parameters()).device
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    available = torch.as_tensor(available, device=device)
    if available.shape != x.shape[:2] or available.dtype != torch.bool:
        raise ValueError("available must be boolean [N,3]")
    previous_mode = model.training
    model.eval()
    result = np.empty(len(x), dtype=np.float64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for start in range(0, len(x), batch_size):
            stop = start + batch_size
            result[start:stop] = (
                model.probabilities(x[start:stop], available[start:stop], embrace_samples)
                .cpu()
                .numpy()
            )
    model.train(previous_mode)
    return result


def predict_subset_fusion(model, x, masks, embrace_samples=32, batch_size=256, seed=1729):
    """Predict only specified unique feasible subsets, e.g. three two-space views."""
    masks = torch.as_tensor(masks)
    if masks.ndim != 2 or masks.shape[1] != 3 or masks.dtype != torch.bool:
        raise ValueError("Subset masks must be boolean [K,3]")
    if not len(masks) or not masks.any(1).all() or len(torch.unique(masks, dim=0)) != len(masks):
        raise ValueError("Subset masks must be unique and nonempty")
    if not torch.equal(masks[-1], masks.any(0)):
        raise ValueError("Last subset must be the full available set")
    x = torch.as_tensor(x, dtype=torch.float32)
    count = len(masks)
    expanded_x = x[:, None].expand(-1, count, -1, -1).reshape(-1, 3, x.shape[-1])
    expanded_masks = masks[None].expand(len(x), -1, -1).reshape(-1, 3)
    return predict_available(
        model, expanded_x, expanded_masks, embrace_samples, batch_size, seed
    ).reshape(len(x), count)


def fit_fusion(kind, x_train, y_train, x_val, y_val, config=None, seed=11, observed_masks=None):
    """Fit one config on train and select epoch by validation Mean-Missing AUROC.

    Every patient contributes equally: the loss is averaged over seven subsets
    inside each patient before averaging over the patient batch. Test inputs are
    neither accepted nor consulted. Standardization is owned by the caller.
    """
    settings = dict(
        hidden_size=64,
        dropout=0.2,
        learning_rate=1e-3,
        weight_decay=1e-4,
        max_epochs=200,
        patience=20,
        batch_size=128,
        embrace_samples=32,
        device="cpu",
        selection_every=1,
        fixed_epochs=None,
        validation_masks=None,
    )
    if config:
        settings.update(config)
    if "lr" in settings:
        settings["learning_rate"] = settings["lr"]
    if settings["max_epochs"] < 1 or settings["patience"] < 1:
        raise ValueError("max_epochs and patience must be positive")
    fixed_epochs = settings["fixed_epochs"]
    if fixed_epochs is not None and (not isinstance(fixed_epochs, int) or fixed_epochs < 1):
        raise ValueError("fixed_epochs must be a positive integer or None")
    if settings["batch_size"] < 1 or settings["selection_every"] < 1:
        raise ValueError("batch_size and selection_every must be positive")
    torch.manual_seed(seed)
    device = torch.device(settings["device"])
    train = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    target = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    if len(train) != len(target) or target.ndim != 1 or not ((target == 0) | (target == 1)).all():
        raise ValueError("Expected matching binary training labels [N]")
    if fixed_epochs is None:
        val = torch.as_tensor(x_val, dtype=torch.float32, device=device)
        y_val = np.asarray(y_val)
        if len(val) != len(y_val) or len(np.unique(y_val)) != 2:
            raise ValueError("Expected matching validation labels with both classes")
    if observed_masks is None:
        observed = torch.ones((len(train), 3), dtype=torch.bool, device=device)
    else:
        observed = torch.as_tensor(observed_masks, device=device)
        if observed.shape != (len(train), 3) or observed.dtype != torch.bool:
            raise ValueError("observed_masks must be boolean [N,3]")
        if not observed.any(1).all():
            raise ValueError("Each training patient must have an observed sequence")
    model = FusionClassifier(
        kind,
        input_dim=train.shape[-1],
        hidden_size=settings["hidden_size"],
        dropout=settings["dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    masks = subset_masks(device)
    history = []
    best_score = -np.inf
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    start_time = monotonic()
    epochs = fixed_epochs or settings["max_epochs"]
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train), device=device)
        total_loss = 0.0
        for start in range(0, len(train), settings["batch_size"]):
            indices = order[start : start + settings["batch_size"]]
            batch = train[indices]
            feasible = ~(masks[None] & ~observed[indices, None]).any(2)
            # Exactly the unique nonempty observed submasks, each with weight
            # 1/(patient's number of submasks); do not duplicate intersections.
            batch_x = batch[:, None].expand(-1, 7, -1, -1)[feasible]
            batch_masks = masks[None].expand(len(batch), -1, -1)[feasible]
            batch_y = target[indices, None].expand(-1, 7)[feasible]
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x, batch_masks)
            loss = F.binary_cross_entropy_with_logits(logits, batch_y, reduction="none")
            row_weights = (1.0 / feasible.sum(1))[:, None].expand(-1, 7)[feasible]
            loss = (loss * row_weights).sum() / len(batch)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite fusion training loss")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
        if fixed_epochs is not None:
            history.append(dict(epoch=epoch, train_bce=total_loss / len(train)))
            best_epoch = epoch
            continue
        if epoch % settings["selection_every"] and epoch != settings["max_epochs"]:
            continue
        if settings["validation_masks"] is None:
            probabilities = predict_fusion(model, val, embrace_samples=settings["embrace_samples"])
            selection_columns = 6  # Preserve the primary seven-state protocol exactly.
        else:
            probabilities = predict_subset_fusion(
                model,
                val,
                settings["validation_masks"],
                embrace_samples=settings["embrace_samples"],
            )
            selection_columns = max(1, probabilities.shape[1] - 1)
        score = float(np.mean([_auc(y_val, probabilities[:, i]) for i in range(selection_columns)]))
        history.append(
            dict(epoch=epoch, train_bce=total_loss / len(train), val_mean_missing_auc=score)
        )
        if score > best_score + 1e-12:
            best_score, best_epoch = score, epoch
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += settings["selection_every"]
        if stale_epochs >= settings["patience"]:
            break
    if fixed_epochs is None:
        model.load_state_dict(best_state, strict=True)
    model.eval()
    return dict(
        model=model,
        history=history,
        best_epoch=best_epoch,
        val_mean_missing_auc=best_score if fixed_epochs is None else None,
        training_seconds=monotonic() - start_time,
        config=settings,
        seed=seed,
        parameter_count=sum(p.numel() for p in model.parameters()),
    )
