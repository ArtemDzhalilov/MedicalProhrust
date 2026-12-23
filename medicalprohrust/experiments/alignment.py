"""Train-only multi-space alignment, independently integrated into MedicalProhrust.

GPA/GCPA follow arXiv:2602.06205v2 and the audited MIT author implementation
(e4f854e02fa47314aa63f35f9234be8b08f12e1c). The correction architecture is adapted
from that implementation; attribution/license are in docs/alignment_implementation.md.
GCCA follows the PAPER Appendix E, including inverse singular values omitted by
that repository revision. No diagnoses are accepted by the fitting interfaces.
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _array(x, ndim=3):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != ndim or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError(f"Expected nonempty finite {ndim}-dimensional features")
    return x


def _unit(x, eps=1e-8):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norms < eps):
        raise ValueError("Cannot normalize a zero-length representation or consensus")
    return x / norms


def _orthogonal(source, target):
    u, _, vt = np.linalg.svd(source.T @ target, full_matrices=False)
    return u @ vt


class Standardizer:
    """Per-space coordinate statistics learned from the passed training rows only."""

    def __init__(self, eps=1e-8):
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.eps = eps

    def fit(self, x):
        x = _array(x)
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ < self.eps] = 1.0
        return self

    def transform(self, x):
        x = _array(x)
        if not hasattr(self, "mean_"):
            raise RuntimeError("Fit standardization on training rows first")
        if x.shape[1:] != self.mean_.shape:
            raise ValueError("Feature shape differs from fitted training shape")
        return (x - self.mean_) / self.scale_

    def fit_transform(self, x):
        return self.fit(x).transform(x)


class SharedCorrector(nn.Module):
    """Author-architecture shared gated residual with exactly identity direction init."""

    def __init__(self, dimension, hidden_mult=2.0, dropout=0.0):
        super().__init__()
        hidden = max(8, round(hidden_mult * dimension))
        self.ln = nn.LayerNorm(dimension)
        self.fc1 = nn.Linear(dimension, hidden)
        self.fc2 = nn.Linear(hidden, dimension)
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()
        self.gate = nn.Linear(dimension, dimension)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, u):
        direction = F.normalize(u, dim=-1, eps=1e-8)
        normalized = self.ln(direction)
        delta = self.fc2(self.drop(F.gelu(self.fc1(normalized))))
        gate = torch.sigmoid(self.gate(normalized))
        return F.normalize(direction + gate * delta, dim=-1, eps=1e-8)


def gcpa_loss(corrected, original, consensus, tau=0.08, lam=0.7):
    """Appendix D cosine agreement plus positive-part angular-drift trust penalty."""
    original = F.normalize(original, dim=-1, eps=1e-8)
    consensus = F.normalize(consensus, dim=-1, eps=1e-8)
    agreement = (1.0 - (corrected * consensus).sum(-1)).mean()
    drift = 1.0 - (corrected * original).sum(-1)
    trust = F.relu(drift - tau).mean()
    return agreement + lam * trust, agreement, trust


class Alignment:
    """Fit RAW/PW/GPA/GCPA/GCCA on matched training rows and transform held-out rows.

    Input/output are [N,M,D] (M may be 2 or 3). PW uses space 0 as the hub.
    standardize=False expects already training-standardized input. PCA, if given,
    is independently fitted per space before alignment. GCCA output rank can be
    configured; its default is the minimum retained numerical rank across spaces.
    GCPA defaults use the declared small-cohort adaptation (200 patient epochs).
    The author sampling mode and optimizer budget remain explicitly selectable.
    """

    def __init__(
        self,
        method="GPA",
        seed=11,
        *,
        standardize=True,
        pca_dim=None,
        rank=None,
        max_iter=100,
        tol=1e-8,
        svd_rcond=1e-6,
        gcpa_epochs=200,
        gcpa_steps_per_epoch=200,
        gcpa_batch_size=256,
        gcpa_lr=2e-3,
        gcpa_weight_decay=1e-4,
        gcpa_hidden_mult=2.0,
        gcpa_dropout=0.0,
        gcpa_val_fraction=0.1,
        gcpa_tau=0.08,
        gcpa_lambda=0.7,
        gcpa_patience_checks=20,
        gcpa_check_every=20,
        gcpa_sampling="cohort",
        gcpa_rescale=False,
        gcca_whiten=True,
    ):
        self.method = method.upper()
        if self.method not in {"RAW", "PW", "GPA", "GCPA", "GCCA"}:
            raise ValueError(f"Unknown alignment method: {method}")
        if max_iter < 1 or tol <= 0 or not 0 < svd_rcond < 1:
            raise ValueError("Invalid convergence or SVD tolerance")
        if pca_dim is not None and pca_dim < 1:
            raise ValueError("pca_dim must be positive")
        if rank is not None and rank < 1:
            raise ValueError("rank must be positive")
        if gcpa_epochs < 1 or gcpa_steps_per_epoch < 1 or gcpa_batch_size < 1:
            raise ValueError("GCPA epochs, steps and batch size must be positive")
        if not 0 < gcpa_val_fraction < 1 or gcpa_tau < 0 or gcpa_lambda < 0:
            raise ValueError("Invalid GCPA split/trust settings")
        if gcpa_check_every < 1 or gcpa_patience_checks < 1:
            raise ValueError("GCPA stopping intervals must be positive")
        self.seed = seed
        self.standardize = standardize
        self.pca_dim = pca_dim
        self.rank = rank
        self.max_iter = max_iter
        self.tol = tol
        self.svd_rcond = svd_rcond
        self.gcpa_epochs = gcpa_epochs
        self.gcpa_steps_per_epoch = gcpa_steps_per_epoch
        self.gcpa_batch_size = gcpa_batch_size
        self.gcpa_lr = gcpa_lr
        self.gcpa_weight_decay = gcpa_weight_decay
        self.gcpa_hidden_mult = gcpa_hidden_mult
        self.gcpa_dropout = gcpa_dropout
        self.gcpa_val_fraction = gcpa_val_fraction
        self.gcpa_tau = gcpa_tau
        self.gcpa_lambda = gcpa_lambda
        self.gcpa_patience_checks = gcpa_patience_checks
        self.gcpa_check_every = gcpa_check_every
        if gcpa_sampling not in {"cohort", "author"}:
            raise ValueError("gcpa_sampling must be cohort or author")
        self.gcpa_sampling = gcpa_sampling
        self.gcpa_rescale = gcpa_rescale
        self.gcca_whiten = gcca_whiten

    def _preprocess(self, x):
        if not hasattr(self, "shape_"):
            raise RuntimeError("Alignment must be fitted before transform")
        x = _array(x)
        if x.shape[1:] != self.shape_:
            raise ValueError("Space/feature dimensions differ from training input")
        x = self.standardizer_.transform(x) if self.standardize else x
        if self.pca_dim is not None:
            x = np.stack([x[:, m] @ self.pca_[m] for m in range(x.shape[1])], axis=1)
        return x

    def fit(self, x_train):
        start = time.monotonic()
        x = _array(x_train)
        if len(x) < 3 or x.shape[1] < 2:
            raise ValueError("Need at least three matched patients and two spaces")
        self.shape_ = x.shape[1:]
        self.standardizer_ = Standardizer().fit(x)
        z = self.standardizer_.transform(x) if self.standardize else x.copy()
        self.pca_ = []
        if self.pca_dim is not None:
            if self.pca_dim > min(len(x) - 1, x.shape[-1]):
                raise ValueError("PCA dimension exceeds training numerical sample/feature bound")
            for m in range(x.shape[1]):
                _, _, vt = np.linalg.svd(z[:, m], full_matrices=False)
                self.pca_.append(vt[: self.pca_dim].T)
            z = np.stack([z[:, m] @ self.pca_[m] for m in range(x.shape[1])], axis=1)
        self.dimension = z.shape[-1]
        self.corrector_ = None
        self.diagnostics = {
            "method": self.method,
            "n_fit": len(x),
            "spaces": x.shape[1],
            "input_dimension": x.shape[-1],
            "pca_dim": self.pca_dim,
            "seed": self.seed,
            "labels_used": False,
        }
        if self.method == "GCCA":
            self._fit_gcca(z)
        else:
            rotations = np.stack([np.eye(z.shape[-1]) for _ in range(z.shape[1])])
            if self.method != "RAW":
                rotations = np.stack([_orthogonal(z[:, m], z[:, 0]) for m in range(z.shape[1])])
            self.objective_history_ = []
            if self.method in {"GPA", "GCPA"}:
                consensus = np.einsum("nmd,mdr->nmr", z, rotations).mean(1)
                for iteration in range(self.max_iter):
                    rotations = np.stack(
                        [_orthogonal(z[:, m], consensus) for m in range(z.shape[1])]
                    )
                    aligned = np.einsum("nmd,mdr->nmr", z, rotations)
                    new_consensus = aligned.mean(1)
                    objective = float(np.square(aligned - new_consensus[:, None]).sum())
                    self.objective_history_.append(objective)
                    relative = np.linalg.norm(new_consensus - consensus) / max(
                        np.linalg.norm(consensus), 1e-12
                    )
                    consensus = new_consensus
                    if relative < self.tol:
                        break
                self.diagnostics.update(
                    iterations=iteration + 1,
                    objective=objective,
                    relative_consensus_change=float(relative),
                )
            self.rotations_ = rotations
            if self.method == "GCPA":
                self._fit_corrector(np.einsum("nmd,mdr->nmr", z, rotations))
        self.diagnostics.update(
            output_dimension=self.dimension, fit_seconds=time.monotonic() - start
        )
        return self

    def _fit_gcca(self, z):
        decompositions = []
        for m in range(z.shape[1]):
            u, s, vt = np.linalg.svd(z[:, m], full_matrices=False)
            keep = s > s.max() * self.svd_rcond
            if not keep.any():
                raise ValueError("GCCA has a rank-zero view")
            decompositions.append((u[:, keep], s[keep], vt[keep].T))
        ranks = [len(s) for _, s, _ in decompositions]
        target_rank = min(ranks) if self.rank is None else self.rank
        if target_rank > min(ranks):
            raise ValueError("GCCA rank exceeds a view's retained numerical rank")
        offsets = np.cumsum([0, *ranks])
        block = np.eye(sum(ranks)) * (z.shape[1] - 1)
        for i in range(z.shape[1]):
            for j in range(i + 1, z.shape[1]):
                cross = -(decompositions[i][0].T @ decompositions[j][0])
                block[offsets[i] : offsets[i + 1], offsets[j] : offsets[j + 1]] = cross
                block[offsets[j] : offsets[j + 1], offsets[i] : offsets[i + 1]] = cross.T
        values, vectors = np.linalg.eigh(block)
        phi = vectors[:, :target_rank]
        maps = []
        for m, (_, s, v) in enumerate(decompositions):
            part = phi[offsets[m] : offsets[m + 1]]
            maps.append((v / s[None]) @ part if self.gcca_whiten else v @ part)
        self.maps_ = np.stack(maps)
        self.dimension = target_rank
        self.diagnostics.update(
            retained_ranks=ranks,
            svd_rcond=self.svd_rcond,
            smallest_eigenvalues=values[:target_rank].tolist(),
            gcca_formula="paper_appendix_E_V_Sigma_inverse_Phi"
            if self.gcca_whiten
            else "author_code_V_Phi",
        )

    def _correction_target(self, unit):
        return _unit(unit.mean(1))

    def _fit_corrector(self, universe, *, rows_per_patient=1):
        unit = _unit(universe)
        consensus = self._correction_target(unit)
        n, spaces, dimension = universe.shape
        # Patient split, never separate views of the same patient across this split.
        generator = torch.Generator().manual_seed(self.seed)
        if rows_per_patient < 1 or n % rows_per_patient or n // rows_per_patient < 2:
            raise ValueError("Expected complete groups for at least two patients")
        patients = n // rows_per_patient
        order = torch.randperm(patients, generator=generator)
        n_val = min(patients - 1, max(1, round(patients * self.gcpa_val_fraction)))
        blocks = order[:, None] * rows_per_patient + torch.arange(rows_per_patient)
        val_idx, train_idx = blocks[:n_val].flatten(), blocks[n_val:].flatten()
        batch_size = min(len(train_idx), self.gcpa_batch_size)
        steps_per_epoch = max(self.gcpa_steps_per_epoch, math.ceil(len(train_idx) / batch_size))
        if self.gcpa_sampling == "cohort":
            steps_per_epoch = math.ceil(len(train_idx) / batch_size)
        total_steps = self.gcpa_epochs * steps_per_epoch
        data = torch.from_numpy(universe.astype(np.float32))
        target = torch.from_numpy(consensus.astype(np.float32))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            model = SharedCorrector(dimension, self.gcpa_hidden_mult, self.gcpa_dropout)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=self.gcpa_lr, weight_decay=self.gcpa_weight_decay
            )
            best_loss, best_state, bad_checks = float("inf"), None, 0
            history = []
            with torch.enable_grad():
                for step in range(total_steps):
                    model.train()
                    if self.gcpa_sampling == "cohort":
                        if step % steps_per_epoch == 0:
                            epoch_order = train_idx[
                                torch.randperm(len(train_idx), generator=generator)
                            ]
                        start = (step % steps_per_epoch) * batch_size
                        selected = epoch_order[start : start + batch_size]
                        original = data[selected].reshape(-1, dimension)
                        targets = (
                            target[selected, None].expand(-1, spaces, -1).reshape(-1, dimension)
                        )
                    else:
                        m = int(torch.randint(spaces, (), generator=generator))
                        selected = train_idx[
                            torch.randint(len(train_idx), (batch_size,), generator=generator)
                        ]
                        original, targets = data[selected, m], target[selected]
                    loss, _, _ = gcpa_loss(
                        model(original), original, targets, self.gcpa_tau, self.gcpa_lambda
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    interval = (
                        steps_per_epoch if self.gcpa_sampling == "cohort" else self.gcpa_check_every
                    )
                    if (step + 1) % interval and step + 1 != total_steps:
                        continue
                    model.eval()
                    # Exact deterministic validation over ALL patient/view combinations.
                    # This replaces author's 50 stochastic validation batches, same loss.
                    with torch.no_grad():
                        original = data[val_idx].reshape(-1, dimension)
                        targets = (
                            target[val_idx, None].expand(-1, spaces, -1).reshape(-1, dimension)
                        )
                        value = float(
                            gcpa_loss(
                                model(original), original, targets, self.gcpa_tau, self.gcpa_lambda
                            )[0]
                        )
                    history.append(
                        {"step": step + 1, "loss": float(loss.detach()), "validation_loss": value}
                    )
                    if value < best_loss:
                        best_loss, best_state, bad_checks = (
                            value,
                            copy.deepcopy(model.state_dict()),
                            0,
                        )
                    else:
                        bad_checks += 1
                    if bad_checks >= self.gcpa_patience_checks:
                        break
            model.load_state_dict(best_state)
        model.eval().requires_grad_(False)
        self.corrector_ = model
        with torch.inference_mode():
            corrected = model(data.reshape(-1, dimension)).reshape(n, spaces, dimension).numpy()
        self.correction_history_ = history
        self.diagnostics.update(
            gcpa_steps_run=step + 1,
            gcpa_best_validation_loss=best_loss,
            gcpa_epochs=self.gcpa_epochs,
            gcpa_steps_per_epoch=steps_per_epoch,
            gcpa_batch_size=batch_size,
            gcpa_tau=self.gcpa_tau,
            gcpa_lambda=self.gcpa_lambda,
            gcpa_hidden_mult=self.gcpa_hidden_mult,
            gcpa_lr=self.gcpa_lr,
            gcpa_rescale=self.gcpa_rescale,
            gcpa_validation_patients=n_val,
            gcpa_sampling=self.gcpa_sampling,
            gcpa_epochs_run=math.ceil((step + 1) / steps_per_epoch),
            geometry_drift=float((1 - (corrected * unit).sum(-1)).mean()),
            gpa_consensus_cosine=float((unit * consensus[:, None]).sum(-1).mean()),
            corrected_consensus_cosine=float((corrected * consensus[:, None]).sum(-1).mean()),
        )

    def transform(self, x):
        z = self._preprocess(x)
        if self.method == "GCCA":
            result = np.einsum("nmd,mdr->nmr", z, self.maps_)
        else:
            result = np.einsum("nmd,mdr->nmr", z, self.rotations_)
            if self.corrector_ is not None:
                flat = torch.from_numpy(result.reshape(-1, self.dimension).astype(np.float32))
                with torch.inference_mode():
                    corrected = self.corrector_(flat).numpy().reshape(result.shape)
                result = (
                    corrected * np.linalg.norm(result, axis=-1, keepdims=True)
                    if self.gcpa_rescale
                    else corrected
                )
        if not np.isfinite(result).all():
            raise RuntimeError("Alignment produced nonfinite features")
        return np.asarray(result, dtype=np.float32)

    def fit_transform(self, x_train):
        return self.fit(x_train).transform(x_train)


class PairwiseMapping:
    """Train-only Procrustes/ridge/regularized-CCA transfer from one view to another.

    CCA fits whitening and a shared correlated basis, then reconstructs the
    destination standardized coordinates by least squares on training rows.
    `transform_pair` exposes canonical variables without reconstruction, suitable
    for training a head in the source canonical basis and testing in the target.
    """

    def __init__(self, method="procrustes", regularization=1e-3, rank=None, eps=1e-8):
        self.method = method.lower()
        if self.method not in {"procrustes", "ridge", "cca"}:
            raise ValueError("Unknown pairwise method")
        if regularization < 0:
            raise ValueError("regularization must be nonnegative")
        self.regularization, self.rank, self.eps = regularization, rank, eps

    def fit(self, x_from, x_to):
        x, y = _array(x_from, 2), _array(x_to, 2)
        if len(x) != len(y) or len(x) < 3:
            raise ValueError("Need >=3 matched rows")
        self.mean_from_, self.mean_to_ = x.mean(0), y.mean(0)
        self.scale_from_, self.scale_to_ = x.std(0), y.std(0)
        self.scale_from_[self.scale_from_ < self.eps] = 1.0
        self.scale_to_[self.scale_to_ < self.eps] = 1.0
        a, b = (x - self.mean_from_) / self.scale_from_, (y - self.mean_to_) / self.scale_to_
        if self.method == "procrustes":
            if x.shape[1] != y.shape[1]:
                raise ValueError("Procrustes requires matching dimensions")
            self.map_ = _orthogonal(a, b)
        elif self.method == "ridge":
            penalty = np.eye(a.shape[1]) * self.regularization * len(a)
            self.map_ = np.linalg.solve(a.T @ a + penalty, a.T @ b)
        else:

            def inverse_root(covariance):
                values, vectors = np.linalg.eigh(covariance)
                return (vectors / np.sqrt(np.maximum(values, self.eps))) @ vectors.T

            cov_a = a.T @ a / len(a) + self.regularization * np.eye(a.shape[1])
            cov_b = b.T @ b / len(b) + self.regularization * np.eye(b.shape[1])
            wa, wb = inverse_root(cov_a), inverse_root(cov_b)
            u, s, vt = np.linalg.svd(wa @ (a.T @ b / len(a)) @ wb, full_matrices=False)
            rank = min(a.shape[1], b.shape[1], len(a) - 1) if self.rank is None else self.rank
            if not 1 <= rank <= min(a.shape[1], b.shape[1], len(a) - 1):
                raise ValueError("Invalid CCA rank")
            self.canonical_from_, self.canonical_to_ = wa @ u[:, :rank], wb @ vt[:rank].T
            self.canonical_correlations_ = s[:rank]
            shared = a @ self.canonical_from_
            self.map_ = self.canonical_from_ @ np.linalg.lstsq(shared, b, rcond=1e-6)[0]
        self.n_fit_ = len(x)
        return self

    def transform(self, x_from, *, original_scale=False):
        if not hasattr(self, "map_"):
            raise RuntimeError("Fit pairwise mapping first")
        x = _array(x_from, 2)
        if x.shape[1] != len(self.mean_from_):
            raise ValueError("Input dimension differs from fitted source")
        result = ((x - self.mean_from_) / self.scale_from_) @ self.map_
        return result * self.scale_to_ + self.mean_to_ if original_scale else result

    def transform_pair(self, x_from, x_to):
        if self.method != "cca" or not hasattr(self, "canonical_from_"):
            raise RuntimeError("Canonical pair transform requires a fitted CCA")
        x, y = _array(x_from, 2), _array(x_to, 2)
        return (
            ((x - self.mean_from_) / self.scale_from_) @ self.canonical_from_,
            ((y - self.mean_to_) / self.scale_to_) @ self.canonical_to_,
        )
