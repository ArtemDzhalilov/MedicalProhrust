"""Agreement-weighted GCPA. No target labels or test-cohort statistics."""

import numpy as np

from .alignment import Alignment, _unit


def agreement_weights(rotated, strength=4.0):
    """Patient-specific weights. Two views cannot identify the unreliable one."""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("strength must be nonnegative and finite")
    if rotated.ndim != 3 or not rotated.shape[1] or not np.isfinite(rotated).all():
        raise ValueError("expected finite [patients, available views, coordinates]")
    if rotated.shape[1] <= 2 or strength == 0:
        return np.full(rotated.shape[:2], 1 / rotated.shape[1])
    u = _unit(rotated)
    center = u.mean(1, keepdims=True)
    direction = center / np.maximum(np.linalg.norm(center, axis=2, keepdims=True), 1e-12)
    similarity = (direction * u).sum(2)
    weights = np.exp(strength * (similarity - similarity.max(1, keepdims=True)))
    return weights / weights.sum(1, keepdims=True)


class WeightedGCPA(Alignment):
    def __init__(self, *, strength=4.0, **kwargs):
        self.strength = strength
        super().__init__("GCPA", **kwargs)

    def _correction_target(self, unit):
        w = agreement_weights(unit, self.strength)
        return _unit(np.einsum("nm,nmd->nd", w, unit))

    def fuse(self, x, available=None, *, return_weights=False):
        """Remove unavailable columns before computing any scores or weights."""
        if available is None:
            available = np.ones(self.shape_[0], bool)
        m = np.asarray(available, dtype=bool)
        if m.shape != (self.shape_[0],) or not m.any():
            raise ValueError("at least one view must be available")
        masked = np.zeros_like(x)
        masked[:, m] = x[:, m]
        z = self._preprocess(masked)[:, m]
        rotated = np.einsum("nmd,mdr->nmr", z, self.rotations_[m])
        weights = agreement_weights(rotated, self.strength)
        fused = np.einsum("nm,nmd->nd", weights, self.transform(masked)[:, m])
        return (fused, weights) if return_weights else fused
