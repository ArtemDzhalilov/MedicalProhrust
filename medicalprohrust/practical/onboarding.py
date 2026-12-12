"""Few-anchor addition to a frozen, source-only GPA universe.

No fitting method accepts diagnoses, validation features or classification heads.
The original reviewed experiment modules are reused without modification. See
``docs/onboarding_mapping.md`` for paper mapping and explicit few-shot adaptations.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time

import numpy as np

from ..experiments.alignment import Alignment, Standardizer, _orthogonal


def _features(x, ndim, name):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != ndim or not all(x.shape):
        raise ValueError(f"{name} must be a nonempty {ndim}-dimensional feature array")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must contain finite observed features")
    return x


def _array_digest(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(array.dtype.str.encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _digest_arrays(metadata, arrays):
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    for name, value in sorted(arrays.items()):
        digest.update(name.encode())
        digest.update(_array_digest(value).encode())
    return digest.hexdigest()


class _SingleSpaceUniverse:
    """A native single-space reference: source scaling/PCA and identity orientation."""

    def fit(self, x, dimension):
        self.method = "SINGLE_NATIVE"
        self.standardize = True
        self.shape_ = x.shape[1:]
        self.standardizer_ = Standardizer().fit(x)
        self.pca_ = []
        self.pca_dim = dimension if dimension < x.shape[-1] else None
        self.dimension = dimension
        if self.pca_dim is not None:
            if dimension > min(len(x) - 1, x.shape[-1]):
                raise ValueError("PCA dimension exceeds the source sample/feature bound")
            standardized = self.standardizer_.transform(x)
            _, _, vt = np.linalg.svd(standardized[:, 0], full_matrices=False)
            self.pca_ = [vt[:dimension].T]
        self.rotations_ = np.eye(dimension)[None]
        self.corrector_ = None
        return self

    def transform(self, x):
        z = self.standardizer_.transform(x)
        if self.pca_:
            z = (z[:, 0] @ self.pca_[0])[:, None]
        return z.astype(np.float32)


class FrozenUniverse:
    """Fit a source-only base, then add one unseen space using only paired anchors.

    ``fit_base`` input: ``[N_source,M,D]``. ``fit_new`` inputs: ``[n,D]`` new-view
    anchor features and ``[n,M,D]`` observed old-view anchor features. For missing
    old anchor views, pass a binary ``old_available[n,M]`` mask; every anchor must
    have at least one old observation. Hidden old values may be nonfinite and are
    removed before transformation. ``transform_new`` outputs ``[N,K]`` in the
    unchanged old universe; ``transform_old`` outputs ``[N,M,K]``.

    GPA_ADD uses independent source/anchor-only PCA to fixed K (default 8), then an
    orthogonal map. K must be chosen BEFORE ``fit_base`` and satisfy K <= n-1.
    GPA_ADD_FULL keeps D dimensions, exposing rather than concealing rank deficiency.
    GPA_ADD_LIFT keeps the native full-D old universe/head. It maps anchor-only new
    PCA coordinates into a SOURCE-only old-common PCA basis and lifts back to D.
    Set anchor_dimension=min(8,n-1); old-head dimensionality never changes.
    RIDGE_ADD maps standardized new D features directly into the fixed K universe,
    using mean squared error plus alpha times squared coefficient norm, with an
    anchor-fitted intercept. Alpha defaults to the predeclared value 1.

    Each fitting phase is allowed once, preventing accidental reuse of previous
    target observations across anchor-budget conditions. Clone an unfitted-target
    base with deepcopy before adding independently sampled anchor conditions.
    """

    LIFT_METHODS = {"GPA_ADD_LIFT", "PAIRWISE_ADD_LIFT"}
    FULL_METHODS = {"GPA_ADD_FULL", "PAIRWISE_ADD_FULL", *LIFT_METHODS}
    METHODS = {"GPA_ADD", "RIDGE_ADD", *FULL_METHODS}

    def __init__(
        self, method="GPA_ADD", dimension=None, ridge_alpha=1.0, seed=11, anchor_dimension=None
    ):
        self.method = method.upper()
        if self.method not in self.METHODS:
            raise ValueError(f"Unknown onboarding method {method!r}")
        if dimension is not None and (
            not isinstance(dimension, (int, np.integer)) or dimension < 1
        ):
            raise ValueError("dimension must be a positive integer")
        if not np.isfinite(ridge_alpha) or ridge_alpha <= 0:
            raise ValueError("ridge_alpha must be positive and finite")
        if anchor_dimension is not None and (
            not isinstance(anchor_dimension, (int, np.integer)) or anchor_dimension < 1
        ):
            raise ValueError("anchor_dimension must be a positive integer")
        self.requested_anchor_dimension = anchor_dimension
        self.requested_dimension = dimension
        self.ridge_alpha = float(ridge_alpha)
        self.seed = int(seed)
        self.diagnostics = {"method": self.method, "labels_used": False}

    def _base_arrays(self):
        arrays = {
            "old_mean": self.base_.standardizer_.mean_,
            "old_scale": self.base_.standardizer_.scale_,
            "old_rotations": self.base_.rotations_,
        }
        arrays.update({f"old_pca_{i}": p for i, p in enumerate(self.base_.pca_)})
        return arrays

    def _current_base_digest(self):
        state = {
            "method": self.base_.method,
            "standardize": self.base_.standardize,
            "pca_dim": self.base_.pca_dim,
            "shape": list(self.base_.shape_),
            "dimension": self.base_.dimension,
            "n_source": self.n_source_,
        }
        return _digest_arrays(state, self._base_arrays())

    def assert_base_unchanged(self):
        if not hasattr(self, "base_state_digest_"):
            raise RuntimeError("Fit the source-only base first")
        if (
            self.base_.corrector_ is not None
            or self._current_base_digest() != self.base_state_digest_
        ):
            raise RuntimeError("Frozen old-universe parameters changed")
        if self._source_basis_digest() != self.source_basis_state_digest_:
            raise RuntimeError("Frozen source-only common PCA parameters changed")
        if hasattr(self, "lift_pca_") and self._lift_digest() != self.lift_state_digest_:
            raise RuntimeError("Frozen source-only lift parameters changed")
        return True

    def fit_base(self, x_source):
        if hasattr(self, "base_"):
            raise RuntimeError("The source-only base is already fitted and frozen")
        start = time.monotonic()
        x = _features(x_source, 3, "x_source")
        if x.shape[1] < 1 or len(x) < 3:
            raise ValueError("Base fitting requires >=3 source patients and >=1 old space")
        self.n_old_spaces_ = x.shape[1]
        self.input_dimension_ = x.shape[-1]
        if self.method in self.FULL_METHODS:
            if self.requested_dimension not in (None, self.input_dimension_):
                raise ValueError("Native FULL/LIFT policies must retain the full input dimension")
            dimension = self.input_dimension_
        else:
            dimension = 8 if self.requested_dimension is None else int(self.requested_dimension)
        if dimension > self.input_dimension_:
            raise ValueError("Common dimension exceeds the input feature dimension")
        pca_dim = dimension if dimension < self.input_dimension_ else None
        if self.n_old_spaces_ == 1:
            self.base_ = _SingleSpaceUniverse().fit(x, dimension)
        else:
            self.base_ = Alignment("GPA", seed=self.seed, pca_dim=pca_dim).fit(x)
        self.dimension = self.base_.dimension
        self.n_source_ = len(x)
        # Fitted once on SOURCE coordinates only; never revisit any source/target
        # pool while selecting/cloning the new adapter policy.
        source_common = self.base_.transform(x).astype(np.float64).mean(axis=1)
        self.source_basis_mean_ = source_common.mean(axis=0)
        _, self.source_basis_singular_values_, vt = np.linalg.svd(
            source_common - self.source_basis_mean_, full_matrices=False
        )
        self.source_basis_components_ = vt.T
        self.source_basis_state_digest_ = self._source_basis_digest()
        for value in self._source_basis_arrays().values():
            value.setflags(write=False)
        self.base_state_digest_ = self._current_base_digest()
        if self.method in self.LIFT_METHODS:
            self._prepare_lift(self.requested_anchor_dimension)
        # Read-only arrays guard accidental in-place writes. Hashes also catch array
        # replacement and survive deepcopy/pickle/joblib despite writable-flag changes.
        for array in self._base_arrays().values():
            array.setflags(write=False)
        self.diagnostics.update(
            source_patients=len(x),
            old_spaces=self.n_old_spaces_,
            base_kind=self.base_.method,
            input_dimension=self.input_dimension_,
            common_dimension=self.dimension,
            source_input_sha256=_array_digest(x),
            base_state_sha256=self.base_state_digest_,
            source_common_pca_sha256=self.source_basis_state_digest_,
            old_scaler_sha256=_digest_arrays(
                {},
                {
                    "mean": self.base_.standardizer_.mean_,
                    "scale": self.base_.standardizer_.scale_,
                },
            ),
            old_pca_sha256=[_array_digest(p) for p in self.base_.pca_],
            base_fit_seconds=time.monotonic() - start,
            base_fitting="source_patients_only_no_new_view",
        )
        if self.method in self.LIFT_METHODS:
            self.diagnostics.update(
                anchor_dimension=self.anchor_dimension_, source_lift_sha256=self.lift_state_digest_
            )
        self.assert_base_unchanged()
        return self

    def _source_basis_arrays(self):
        return {
            "source_common_mean": self.source_basis_mean_,
            "source_common_components": self.source_basis_components_,
            "source_common_singular_values": self.source_basis_singular_values_,
        }

    def _source_basis_digest(self):
        return _digest_arrays({"n_source": self.n_source_}, self._source_basis_arrays())

    def _lift_digest(self):
        return _digest_arrays(
            {"anchor_dimension": self.anchor_dimension_},
            {"lift_pca": self.lift_pca_, "lift_mean": self.lift_mean_},
        )

    def _prepare_lift(self, anchor_dimension):
        if anchor_dimension is not None and (
            not isinstance(anchor_dimension, (int, np.integer)) or anchor_dimension < 1
        ):
            raise ValueError("anchor_dimension must be a positive integer")
        dimension = 8 if anchor_dimension is None else int(anchor_dimension)
        singular_values = self.source_basis_singular_values_
        rank = int(np.sum(singular_values > singular_values.max() * 1e-8))
        if not 1 <= dimension <= min(self.dimension, rank):
            raise ValueError("Lift dimension exceeds the source-common numerical PCA rank")
        self.anchor_dimension_ = dimension
        self.lift_pca_ = self.source_basis_components_[:, :dimension].copy()
        self.lift_mean_ = self.source_basis_mean_.copy()
        self.lift_pca_.setflags(write=False)
        self.lift_mean_.setflags(write=False)
        self.lift_state_digest_ = self._lift_digest()

    def clone_for_adapter(self, method, anchor_dimension=None):
        """Clone one frozen base for another adapter without fitting old maps.

        The original must have no fitted target adapter. This API intentionally
        cannot convert a reduced-head base into a native-head condition. Reduced
        bases support only GPA_ADD/RIDGE_ADD policies with the existing same K.
        """
        self.assert_base_unchanged()
        if hasattr(self, "new_map_"):
            raise RuntimeError("Clone a target-unfitted base, not a fitted target adapter")
        method = method.upper()
        if method not in self.METHODS:
            raise ValueError("Unknown cloned onboarding policy")
        if self.dimension != self.input_dimension_ and method not in {"GPA_ADD", "RIDGE_ADD"}:
            raise ValueError("Native policy cloning requires the original full-dimensional base")
        result = copy.deepcopy(self)
        for attribute in ["anchor_dimension_", "lift_pca_", "lift_mean_", "lift_state_digest_"]:
            if hasattr(result, attribute):
                delattr(result, attribute)
        result.method = method
        result.requested_anchor_dimension = anchor_dimension
        result.diagnostics["method"] = method
        result.diagnostics.pop("anchor_dimension", None)
        result.diagnostics.pop("source_lift_sha256", None)
        if method in self.LIFT_METHODS:
            result._prepare_lift(anchor_dimension)
            result.diagnostics.update(
                anchor_dimension=result.anchor_dimension_,
                source_lift_sha256=result.lift_state_digest_,
            )
        result.assert_base_unchanged()
        assert result.base_state_digest_ == self.base_state_digest_
        return result

    def _old_inputs(self, x, old_available):
        self.assert_base_unchanged()
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 3 or x.shape[1:] != (self.n_old_spaces_, self.input_dimension_) or len(x) == 0:
            raise ValueError("Old features must have shape [N,M,input_dimension]")
        if old_available is None:
            available = np.ones(x.shape[:2], dtype=bool)
        else:
            raw_mask = np.asarray(old_available)
            if raw_mask.shape != x.shape[:2] or not np.isin(raw_mask, (0, 1)).all():
                raise ValueError("old_available must be a same-row binary [N,M] mask")
            available = raw_mask.astype(bool)
        if not available.any(axis=1).all():
            raise ValueError("Every anchor/patient needs at least one observed old view")
        observed = np.where(available[..., None], x, 0.0)
        if not np.isfinite(observed).all():
            raise ValueError("Observed old-view features must be finite")
        return observed, available

    def transform_old(self, x, old_available=None):
        observed, available = self._old_inputs(x, old_available)
        transformed = self.base_.transform(observed)
        self.assert_base_unchanged()
        return np.where(available[..., None], transformed, 0.0).astype(np.float32)

    def common_old_mean(self, x_old, old_available=None):
        """Reference coordinates of observed old views without fitting or updating."""
        old, available = self._old_inputs(x_old, old_available)
        coordinates = self.transform_old(old, available).astype(np.float64)
        return coordinates.sum(axis=1) / available.sum(axis=1, keepdims=True)

    def _pairwise_availability(self, x_old, old_available):
        """Select old0 before finite feature checks; all other old views are hidden."""
        shape = np.shape(x_old)
        if len(shape) != 3 or shape[1:] != (self.n_old_spaces_, self.input_dimension_):
            raise ValueError("Old features must have shape [N,M,input_dimension]")
        if old_available is not None:
            given = np.asarray(old_available)
            if given.shape != shape[:2] or not np.isin(given, (0, 1)).all():
                raise ValueError("old_available must be a same-row binary [N,M] mask")
            if not given[:, 0].all():
                raise ValueError("Pairwise onboarding requires old0 observed for every anchor")
        selected = np.zeros(shape[:2], dtype=bool)
        selected[:, 0] = True
        return selected

    def fit_new(self, x_new_anchors, x_old_anchors, old_available=None):
        self.assert_base_unchanged()
        if hasattr(self, "new_map_"):
            raise RuntimeError(
                "New-view adapter already fitted; clone a base before target fitting"
            )
        start = time.monotonic()
        new = _features(x_new_anchors, 2, "x_new_anchors")
        if new.shape[1] != self.input_dimension_ or len(new) < 2:
            raise ValueError("Need >=2 new-view anchor rows with the fitted input dimension")
        if self.method.startswith("PAIRWISE_"):
            old_available = self._pairwise_availability(x_old_anchors, old_available)
        old, available = self._old_inputs(x_old_anchors, old_available)
        if len(new) != len(old):
            raise ValueError("New and old anchors must have the same patient row count")
        adapter_dimension = (
            self.anchor_dimension_ if self.method in self.LIFT_METHODS else self.dimension
        )
        if self.method in {"GPA_ADD", *self.LIFT_METHODS} and adapter_dimension > len(new) - 1:
            raise ValueError("Reduced common dimension must be <= number of new anchors minus one")
        reference = self.common_old_mean(old, available)
        if self.method in self.LIFT_METHODS:
            reference = (reference - self.lift_mean_) @ self.lift_pca_
        self.new_scaler_ = Standardizer().fit(new[:, None, :])
        standardized = self.new_scaler_.transform(new[:, None, :])[:, 0]
        if np.linalg.matrix_rank(standardized) == 0:
            raise ValueError("New-view anchors contain no varying feature directions")
        self.new_pca_ = None
        self.new_intercept_ = np.zeros(adapter_dimension, dtype=np.float64)
        if self.method == "RIDGE_ADD":
            # Dual ridge is stable when n << D and avoids inverting a singular D-D
            # sample covariance. The intercept is fitted only to the anchor reference.
            self.new_intercept_ = reference.mean(axis=0)
            centered_reference = reference - self.new_intercept_
            gram = standardized @ standardized.T
            solution = np.linalg.solve(
                gram + len(new) * self.ridge_alpha * np.eye(len(new)), centered_reference
            )
            self.new_map_ = standardized.T @ solution
            cross = standardized.T @ centered_reference
        elif self.method == "PAIRWISE_ADD_FULL":
            # Do not substitute a fresh SVD against rotated reference coordinates:
            # when n << D its arbitrary null-space completion can be different.
            old0_standardized = self.base_.standardizer_.transform(old)[:, 0]
            cross = standardized.T @ old0_standardized
            self.new_map_ = _orthogonal(standardized, old0_standardized) @ self.base_.rotations_[0]
        else:
            if self.method in {"GPA_ADD", *self.LIFT_METHODS}:
                _, singular_values, vt = np.linalg.svd(standardized, full_matrices=False)
                numerical_rank = int(np.sum(singular_values > singular_values.max() * 1e-8))
                if numerical_rank < adapter_dimension:
                    raise ValueError(
                        "New-view anchor PCA has fewer varying directions than common dimension"
                    )
                self.new_pca_ = vt[:adapter_dimension].T
                standardized = standardized @ self.new_pca_
            cross = standardized.T @ reference
            self.new_map_ = _orthogonal(standardized, reference)
        covariance_rank = int(np.linalg.matrix_rank(cross))
        adapter_arrays = {
            "new_mean": self.new_scaler_.mean_,
            "new_scale": self.new_scaler_.scale_,
            "new_map": self.new_map_,
            "new_intercept": self.new_intercept_,
        }
        if self.new_pca_ is not None:
            adapter_arrays["new_pca"] = self.new_pca_
        if self.method in self.LIFT_METHODS:
            adapter_arrays.update(lift_pca=self.lift_pca_, lift_mean=self.lift_mean_)
        self.adapter_state_digest_ = _digest_arrays(
            {"method": self.method, "dimension": self.dimension, "alpha": self.ridge_alpha},
            adapter_arrays,
        )
        for array in adapter_arrays.values():
            array.setflags(write=False)
        self.diagnostics.update(
            anchor_patients=len(new),
            anchor_reference=(
                "old0_only" if self.method.startswith("PAIRWISE_") else "mean_available_old_views"
            ),
            pairwise_composition=(
                "Procrustes_new_to_old0_then_frozen_old0_rotation"
                if self.method == "PAIRWISE_ADD_FULL"
                else None
            ),
            observed_old_anchor_views=int(available.sum()),
            observed_total_anchor_views=int(available.sum() + len(new)),
            old_anchor_availability=available.astype(int).tolist(),
            new_anchor_input_sha256=_array_digest(new),
            observed_old_anchor_input_sha256=_array_digest(old),
            new_scaler_sha256=_digest_arrays(
                {},
                {
                    "mean": self.new_scaler_.mean_,
                    "scale": self.new_scaler_.scale_,
                },
            ),
            new_pca_sha256=None if self.new_pca_ is None else _array_digest(self.new_pca_),
            adapter_state_sha256=self.adapter_state_digest_,
            target_fitting="selected_anchor_rows_only_no_validation_or_target_pool",
            cross_covariance_rank=covariance_rank,
            adapter_dimension=adapter_dimension,
            common_coordinate_nullity=max(0, self.dimension - covariance_rank),
            orthogonal_fit_underdetermined=(
                self.method != "RIDGE_ADD" and covariance_rank < adapter_dimension
            ),
            ridge_alpha=self.ridge_alpha if self.method == "RIDGE_ADD" else None,
            new_fit_seconds=time.monotonic() - start,
            base_unchanged=self.assert_base_unchanged(),
        )
        return self

    def transform_new(self, x):
        self.assert_base_unchanged()
        if not hasattr(self, "new_map_"):
            raise RuntimeError("Fit a new-view adapter on paired anchors first")
        x = _features(x, 2, "new features")
        if x.shape[1] != self.input_dimension_:
            raise ValueError("New features differ from the fitted input dimension")
        transformed = self.new_scaler_.transform(x[:, None, :])[:, 0]
        if self.new_pca_ is not None:
            transformed = transformed @ self.new_pca_
        result = transformed @ self.new_map_ + self.new_intercept_
        if self.method in self.LIFT_METHODS:
            result = result @ self.lift_pca_.T + self.lift_mean_
        if not np.isfinite(result).all():
            raise RuntimeError("Onboarding produced nonfinite common coordinates")
        return result.astype(np.float32)
