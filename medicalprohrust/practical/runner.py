"""Practical frozen-head onboarding: isolated, reviewed exploratory lifecycle.

The original experiments campaign and its signed files are never modified.
Source/anchor/validation/test membership is owned by practical.data. Target labels
are accepted only by explicit supervised comparators, never by onboarding maps.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from medicalprohrust.experiments.alignment import Alignment
from medicalprohrust.experiments.data import ROOT, read_csv, sha256, write_csv, write_json
from medicalprohrust.experiments.metrics import bootstrap_counts, confidence_interval, holm_adjust

from .data import build_practical_data, validate_data_identity, write_data_protocol
from .onboarding import FrozenUniverse

OUTPUT = ROOT / "outputs/practical_experiments"
TASKS = ("isup_ge1", "isup_ge2", "isup_ge3")
NAMES = ("t2w", "hbv", "adc")
C_GRID = (0.01, 0.1, 1.0, 10.0)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def code_hashes():
    files = [
        Path(__file__),
        Path(__file__).with_name("data.py"),
        Path(__file__).with_name("onboarding.py"),
        ROOT / "scripts/run_practical_experiments.py",
    ]
    files.append(Path(__file__).with_name("statistics.py"))
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}


def _directory(output=None):
    base = OUTPUT.absolute()
    destination = Path(output or base).absolute()
    if base.resolve() != base or not destination.resolve().is_relative_to(base):
        raise ValueError("Practical outputs must stay inside the separate new campaign")
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _dump(path, value):
    path = Path(path)
    if path.is_symlink() or path.with_suffix(path.suffix + ".tmp").is_symlink():
        raise ValueError("Symlink output forbidden")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(value, temporary, compress=3)
    temporary.replace(path)


def _npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def verify_review(data, review_path=None):
    path = Path(review_path or ROOT / "docs/practical_review_gates.json")
    review = json.loads(path.read_text())
    if review["paper_content_max_score"] > 3 or review["project_structure_max_score"] > 3:
        raise ValueError("Practical independent review has not passed")
    required = dict(
        code_hashes(), **{str(data.config_path.relative_to(ROOT)): sha256(data.config_path)}
    )
    for filename, digest in required.items():
        if review["reviewed_sha256"].get(filename) != digest:
            raise ValueError(f"Practical file changed or not covered by review: {filename}")
    return review


@dataclass
class BinaryModel:
    mean: object = None
    scale: object = None
    model: object = None
    prior: object = None
    neighbors_x: object = None
    neighbors_y: object = None
    k: int = 3

    def transform(self, x):
        x = np.asarray(x, dtype=np.float64)
        return x if self.mean is None else (x - self.mean) / self.scale

    def predict(self, x):
        z = self.transform(x)
        if self.prior is not None:
            return np.full(len(z), self.prior, dtype=np.float64)
        if self.neighbors_x is not None:
            distance = np.maximum(
                (z * z).sum(1)[:, None]
                + (self.neighbors_x * self.neighbors_x).sum(1)[None]
                - 2 * z @ self.neighbors_x.T,
                0,
            )
            nearest = np.argsort(distance, axis=1, kind="stable")[
                :, : min(self.k, len(self.neighbors_x))
            ]
            return self.neighbors_y[nearest].mean(1)
        return self.model.predict_proba(z)[:, 1]


def fit_binary(x, y, c=1.0, standardize=True, kind="lr", sample_weight=None):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    if (
        x.ndim != 2
        or len(x) != len(y)
        or not np.isfinite(x).all()
        or not set(np.unique(y)) <= {0, 1}
    ):
        raise ValueError("Finite patient features and binary training labels required")
    mean = x.mean(0) if standardize else None
    scale = np.where(x.std(0) < 1e-6, 1.0, x.std(0)) if standardize else None
    result = BinaryModel(mean=mean, scale=scale)
    if len(np.unique(y)) < 2:
        result.prior = float((y.sum() + 1) / (len(y) + 2))
        return result
    z = result.transform(x)
    if kind == "knn":
        result.neighbors_x, result.neighbors_y = z.copy(), y.copy()
    else:
        result.model = LogisticRegression(C=c, max_iter=2000, tol=1e-6, solver="lbfgs").fit(
            z, y, sample_weight=sample_weight
        )
    return result


def old_states(z):
    z = np.asarray(z)
    return z if z.shape[1] == 1 else np.concatenate((z, z.mean(1, keepdims=True)), axis=1)


def source_head(z, y, val, vy):
    a, b = old_states(z), old_states(val)
    states = a.shape[1]
    best, score, trials = None, -np.inf, []
    for c in C_GRID:
        model = fit_binary(
            a.reshape(-1, a.shape[-1]),
            np.repeat(y, states),
            c,
            False,
            sample_weight=np.full(len(a) * states, 1 / states),
        )
        p = model.predict(b.reshape(-1, b.shape[-1])).reshape(len(b), states)
        value = float(np.mean([roc_auc_score(vy, p[:, j]) for j in range(states)]))
        trials.append(dict(C=c, source_validation_mean_state_auroc=value))
        if value > score + 1e-12:
            best, score, selected = model, value, c
    return best, dict(
        C=selected,
        trials=trials,
        source_validation_auroc=score,
        old_training_states=states,
        patient_total_weight=1,
    )


def direct_probe(x, y, seed):
    """Stratified anchor-only C selection with fold-local preprocessing."""
    y = np.asarray(y)
    counts = np.bincount(y, minlength=2)
    trials = []
    selected = 1.0
    fold_records = []
    if counts.min() >= 2:
        folds = list(
            StratifiedKFold(min(3, int(counts.min())), shuffle=True, random_state=seed).split(x, y)
        )
        score = -np.inf
        for c in C_GRID:
            values = []
            for train, holdout in folds:
                fitted = fit_binary(x[train], y[train], c)
                values.append(float(roc_auc_score(y[holdout], fitted.predict(x[holdout]))))
            value = float(np.mean(values))
            trials.append(dict(C=c, anchor_cv_auroc=value))
            if value > score + 1e-12:
                selected, score = c, value
        fold_records = [dict(fit_indices=a.tolist(), holdout_indices=b.tolist()) for a, b in folds]
    model = fit_binary(x, y, selected)
    return model, dict(
        C=selected,
        class_counts=counts.tolist(),
        single_class_prior=model.prior,
        cv=trials,
        folds=fold_records,
        policy="anchor_only_stratified_CV"
        if folds_available(counts)
        else "Laplace_prior"
        if model.prior is not None
        else "fixed_C1_minority1",
    )


def folds_available(counts):
    return bool(np.min(counts) >= 2)


@dataclass
class BaseBundle:
    universe: object
    heads: dict
    old_indices: tuple
    metadata: dict


def _base(data, x, directory, target, old_indices, dimension):
    key = f"old_{'-'.join(map(str, old_indices))}_d{dimension}"
    path = directory / "bases" / f"{key}.joblib"
    receipt = path.with_suffix(".json")
    fingerprint = dict(
        data=data.fingerprint,
        code=code_hashes(),
        old_indices=list(old_indices),
        dimension=dimension,
    )
    if receipt.exists():
        info = json.loads(receipt.read_text())
        if info["fingerprint"] != fingerprint or sha256(path) != info["sha256"]:
            raise ValueError("Stale or altered practical source base")
        return key, path, joblib.load(path)
    method = "GPA_ADD_FULL" if dimension == x.shape[-1] else "GPA_ADD"
    universe = FrozenUniverse(method, dimension=dimension, seed=11).fit_base(
        x[data.source_indices][:, old_indices]
    )
    a = universe.transform_old(x[data.source_indices][:, old_indices])
    b = universe.transform_old(x[data.val_indices][:, old_indices])
    heads, metadata = {}, {}
    for task in TASKS:
        heads[task], metadata[task] = source_head(
            a, data.labels[task][data.source_indices], b, data.labels[task][data.val_indices]
        )
    bundle = BaseBundle(universe, heads, tuple(old_indices), metadata)
    _dump(path, bundle)
    write_json(
        receipt,
        dict(
            fingerprint=fingerprint,
            sha256=sha256(path),
            base_state_digest=universe.base_state_digest_,
            heads=metadata,
        ),
    )
    return key, path, bundle


def method_specs(data, n, dimension, include_secondary=True):
    result = [
        ("GPA_ADD_LIFT", "GPA_ADD_LIFT", dimension, min(8, n - 1)),
        ("GPA_ADD_FULL", "GPA_ADD_FULL", dimension, None),
        ("RIDGE_ADD_FULL", "RIDGE_ADD", dimension, None),
        ("GPA_ADD", "GPA_ADD", min(8, n - 1), None),
        ("RIDGE_ADD", "RIDGE_ADD", min(8, n - 1), None),
    ]
    if (
        include_secondary
        and n in data.config.get("secondary_dimension_anchor_budgets", [])
        and dimension >= 16
    ):
        result.append(("GPA_ADD16", "GPA_ADD", 16, None))
    if include_secondary and n == 20:
        result.append(("SHUFFLED_GPA_ADD_LIFT", "GPA_ADD_LIFT", dimension, min(8, n - 1)))
    return result


def pairwise_specs(n, dimension):
    """Single-old-view controls with the exact same frozen native source heads."""
    return [
        ("PAIRWISE_ADD_FULL", "PAIRWISE_ADD_FULL", dimension, None),
        ("PAIRWISE_ADD_LIFT", "PAIRWISE_ADD_LIFT", dimension, min(8, n - 1)),
    ]


def h12_regimes(label):
    return (
        ("complete_two_old",)
        if label.startswith("PAIRWISE_")
        else ("complete_two_old", "mixed_one_old")
    )


def _adapter_state(universe):
    return {
        key: value
        for key, value in universe.__dict__.items()
        if key.startswith("new_")
        or key
        in {
            "adapter_state_digest_",
            "diagnostics",
            "source_common_mean_",
            "source_common_pca_",
            "anchor_dimension",
            "anchor_dimension_",
        }
    }


def new_adapter(base, method, anchor_dimension=None):
    return base.universe.clone_for_adapter(method, anchor_dimension=anchor_dimension)


def _restore(base, packet):
    universe = new_adapter(base, packet["adapter_method"], packet["anchor_dimension"])
    universe.__dict__.update(packet["state"])
    universe.assert_base_unchanged()
    return universe


def _model_save(directory, key, spec, payload, records):
    path = directory / "selected" / f"{key}.joblib"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["spec"] != spec or sha256(path) != previous["sha256"]:
            raise ValueError(f"Stale practical selected artifact:{key}")
        records.append(previous)
        return previous
    _dump(path, payload)
    info = dict(id=key, path=str(path.relative_to(directory)), sha256=sha256(path), spec=spec)
    write_json(receipt, info)
    records.append(info)
    return info


def _already(directory, key, spec, records):
    path = directory / "selected" / f"{key}.json"
    if not path.exists():
        return False
    info = json.loads(path.read_text())
    if info["spec"] != spec or sha256(directory / info["path"]) != info["sha256"]:
        raise ValueError(f"Stale practical artifact {key}")
    records.append(info)
    return True


def select_all(data=None, output_dir=None, review_path=None):
    data = data or build_practical_data()
    verify_review(data, review_path)
    return _select(data, _directory(output_dir))


def _select(data, directory):
    validate_data_identity(data)
    directory = _directory(directory)
    write_data_protocol(data, directory)
    x = data.cohort.patient_features()
    code = code_hashes()
    common = dict(
        data_fingerprint=data.fingerprint, code_sha256=code, original_test_already_examined=True
    )
    records = []
    bases = {}

    def get_base(target, old, dimension):
        k = (tuple(old), dimension)
        if k not in bases:
            bases[k] = _base(data, x, directory, target, tuple(old), dimension)
        return bases[k]

    # H1 and H2: same frozen three-head source model and same one adapter per task family.
    for target in range(3):
        old = tuple(i for i in range(3) if i != target)
        for n in data.config["anchor_budgets"]:
            for repeat in data.config["repeat_seeds"]:
                anchors = data.anchor_indices(n, repeat)
                ids = [data.cohort.rows[i]["patient_id"] for i in anchors]
                key = f"direct/target{target}/n{n}/repeat{repeat}"
                spec = dict(
                    common, kind="direct", target=target, n=n, repeat=repeat, anchor_ids=ids
                )
                if not _already(directory, key, spec, records):
                    probes, details = {}, {}
                    for task in TASKS:
                        probes[(task, "DIRECT_LR")], details[task] = direct_probe(
                            x[anchors, target], data.labels[task][anchors], repeat
                        )
                        probes[(task, "DIRECT_LR_FIXED")] = fit_binary(
                            x[anchors, target], data.labels[task][anchors], 1.0
                        )
                        probes[(task, "KNN")] = fit_binary(
                            x[anchors, target], data.labels[task][anchors], kind="knn"
                        )
                    _model_save(directory, key, spec, dict(probes=probes, details=details), records)
                for label, adapter_method, dimension, anchor_dimension in method_specs(
                    data, n, x.shape[-1]
                ) + pairwise_specs(n, x.shape[-1]):
                    basekey, basepath, base = get_base(target, old, dimension)
                    for regime in h12_regimes(label):
                        key = f"adapters/{label}/target{target}/n{n}/repeat{repeat}/{regime}"
                        spec = dict(
                            common,
                            kind="adapter",
                            method=label,
                            adapter_method=adapter_method,
                            target=target,
                            n=n,
                            repeat=repeat,
                            anchor_regime=regime,
                            anchor_ids=ids,
                            base_key=basekey,
                            base_path=str(basepath.relative_to(directory)),
                            base_sha256=sha256(basepath),
                            anchor_dimension=anchor_dimension,
                        )
                        if _already(directory, key, spec, records):
                            continue
                        available = np.ones((n, 2), bool)
                        if regime == "mixed_one_old":
                            assignment = data.anchor_old_sequence_assignments(n, repeat, target)
                            available = assignment[:, None] == np.array(old)[None]
                        universe = new_adapter(base, adapter_method, anchor_dimension)
                        new = x[anchors, target]
                        paired_ids = ids
                        if label.startswith("SHUFFLED"):
                            rng = np.random.default_rng(repeat + target * 1000 + 20261111)
                            while True:
                                perm = rng.permutation(n)
                                if not (perm == np.arange(n)).any():
                                    break
                            new = new[perm]
                            paired_ids = [ids[i] for i in perm]
                        universe.fit_new(new, x[anchors][:, old], available)
                        payload = dict(
                            state=_adapter_state(universe),
                            adapter_method=adapter_method,
                            anchor_dimension=anchor_dimension,
                            diagnostics=universe.diagnostics,
                            paired_new_patient_ids=paired_ids,
                            heads_sha256=sha256(basepath),
                        )
                        _model_save(directory, key, spec, payload, records)
            print(f"Practical H1/H2 target={NAMES[target]} n={n}: selected", flush=True)
        # A supervised600-target reference and large3-view refit, not few-shot methods.
        _, nativepath, native = get_base(target, old, x.shape[-1])
        key = f"large_reference/target{target}"
        spec = dict(
            common,
            kind="large_reference",
            target=target,
            n=600,
            repeat=0,
            base_path=str(nativepath.relative_to(directory)),
            base_sha256=sha256(nativepath),
        )
        if not _already(directory, key, spec, records):
            models = {
                task: fit_binary(
                    x[data.source_indices, target],
                    data.labels[task][data.source_indices],
                    native.metadata[task]["C"],
                )
                for task in TASKS
            }
            alignment = Alignment("GPA", pca_dim=min(8, x.shape[-1]), seed=11).fit(
                x[data.source_indices]
            )
            train = alignment.transform(x[data.source_indices])
            val = alignment.transform(x[data.val_indices])
            heads = {
                task: source_head(
                    train[:, old],
                    data.labels[task][data.source_indices],
                    val[:, old],
                    data.labels[task][data.val_indices],
                )[0]
                for task in TASKS
            }
            _model_save(
                directory,
                key,
                spec,
                dict(target_models=models, refit_alignment=alignment, refit_heads=heads),
                records,
            )
    _select_h3(data, x, directory, common, get_base, records)
    index = dict(
        status="selected_without_new_test_metrics",
        fingerprint=common,
        records=records,
        base_sha256={
            str(path.relative_to(directory)): sha256(path) for _, path, _ in bases.values()
        },
        sample_unit="patient",
        target_test_labels_used_for_selection=False,
    )
    path = directory / "selection.json"
    if path.exists() and json.loads(path.read_text()) == index:
        return index
    write_json(path, index)
    return index


def _select_h3(data, x, directory, common, get_base, records):
    roles_path = directory / "roles.json"
    source, val = data.source_indices, data.val_indices
    y, vy = data.labels["isup_ge2"][source], data.labels["isup_ge2"][val]
    if roles_path.exists():
        roles = json.loads(roles_path.read_text())
        if roles["fingerprint"] != common:
            raise ValueError("H3 role selector changed")
    else:
        probes, trials = {}, []
        for m in range(3):
            best_score = -np.inf
            for c in C_GRID:
                model = fit_binary(x[source, m], y, c)
                score = float(roc_auc_score(vy, model.predict(x[val, m])))
                trials.append(dict(sequence=NAMES[m], C=c, source_validation_auroc=score))
                if score > best_score + 1e-12:
                    probes[m], best_score = model, score
            trials.append(
                dict(sequence=NAMES[m], selected=True, source_validation_auroc=best_score)
            )
        scores = {
            m: next(
                r["source_validation_auroc"]
                for r in trials
                if r["sequence"] == NAMES[m] and r.get("selected")
            )
            for m in range(3)
        }
        weak = min(scores, key=lambda m: (scores[m], m))
        strong = max(scores, key=lambda m: (scores[m], -m))
        if weak == strong:
            strong = max(m for m in range(3) if m != weak)
        roles = dict(
            fingerprint=common,
            weak=weak,
            strong=strong,
            trials=trials,
            role_selection_training_scans_per_sequence=len(source),
            role_selection_validation_scans_per_sequence=len(val),
            strict_n_new_scans_claim=False,
            target_test_metrics_used=False,
        )
        _dump(directory / "role_probes.joblib", probes)
        roles["probes_sha256"] = sha256(directory / "role_probes.joblib")
        write_json(roles_path, roles)
    if sha256(directory / "role_probes.joblib") != roles["probes_sha256"]:
        raise ValueError("H3 role probes changed")
    weak, strong = roles["weak"], roles["strong"]
    probes = joblib.load(directory / "role_probes.joblib")
    _, native_path, native = get_base(strong, (weak,), x.shape[-1])
    native_weak_val = native.heads["isup_ge2"].predict(
        native.universe.transform_old(x[val][:, (weak,)])[:, 0]
    )
    for n in data.config["anchor_budgets"]:
        for repeat in data.config["repeat_seeds"]:
            anchors = data.anchor_indices(n, repeat)
            direct, detail = direct_probe(
                x[anchors, strong], data.labels["isup_ge2"][anchors], repeat
            )
            pvweak, pvstrong = native_weak_val, direct.predict(x[val, strong])
            weights = np.linspace(0, 1, 11)
            weight = max(
                weights, key=lambda w: float(roc_auc_score(vy, w * pvweak + (1 - w) * pvstrong))
            )
            key = f"h3_baselines/n{n}/repeat{repeat}"
            spec = dict(
                common,
                kind="h3_baselines",
                target=strong,
                n=n,
                repeat=repeat,
                weak=weak,
                strong=strong,
            )
            if not _already(directory, key, spec, records):
                _model_save(
                    directory,
                    key,
                    spec,
                    dict(
                        weak_base_path=str(native_path.relative_to(directory)),
                        weak_base_sha256=sha256(native_path),
                        strong_fewshot=direct,
                        detail=detail,
                        weighted_weak_weight=float(weight),
                    ),
                    records,
                )
            for label, adapter_method, dimension, anchor_dimension in method_specs(
                data, n, x.shape[-1], False
            ):
                basekey, basepath, base = get_base(strong, (weak,), dimension)
                key = f"h3_adapters/{label}/n{n}/repeat{repeat}"
                spec = dict(
                    common,
                    kind="h3_adapter",
                    method=label,
                    adapter_method=adapter_method,
                    target=strong,
                    weak=weak,
                    n=n,
                    repeat=repeat,
                    anchor_regime="one_old",
                    base_key=basekey,
                    base_path=str(basepath.relative_to(directory)),
                    base_sha256=sha256(basepath),
                    anchor_dimension=anchor_dimension,
                )
                if _already(directory, key, spec, records):
                    continue
                universe = new_adapter(base, adapter_method, anchor_dimension).fit_new(
                    x[anchors, strong], x[anchors][:, (weak,)]
                )
                payload = dict(
                    state=_adapter_state(universe),
                    adapter_method=adapter_method,
                    anchor_dimension=anchor_dimension,
                    diagnostics=universe.diagnostics,
                    heads_sha256=sha256(basepath),
                )
                if label == "GPA_ADD_LIFT":
                    # Explicitly larger supervised model: source600 strong scans are
                    # additionally consumed to refit the head AFTER onboarding.
                    zs = (
                        universe.transform_old(x[source][:, (weak,)])[:, 0]
                        + universe.transform_new(x[source, strong])
                    ) / 2
                    zv = (
                        universe.transform_old(x[val][:, (weak,)])[:, 0]
                        + universe.transform_new(x[val, strong])
                    ) / 2
                    payload["refitted_head"] = source_head(zs[:, None], y, zv[:, None], vy)[0]
                _model_save(directory, key, spec, payload, records)
        print(f"Practical H3 n={n}: selected", flush=True)
    key = "h3_large_reference"
    spec = dict(common, kind="h3_large_reference", target=strong, weak=weak, n=600, repeat=0)
    if not _already(directory, key, spec, records):
        concat = np.concatenate((x[source, weak], x[source, strong]), axis=1)
        vconcat = np.concatenate((x[val, weak], x[val, strong]), axis=1)
        best_score = -np.inf
        for c in C_GRID:
            model = fit_binary(concat, y, c)
            score = float(roc_auc_score(vy, model.predict(vconcat)))
            if score > best_score + 1e-12:
                best, best_score = model, score
        _model_save(
            directory,
            key,
            spec,
            dict(
                concat=best,
                strong=probes[strong],
                weak_base_path=str(native_path.relative_to(directory)),
            ),
            records,
        )


def create_lock(data=None, output_dir=None, review_path=None):
    data = data or build_practical_data()
    directory = _directory(output_dir)
    validate_data_identity(data)
    review = verify_review(data, review_path)
    index = json.loads((directory / "selection.json").read_text())
    if index["fingerprint"] != {
        "data_fingerprint": data.fingerprint,
        "code_sha256": code_hashes(),
        "original_test_already_examined": True,
    }:
        raise ValueError("Practical selection inputs/code changed")
    expected = expected_record_ids(data)
    if (
        len(index["records"]) != len(expected)
        or {item["id"] for item in index["records"]} != expected
    ):
        raise ValueError("Incomplete practical selection matrix; cannot lock")
    artifacts = {
        str(p.relative_to(directory)): sha256(p)
        for p in directory.rglob("*")
        if p.is_file()
        and p.suffix in {".joblib", ".json"}
        and "results" not in p.parts
        and p.name != "pretest_lock.json"
    }
    for item in index["records"]:
        if sha256(directory / item["path"]) != item["sha256"]:
            raise ValueError("Practical selected model changed")
    lock = dict(
        status="exploratory_followup_locked",
        data_fingerprint=data.fingerprint,
        code_sha256=code_hashes(),
        review=review,
        selection_sha256=sha256(directory / "selection.json"),
        artifact_sha256=artifacts,
        original_test_already_examined=True,
        primary_hypothesis="H1 GPA_ADD_LIFT native384 fixedhead n20 vsDIRECT_LR/KNN across3targets; Holm6",
        target_test_labels_used_for_selection=False,
    )
    path = directory / "pretest_lock.json"
    if path.exists() and json.loads(path.read_text()) != lock:
        raise ValueError("Refuse to replace a different practical lock")
    write_json(path, lock)
    return lock


def validate_lock(data, directory):
    validate_data_identity(data)
    lock = json.loads((directory / "pretest_lock.json").read_text())
    if (
        lock["data_fingerprint"] != data.fingerprint
        or lock["code_sha256"] != code_hashes()
        or lock["selection_sha256"] != sha256(directory / "selection.json")
    ):
        raise ValueError("Practical lock/source mismatch")
    for name, digest in lock["artifact_sha256"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Locked practical artifact changed:{name}")
    return lock


def expected_record_ids(data):
    dimension = data.cohort.features.shape[-1]
    expected = set()
    for target in range(3):
        for n in data.config["anchor_budgets"]:
            for repeat in data.config["repeat_seeds"]:
                expected.add(f"direct/target{target}/n{n}/repeat{repeat}")
                for label, *_ in method_specs(data, n, dimension) + pairwise_specs(n, dimension):
                    for regime in h12_regimes(label):
                        expected.add(
                            f"adapters/{label}/target{target}/n{n}/repeat{repeat}/{regime}"
                        )
        expected.add(f"large_reference/target{target}")
    for n in data.config["anchor_budgets"]:
        for repeat in data.config["repeat_seeds"]:
            expected.add(f"h3_baselines/n{n}/repeat{repeat}")
            for label, *_ in method_specs(data, n, dimension, False):
                expected.add(f"h3_adapters/{label}/n{n}/repeat{repeat}")
    expected.add("h3_large_reference")
    return expected


def evaluate(data=None, output_dir=None):
    """Generate fixed probabilities only after the separate practical lock validates."""
    data = data or build_practical_data()
    directory = _directory(output_dir)
    validate_lock(data, directory)
    selection = json.loads((directory / "selection.json").read_text())
    x = data.cohort.patient_features()[data.test_indices]
    results = directory / "results"
    results.mkdir(exist_ok=True)
    identity = dict(
        lock_sha256=sha256(directory / "pretest_lock.json"), data_fingerprint=data.fingerprint
    )
    target = results / "predictions.npz"
    receipt = results / "predictions.json"
    if receipt.exists():
        info = json.loads(receipt.read_text())
        if (
            info["identity"] != identity
            or sha256(target) != info["sha256"]
            or sha256(results / "prediction_rows.csv") != info["rows_sha256"]
        ):
            raise ValueError("Stale or altered practical predictions")
        return info
    rows, predictions, references = [], [], []
    base_cache = {}
    old_reference_rows = []

    def base_for(path):
        if path not in base_cache:
            base = joblib.load(directory / path)
            z = base.universe.transform_old(x[:, base.old_indices])
            states = old_states(z)
            p = {
                task: head.predict(states.reshape(-1, states.shape[-1])).reshape(
                    len(x), states.shape[1]
                )
                for task, head in base.heads.items()
            }
            base_cache[path] = (base, z, p)
            # These classification metrics are only computed after the new lock.
            for task, values in p.items():
                for j in range(values.shape[1]):
                    old_reference_rows.append(
                        dict(
                            base=path,
                            task=task,
                            state=f"old_state_{j}",
                            auroc=float(
                                roc_auc_score(data.labels[task][data.test_indices], values[:, j])
                            ),
                        )
                    )
        return base_cache[path]

    def emit(hyp, target, n, regime, task, method, repeat, p, ref, reference_method, **extra):
        if p.shape != (len(x),) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError("Invalid fixed practical patient probabilities")
        rows.append(
            dict(
                hypothesis=hyp,
                target=NAMES[target],
                n=n,
                anchor_regime=regime,
                task=task,
                method=method,
                repeat_seed=repeat,
                reference_method=reference_method,
                reference_basis_dimension=extra.pop("reference_basis_dimension", x.shape[-1]),
                **extra,
            )
        )
        predictions.append(p.astype(np.float32))
        references.append(ref.astype(np.float32))

    native_reference = {}
    for target_index in range(3):
        old = tuple(i for i in range(3) if i != target_index)
        path = f"bases/old_{'-'.join(map(str, old))}_d{x.shape[-1]}.joblib"
        native_reference[target_index] = base_for(path)[2]
    for item in selection["records"]:
        spec = item["spec"]
        kind = spec["kind"]
        m = spec["target"]
        n = spec["n"]
        repeat = spec["repeat"]
        payload = joblib.load(directory / item["path"])
        if kind == "adapter":
            base, zold, oldp = base_for(spec["base_path"])
            if payload["heads_sha256"] != spec["base_sha256"]:
                raise ValueError("Adapter does not reference its unchanged source head checkpoint")
            universe = _restore(base, payload)
            znew = universe.transform_new(x[:, m])
            for task in TASKS:
                p = base.heads[task].predict(znew)
                ref = oldp[task][:, -1]
                label = spec["method"]
                regime = spec["anchor_regime"]
                budget = dict(
                    anchor_labels_used=0,
                    additional_target_training_scans=n,
                    old_anchor_scans=n
                    if label.startswith("PAIRWISE_")
                    else n * (2 if regime == "complete_two_old" else 1),
                    available_old_anchor_scans=n * (2 if regime == "complete_two_old" else 1),
                    reference_basis_dimension=base.universe.dimension,
                )
                emit(
                    "H2",
                    m,
                    n,
                    regime,
                    task,
                    label,
                    repeat,
                    p,
                    ref,
                    "OLD_NATIVE" if base.universe.dimension == x.shape[-1] else "OLD_REDUCED",
                    **budget,
                )
                if label == "GPA_ADD_LIFT":
                    raw_new = (
                        universe.new_scaler_.transform(x[:, m][:, None, :])[:, 0]
                        @ base.universe.base_.rotations_[0]
                    )
                    control = base.heads[task].predict(raw_new)
                    emit(
                        "H2",
                        m,
                        n,
                        regime,
                        task,
                        "NO_ALIGNMENT_OLD0",
                        repeat,
                        control,
                        ref,
                        "OLD_NATIVE",
                        anchor_labels_used=0,
                        additional_target_training_scans=n,
                        old_anchor_scans=0,
                    )
                    if task == "isup_ge2" and regime == "complete_two_old":
                        emit(
                            "H1",
                            m,
                            n,
                            regime,
                            task,
                            "NO_ALIGNMENT_OLD0",
                            repeat,
                            control,
                            ref,
                            "OLD_NATIVE",
                            anchor_labels_used=0,
                            additional_target_training_scans=n,
                            old_anchor_scans=0,
                        )
                if task == "isup_ge2" and regime == "complete_two_old":
                    emit(
                        "H1",
                        m,
                        n,
                        regime,
                        task,
                        label,
                        repeat,
                        p,
                        ref,
                        "OLD_NATIVE" if base.universe.dimension == x.shape[-1] else "OLD_REDUCED",
                        **budget,
                    )
        elif kind == "direct":
            for (task, label), model in payload["probes"].items():
                p = model.predict(x[:, m])
                ref = native_reference[m][task][:, -1]
                for regime in ("complete_two_old", "mixed_one_old"):
                    emit(
                        "H2",
                        m,
                        n,
                        regime,
                        task,
                        label,
                        repeat,
                        p,
                        ref,
                        "OLD_NATIVE",
                        anchor_labels_used=n,
                        additional_target_training_scans=n,
                        single_class_prior=model.prior is not None,
                    )
                if task == "isup_ge2":
                    emit(
                        "H1",
                        m,
                        n,
                        "complete_two_old",
                        task,
                        label,
                        repeat,
                        p,
                        ref,
                        "OLD_NATIVE",
                        anchor_labels_used=n,
                        additional_target_training_scans=n,
                        single_class_prior=model.prior is not None,
                    )
        elif kind == "large_reference":
            aligned = payload["refit_alignment"].transform(x)
            for task in TASKS:
                variants = {
                    "TARGET_LR_600": payload["target_models"][task].predict(x[:, m]),
                    "GPA_REFIT_600": payload["refit_heads"][task].predict(aligned[:, m]),
                }
                for label, p in variants.items():
                    ref = native_reference[m][task][:, -1]
                    for budget in data.config["anchor_budgets"]:
                        for rep in data.config["repeat_seeds"]:
                            for regime in ("complete_two_old", "mixed_one_old"):
                                emit(
                                    "H2",
                                    m,
                                    budget,
                                    regime,
                                    task,
                                    label,
                                    rep,
                                    p,
                                    ref,
                                    "OLD_NATIVE",
                                    anchor_labels_used=0,
                                    additional_target_training_scans=600,
                                    is_large_reference=True,
                                )
                            if task == "isup_ge2":
                                emit(
                                    "H1",
                                    m,
                                    budget,
                                    "complete_two_old",
                                    task,
                                    label,
                                    rep,
                                    p,
                                    ref,
                                    "OLD_NATIVE",
                                    anchor_labels_used=0,
                                    additional_target_training_scans=600,
                                    is_large_reference=True,
                                )
        elif kind == "h3_adapter":
            base, zold, oldp = base_for(spec["base_path"])
            universe = _restore(base, payload)
            weak = spec["weak"]
            zn = universe.transform_new(x[:, m])
            head = base.heads["isup_ge2"]
            ref = oldp["isup_ge2"][:, 0]
            for suffix, z in [("REPLACE", zn), ("ADD", (zold[:, 0] + zn) / 2)]:
                emit(
                    "H3",
                    m,
                    n,
                    "one_old",
                    "isup_ge2",
                    spec["method"] + "_" + suffix,
                    repeat,
                    head.predict(z),
                    ref,
                    "WEAK_NATIVE384" if base.universe.dimension == x.shape[-1] else "WEAK_REDUCED",
                    anchor_labels_used=0,
                    additional_target_training_scans=n,
                    old_anchor_scans=n,
                    reference_basis_dimension=base.universe.dimension,
                )
            if spec["method"] == "GPA_ADD_LIFT":
                raw_new = (
                    universe.new_scaler_.transform(x[:, m][:, None, :])[:, 0]
                    @ base.universe.base_.rotations_[0]
                )
                for suffix, z in [("REPLACE", raw_new), ("ADD", (zold[:, 0] + raw_new) / 2)]:
                    emit(
                        "H3",
                        m,
                        n,
                        "one_old",
                        "isup_ge2",
                        "NO_ALIGNMENT_" + suffix,
                        repeat,
                        head.predict(z),
                        ref,
                        "WEAK_NATIVE384",
                        anchor_labels_used=0,
                        additional_target_training_scans=n,
                    )
                emit(
                    "H3",
                    m,
                    n,
                    "one_old",
                    "isup_ge2",
                    "WEAK_NATIVE384",
                    repeat,
                    ref,
                    ref,
                    "WEAK_NATIVE384",
                    anchor_labels_used=0,
                    additional_target_training_scans=0,
                )
                if "refitted_head" in payload:
                    p = payload["refitted_head"].predict((zold[:, 0] + zn) / 2)
                    emit(
                        "H3",
                        m,
                        n,
                        "one_old",
                        "isup_ge2",
                        "HEAD_REFIT_600",
                        repeat,
                        p,
                        ref,
                        "WEAK_NATIVE384",
                        anchor_labels_used=0,
                        additional_target_training_scans=600,
                        is_large_reference=True,
                    )
            elif spec["method"] == "GPA_ADD":
                emit(
                    "H3",
                    m,
                    n,
                    "one_old",
                    "isup_ge2",
                    "WEAK_REDUCED",
                    repeat,
                    ref,
                    ref,
                    "WEAK_REDUCED",
                    anchor_labels_used=0,
                    additional_target_training_scans=0,
                    reference_basis_dimension=base.universe.dimension,
                )
        elif kind == "h3_baselines":
            weak = spec["weak"]
            native, old, oldp = base_for(payload["weak_base_path"])
            a = oldp["isup_ge2"][:, 0]
            b = payload["strong_fewshot"].predict(x[:, m])
            w = payload["weighted_weak_weight"]
            for label, p in {
                "STRONG_DIRECT_LR": b,
                "EQUAL_ENSEMBLE": (a + b) / 2,
                "WEIGHTED_ENSEMBLE": w * a + (1 - w) * b,
            }.items():
                emit(
                    "H3",
                    m,
                    n,
                    "one_old",
                    "isup_ge2",
                    label,
                    repeat,
                    p,
                    a,
                    "WEAK_NATIVE384",
                    anchor_labels_used=n,
                    additional_target_training_scans=n,
                    target_validation_scans_used=295 if label == "WEIGHTED_ENSEMBLE" else 0,
                    role_selection_budget_separate=True,
                )
        elif kind == "h3_large_reference":
            weak = spec["weak"]
            native, old, oldp = base_for(payload["weak_base_path"])
            ref = oldp["isup_ge2"][:, 0]
            large = payload["strong"].predict(x[:, m])
            concat = payload["concat"].predict(np.concatenate((x[:, weak], x[:, m]), 1))
            for budget in data.config["anchor_budgets"]:
                for rep in data.config["repeat_seeds"]:
                    for label, p in {
                        "CONCAT_600": concat,
                        "ENSEMBLE_600": (ref + large) / 2,
                    }.items():
                        emit(
                            "H3",
                            m,
                            budget,
                            "one_old",
                            "isup_ge2",
                            label,
                            rep,
                            p,
                            ref,
                            "WEAK_NATIVE384",
                            anchor_labels_used=0,
                            additional_target_training_scans=600,
                            is_large_reference=True,
                        )
    _npz(
        target,
        probabilities=np.stack(predictions),
        reference_probabilities=np.stack(references),
        patient_ids=np.array([data.cohort.rows[i]["patient_id"] for i in data.test_indices]),
    )
    write_csv(results / "prediction_rows.csv", rows)
    write_csv(results / "old_head_reference_metrics.csv", old_reference_rows)
    validate_lock(data, directory)
    receipt_value = dict(
        identity=identity,
        sha256=sha256(target),
        rows_sha256=sha256(results / "prediction_rows.csv"),
        prediction_rows=len(rows),
        patients=len(x),
    )
    write_json(receipt, receipt_value)
    return receipt_value


def report(data=None, output_dir=None):
    from .statistics import paired_distributions, paired_permutation_p

    data = data or build_practical_data()
    directory = _directory(output_dir)
    validate_lock(data, directory)
    results = directory / "results"
    receipt = json.loads((results / "predictions.json").read_text())
    if receipt["sha256"] != sha256(results / "predictions.npz") or receipt["rows_sha256"] != sha256(
        results / "prediction_rows.csv"
    ):
        raise ValueError("Practical evaluation predictions changed")
    rows = read_csv(results / "prediction_rows.csv")
    with np.load(results / "predictions.npz", allow_pickle=False) as archive:
        probabilities, references, ids = (
            archive["probabilities"],
            archive["reference_probabilities"],
            archive["patient_ids"],
        )
    if ids.tolist() != [data.cohort.rows[i]["patient_id"] for i in data.test_indices]:
        raise ValueError("Practical evaluation patient order changed")
    repeats = int(data.config.get("bootstrap_repeats", 2000))
    seed = int(data.config.get("bootstrap_seed", 20261111))
    categories = np.minimum(data.case_isup[data.test_indices], 3)
    centers = np.array([data.cohort.rows[i]["center"] for i in data.test_indices])
    counts = bootstrap_counts(categories, centers, repeats, seed)
    rng = np.random.default_rng(seed + 1)
    signs = rng.integers(0, 2, size=(repeats, len(ids)), dtype=np.uint8).astype(bool)
    repeat_weights = rng.multinomial(
        len(data.config["repeat_seeds"]),
        np.full(len(data.config["repeat_seeds"]), 1 / len(data.config["repeat_seeds"])),
        size=repeats,
    ) / len(data.config["repeat_seeds"])
    grouping = ("hypothesis", "target", "n", "anchor_regime", "task", "method")
    groups = {}
    for index, row in enumerate(rows):
        key = tuple(row[column] for column in grouping)
        groups.setdefault(key, []).append(index)
    panels, stats, summary, replicate_rows = {}, {}, [], []
    for key, indices in sorted(groups.items()):
        order = sorted(indices, key=lambda index: int(rows[index]["repeat_seed"]))
        p, ref = probabilities[order], references[order]
        if len(p) != len(data.config["repeat_seeds"]):
            raise ValueError("A practical group is missing or duplicating anchor repeats")
        if {int(rows[i]["repeat_seed"]) for i in order} != set(data.config["repeat_seeds"]):
            raise ValueError(
                "Practical group does not contain the exact registered repeat identities"
            )
        y = data.labels[key[4]][data.test_indices]
        distribution = paired_distributions(y, p, counts, repeat_weights)
        reference_distribution = paired_distributions(y, ref, counts, repeat_weights)
        auc = np.array([roc_auc_score(y, value) for value in p])
        ap = np.array([average_precision_score(y, value) for value in p])
        ref_auc = np.array([roc_auc_score(y, value) for value in ref])
        delta = distribution["auroc"] - reference_distribution["auroc"]
        point = float(auc.mean())
        reference_point = float(ref_auc.mean())
        record = dict(
            zip(grouping, key, strict=True),
            auroc=point,
            auroc_ci_low=confidence_interval(distribution["auroc"])[0],
            auroc_ci_high=confidence_interval(distribution["auroc"])[1],
            auprc=float(ap.mean()),
            auprc_ci_low=confidence_interval(distribution["auprc"])[0],
            auprc_ci_high=confidence_interval(distribution["auprc"])[1],
            seed_sd=float(auc.std(ddof=1)) if len(auc) > 1 else 0.0,
            anchor_repeats=len(p),
            patients=len(y),
            reference_method=rows[order[0]]["reference_method"],
            reference_auroc=reference_point,
            retention=(point - 0.5) / (reference_point - 0.5) if reference_point > 0.5 else None,
            delta_vs_reference=point - reference_point,
            delta_reference_ci_low=confidence_interval(delta)[0],
            delta_reference_ci_high=confidence_interval(delta)[1],
            noninferiority_margin=0.03,
            noninferiority_uncorrected_ci_pass=confidence_interval(delta)[0] > -0.03,
            noninferiority_scope="exploratory uncorrected paired CI; not a familywise noninferiority claim",
            additional_target_training_scans=rows[order[0]].get(
                "additional_target_training_scans", ""
            ),
            anchor_labels_used=rows[order[0]].get("anchor_labels_used", ""),
            single_class_repeats=sum(rows[i].get("single_class_prior") == "True" for i in order),
            original_test_already_examined=True,
            available_anchor_total_scans=int(key[2]) * (3 if key[3] == "complete_two_old" else 2),
            used_old_anchor_scans=rows[order[0]].get("old_anchor_scans", "0"),
            used_anchor_total_scans=(
                min(int(key[2]), int(rows[order[0]].get("additional_target_training_scans") or 0))
                + int(rows[order[0]].get("old_anchor_scans") or 0)
            )
            if rows[order[0]].get("is_large_reference") != "True"
            else None,
        )
        if key[0] == "H3":
            record.update(
                role_selection_new_training_scans=600,
                role_selection_new_validation_scans=295,
                strict_n_new_target_scan_claim=False,
            )
        summary.append(record)
        panels[key] = p
        stats[key] = distribution
        for j, index in enumerate(order):
            replicate_rows.append(
                dict(
                    rows[index],
                    auroc=float(auc[j]),
                    auprc=float(ap[j]),
                    reference_auroc=float(ref_auc[j]),
                )
            )
    # Three related threshold heads share one adapter and the same patient blocks.
    macro_groups = {}
    for key in panels:
        if key[0] == "H2":
            group = key[:4] + (key[5],)
            macro_groups.setdefault(group, []).append(key)
    macro_panels = {}
    for group, keys in macro_groups.items():
        if {key[4] for key in keys} != set(TASKS):
            raise ValueError("Missing H2 endpoint head for shared adapter comparison")
        keys = sorted(keys, key=lambda key: TASKS.index(key[4]))
        values = np.stack([panels[key] for key in keys], axis=-1)
        distribution = {
            metric: np.mean([stats[key][metric] for key in keys], axis=0)
            for metric in ("auroc", "auprc")
        }
        source_records = [
            next(row for row in summary if tuple(str(row.get(k, "")) for k in grouping) == key)
            for key in keys
        ]
        record = dict(
            hypothesis="H2",
            target=group[1],
            n=group[2],
            anchor_regime=group[3],
            task="macro",
            method=group[4],
            auroc=float(np.mean([r["auroc"] for r in source_records])),
            auprc=float(np.mean([r["auprc"] for r in source_records])),
            auroc_ci_low=confidence_interval(distribution["auroc"])[0],
            auroc_ci_high=confidence_interval(distribution["auroc"])[1],
            auprc_ci_low=confidence_interval(distribution["auprc"])[0],
            auprc_ci_high=confidence_interval(distribution["auprc"])[1],
            seed_sd=float(
                np.mean(
                    [
                        [
                            roc_auc_score(data.labels[key[4]][data.test_indices], p)
                            for p in panels[key]
                        ]
                        for key in keys
                    ],
                    axis=0,
                ).std(ddof=1)
            ),
            anchor_repeats=len(values),
            patients=len(ids),
            reference_method=source_records[0]["reference_method"],
            reference_auroc=float(np.mean([r["reference_auroc"] for r in source_records])),
            retention=None,
            original_test_already_examined=True,
        )
        summary.append(record)
        macro_panels[group] = (values, distribution)
    effects = []

    def compare(key_a, key_b, family):
        if key_a not in panels or key_b not in panels:
            return
        y = data.labels[key_a[4]][data.test_indices]
        test = paired_permutation_p(y, panels[key_a], panels[key_b], signs)
        difference = stats[key_a]["auroc"] - stats[key_b]["auroc"]
        effects.append(
            dict(
                zip(grouping, key_a, strict=True),
                comparison=key_a[5] + " - " + key_b[5],
                delta=float(test["difference"]),
                ci_low=confidence_interval(difference)[0],
                ci_high=confidence_interval(difference)[1],
                p_value=float(test["p_value"]),
                family=family,
            )
        )

    for target_name in NAMES:
        compare(
            ("H1", target_name, "20", "complete_two_old", "isup_ge2", "GPA_ADD_LIFT"),
            ("H1", target_name, "20", "complete_two_old", "isup_ge2", "PAIRWISE_ADD_LIFT"),
            "H1_secondary_pairwise_n20",
        )
        for control in ("NO_ALIGNMENT_OLD0", "SHUFFLED_GPA_ADD_LIFT"):
            compare(
                ("H1", target_name, "20", "complete_two_old", "isup_ge2", "GPA_ADD_LIFT"),
                ("H1", target_name, "20", "complete_two_old", "isup_ge2", control),
                "H1_secondary_" + control + "_n20",
            )
        for n in ("10", "20"):
            for method in ("DIRECT_LR", "KNN"):
                compare(
                    ("H1", target_name, n, "complete_two_old", "isup_ge2", "GPA_ADD_LIFT"),
                    ("H1", target_name, n, "complete_two_old", "isup_ge2", method),
                    "H1_primary_LIFT_n20" if n == "20" else "H1_secondary_LIFT_n10",
                )
                compare(
                    ("H1", target_name, n, "complete_two_old", "isup_ge2", "GPA_ADD"),
                    ("H1", target_name, n, "complete_two_old", "isup_ge2", method),
                    "H1_secondary_reduced_n" + n,
                )
        for h2_n, regime in (
            ("5", "complete_two_old"),
            ("10", "mixed_one_old"),
            ("20", "complete_two_old"),
            ("20", "mixed_one_old"),
        ):
            a = ("H2", target_name, h2_n, regime, "GPA_ADD_LIFT")
            b = ("H2", target_name, h2_n, regime, "DIRECT_LR")
            if a in macro_panels and b in macro_panels:
                pa, da = macro_panels[a]
                pb, db = macro_panels[b]
                y = np.stack([data.labels[task][data.test_indices] for task in TASKS], axis=1)
                test = paired_permutation_p(y, pa, pb, signs)
                delta = da["auroc"] - db["auroc"]
                effects.append(
                    dict(
                        hypothesis="H2",
                        target=target_name,
                        n=h2_n,
                        anchor_regime=regime,
                        task="macro",
                        method="GPA_ADD_LIFT",
                        comparison="GPA_ADD_LIFT - DIRECT_LR",
                        delta=float(test["difference"]),
                        ci_low=confidence_interval(delta)[0],
                        ci_high=confidence_interval(delta)[1],
                        p_value=float(test["p_value"]),
                        family="H2_scan_budget15_20" if h2_n != "20" else "H2_secondary_macro_n20",
                    )
                )
    roles = json.loads((directory / "roles.json").read_text())
    strong = NAMES[roles["strong"]]
    for suffix in ("REPLACE", "ADD"):
        compare(
            ("H3", strong, "20", "one_old", "isup_ge2", "GPA_ADD_LIFT_" + suffix),
            ("H3", strong, "20", "one_old", "isup_ge2", "NO_ALIGNMENT_" + suffix),
            "H3_secondary_no_alignment_n20",
        )
        compare(
            ("H3", strong, "20", "one_old", "isup_ge2", "GPA_ADD_LIFT_" + suffix),
            ("H3", strong, "20", "one_old", "isup_ge2", "WEAK_NATIVE384"),
            "H3_native_n20",
        )
        for baseline in ("EQUAL_ENSEMBLE", "WEIGHTED_ENSEMBLE"):
            compare(
                ("H3", strong, "20", "one_old", "isup_ge2", "GPA_ADD_LIFT_" + suffix),
                ("H3", strong, "20", "one_old", "isup_ge2", baseline),
                "H3_secondary_ensemble_n20",
            )
    for family in {row["family"] for row in effects}:
        members = [row for row in effects if row["family"] == family]
        adjusted = holm_adjust([row["p_value"] for row in members])
        for row, value in zip(members, adjusted, strict=True):
            row["p_holm"] = float(value)
    if not data.config.get("synthetic_test_fixture", False):
        required = {"H1_primary_LIFT_n20": 6, "H2_scan_budget15_20": 6, "H3_native_n20": 2}
        for family, count in required.items():
            if sum(row["family"] == family for row in effects) != count:
                raise ValueError(f"Missing required practical primary contrasts: {family}")
    write_csv(results / "summary.csv", summary)
    write_csv(results / "replicates.csv", replicate_rows)
    if effects:
        write_csv(results / "paired_effects.csv", effects)
    write_json(
        results / "report_protocol.json",
        dict(
            data_fingerprint=data.fingerprint,
            pretest_lock_sha256=sha256(directory / "pretest_lock.json"),
            bootstrap_repeats=repeats,
            bootstrap_seed=seed,
            patient_strata="center by ISUP0/1/2/3plus",
            hierarchical_anchor_repeat_resampling=True,
            p_value_method="paired patient-block prediction swaps shared across anchor repeats and endpoint heads; conditional on observed anchor draws",
            original_test_already_examined=True,
            scope="exploratory followup; no independent confirmatory claim",
            summary_rows=len(summary),
            effect_rows=len(effects),
            output_sha256={
                name: sha256(results / name)
                for name in ["summary.csv", "replicates.csv"]
                + (["paired_effects.csv"] if effects else [])
            },
        ),
    )
    validate_lock(data, directory)
    return summary
