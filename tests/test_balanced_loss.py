"""Supplemental loss semantics, validation firewall and immutable-source lifecycle."""

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.classical import LinearViews, view_features
from medicalprohrust.experiments.data import Cohort, sha256, write_json
from medicalprohrust.experiments.metrics import mean_missing_auc
from scripts import run_balanced_loss_ablation as module


@dataclass
class FrozenBundle:
    scales: np.ndarray
    head: object

    def representation(self, x):
        return x * self.scales

    def predict(self, x):
        return self.head.predict(self.representation(x))


class GuardedCohort(Cohort):
    allow_test = False

    def labels(self, indices):
        if not self.allow_test:
            assert all(self.rows[i]["split"] != "test" for i in indices)
        return super().labels(indices)


@pytest.fixture(autouse=True)
def threads():
    with threadpool_limits(2):
        yield


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "BOOTSTRAP_REPEATS", 40)
    rng = np.random.default_rng(43)
    x = rng.normal(size=(60, 3, 5, 4)).astype(np.float32)
    y = np.r_[np.zeros(30, int), np.ones(10, int), np.tile([0, 1], 10)]
    x[:, :, :, 0] += y[:, None, None] * 0.8
    rows = [
        dict(
            patient_id=str(i),
            study_id=str(i),
            label=str(y[i]),
            center="a" if i % 2 else "b",
            split="train" if i < 40 else "val" if i < 50 else "test",
        )
        for i in range(60)
    ]
    cohort = GuardedCohort(x, rows, "synthetic-feature-sha", tmp_path / "features.npz")
    original = tmp_path / "original"
    plan = tmp_path / "plan.md"
    plan.write_text("section 9: primary unweighted BCE, balanced loss ablation\n")
    core, artifacts = {}, {}
    features = cohort.patient_features()
    for method, seeds in {**module.METHOD_SEEDS, "E1": (11,)}.items():
        for seed in seeds:
            scales = np.array([1, seed / 11, 0.3, 2.0])
            head = LinearViews(c=0.1).fit(features[:40] * scales, y[:40])
            bundle = FrozenBundle(scales, head)
            folder = original / "B/core" / method / f"seed_{seed}"
            folder.mkdir(parents=True)
            joblib.dump(bundle, folder / "bundle.joblib")
            selected = folder / "selection.json"
            write_json(
                selected,
                dict(
                    method=method,
                    seed=seed,
                    threshold=0.3,
                    bundle_sha256=sha256(folder / "bundle.joblib"),
                ),
            )
            core[str(selected.relative_to(original))] = sha256(selected)
            path = folder / "bundle.joblib"
            artifacts[str(path.relative_to(original))] = sha256(path)
    write_json(
        original / "pretest_lock.json",
        dict(
            cohort_identity=module.cohort_identity(cohort),
            package_code_sha256={},
            core_bundles=core,
            artifact_sha256=artifacts,
        ),
    )
    review = tmp_path / "review.json"
    write_json(
        review, dict(status="PASS", reviewed_sha256={module.SCRIPT_NAME: sha256(module.SCRIPT)})
    )
    output = original / "balanced_loss"
    return cohort, original, output, plan, review


def test_balanced_fit_equals_explicit_train_class_weighted_patient_loss():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(30, 3, 4))
    y = np.r_[np.zeros(24, int), np.ones(6, int)]
    val = rng.normal(size=(10, 3, 4))
    vy = np.tile([0, 1], 5)
    model, pred, info = module.fit_balanced_head(x, y, val, vy)
    assert info["class_weights"] == {"0": 0.625, "1": 2.5}
    views = view_features(x)
    labels = np.repeat(y, 7)
    reference = LogisticRegression(C=model.C, max_iter=2000, tol=1e-6, solver="lbfgs").fit(
        views.reshape(-1, 4), labels, sample_weight=np.where(labels == 0, 0.625, 2.5) / 7
    )
    np.testing.assert_allclose(model.coef_, reference.coef_, atol=1e-10)
    np.testing.assert_allclose(model.intercept_, reference.intercept_, atol=1e-10)
    assert info["validation_mean_missing_auroc"] == mean_missing_auc(vy, pred)
    best = max(info["trials"], key=lambda row: (row["validation_mean_missing_auroc"], -row["C"]))
    assert best["C"] == model.C


def test_selection_refuses_unreviewed_code_and_original_output(experiment):
    cohort, original, output, plan, review = experiment
    write_json(review, dict(status="PASS", reviewed_sha256={module.SCRIPT_NAME: "wrong"}))
    with pytest.raises(ValueError, match="review"):
        module.select(cohort, original, output, plan, review)
    assert not output.exists()
    with pytest.raises(ValueError, match="original"):
        module.output_directory(original, original / "B/core/GPA")


def test_selection_evaluation_report_preserve_primary_and_do_not_select_on_test(experiment):
    cohort, original, output, plan, review = experiment
    before = {str(p): sha256(p) for p in original.rglob("*") if p.is_file()}
    lock = module.select(cohort, original, output, plan, review)
    assert not (output / "predictions").exists()
    assert "primary test was opened" in lock["disclosure"]
    assert len(json.loads((output / "selection/index.json").read_text())["records"]) == 7
    assert module.select(cohort, original, output, plan, review) == lock
    cohort.allow_test = True
    module.evaluate(cohort, original, output, plan, review)
    summary = module.report(cohort, original, output, plan, review)
    with np.load(output / "predictions/GCPA.npz") as data:
        expected = np.mean(
            [mean_missing_auc(cohort.labels(cohort.indices("test")), p) for p in data["balanced"]]
        )
    actual = next(r for r in summary if r["method"] == "GCPA" and r["loss"] == "balanced")
    assert actual["mean_missing_auroc"] == expected
    for name, checksum in before.items():
        assert sha256(name) == checksum
    assert (output / "paired_deltas.csv").exists()
    assert (output / "report.md").exists()


def test_supplemental_and_original_tampering_block_test_access(experiment):
    cohort, original, output, plan, review = experiment
    module.select(cohort, original, output, plan, review)
    head = output / "selection/GPA/seed_11/head.joblib"
    head.write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        module.evaluate(cohort, original, output, plan, review)
    assert not (output / "predictions").exists()
    bundle = original / "B/core/GCPA/seed_11/bundle.joblib"
    bundle.write_bytes(b"changed")
    with pytest.raises(ValueError, match="bundle"):
        module.evaluate(cohort, original, output, plan, review)


def test_paired_delta_point_is_observed_metric_difference(experiment):
    cohort, original, output, plan, review = experiment
    module.select(cohort, original, output, plan, review)
    cohort.allow_test = True
    module.evaluate(cohort, original, output, plan, review)
    summary = module.report(cohort, original, output, plan, review)
    import csv

    with (output / "paired_deltas.csv").open() as stream:
        row = next(
            r
            for r in csv.DictReader(stream)
            if r["method"] == "GCPA" and r["metric"] == "mean_missing_auroc"
        )
    points = {r["loss"]: r["mean_missing_auroc"] for r in summary if r["method"] == "GCPA"}
    assert float(row["balanced_minus_unweighted"]) == points["balanced"] - points["unweighted"]
