"""Visibility, pairing, patient-weighting and locked lifecycle of ablations."""

from pathlib import Path

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.data import Cohort, sha256, write_json
from medicalprohrust.experiments.extensions import (
    DATA_SEED,
    ObservedStandardizer,
    SubsetLinearHead,
    _scenario,
    derange_correspondences,
    evaluate_extensions,
    fit_extension,
    predict_extension_bundle,
    presets,
    scenario_split,
    select_extensions,
    training_observed_masks,
)


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        yield
    torch.set_num_threads(old)


def synthetic(n=120, dimension=8):
    rng = np.random.default_rng(111)
    x = rng.normal(size=(n, 3, dimension))
    y = np.tile([0, 1], n // 2)
    x[:, :, 0] += y[:, None] * 0.7
    return x, y


def test_presets_cover_requested_dimensions_and_stress_budgets():
    scenarios = presets()
    assert len({s["id"] for s in scenarios}) == len(scenarios) == 36
    assert {s["alignment_pairs"] for s in scenarios if s["group"] == "budget"} == {
        50,
        100,
        250,
        500,
        885,
    }
    assert {s["corruption"] for s in scenarios if s["group"] == "correspondence"} == {
        0,
        0.1,
        0.25,
        0.5,
        1,
    }
    assert {s["levels"] for s in scenarios if s["group"] == "slice_levels"} == {1, 3, 5}
    assert {s["heldout_center"] for s in scenarios if s["group"] == "center_holdout"} == {
        "PCNN",
        "RUMC",
        "ZGT",
    }


def test_observed_scaler_excludes_hidden_sentinels():
    x, _ = synthetic()
    observed = training_observed_masks(len(x), 0.9)
    sentinel = x.copy()
    sentinel[~observed] = np.nan
    a = ObservedStandardizer().fit(x, observed)
    b = ObservedStandardizer().fit(sentinel, observed)
    np.testing.assert_array_equal(a.means, b.means)
    np.testing.assert_array_equal(a.scales, b.scales)
    np.testing.assert_array_equal(a.transform(x, observed), b.transform(sentinel, observed))
    assert (b.transform(sentinel, observed)[~observed] == 0).all()


def test_derangements_are_real_deterministic_and_do_not_change_reference():
    x, _ = synthetic(100)
    corrupted, info = derange_correspondences(x, 0.25)
    mapping = np.array(info["mapping"])
    np.testing.assert_array_equal(corrupted[:, 0], x[:, 0])
    assert np.sum(mapping[1] != np.arange(len(x))) == 25
    assert np.sum(mapping[2] != np.arange(len(x))) == 25
    for m in [1, 2]:
        np.testing.assert_array_equal(corrupted[:, m], x[mapping[m], m])
        np.testing.assert_array_equal(np.sort(mapping[m]), np.arange(len(x)))
    repeat, other = derange_correspondences(x, 0.25)
    np.testing.assert_array_equal(repeat, corrupted)
    assert other == info


def test_corruption_fits_maps_but_head_uses_true_patient_rows(monkeypatch):
    import medicalprohrust.experiments.extensions as module

    fitted = []

    class IdentityAlignment:
        def __init__(self, **kwargs):
            self.diagnostics = {}

        def fit(self, x):
            fitted.append(x.copy())
            return self

        def transform(self, x):
            return x

    monkeypatch.setattr(module, "Alignment", IdentityAlignment)
    x, y = synthetic(100)
    scenario = _scenario("noise", "correspondence", corruption=1)
    bundle, pred, _ = fit_extension(scenario, "GPA", x[:80], y[:80], x[80:], y[80:])
    scaler = ObservedStandardizer().fit(x[:80])
    true = scaler.transform(x[:80])
    expected = SubsetLinearHead(bundle.head.c).fit(true, y[:80]).predict(scaler.transform(x[80:]))
    np.testing.assert_allclose(pred, expected, atol=0, rtol=0)
    assert not np.array_equal(fitted[0][:, 1], true[:, 1])


def test_alignment_budgets_are_nested_and_scaler_still_sees_all_train():
    x, y = synthetic(100)
    selections = []
    for n in [10, 20]:
        scenario = _scenario(f"b{n}", "budget", alignment_pairs=n)
        bundle, pred, info = fit_extension(scenario, "GPA", x[:80], y[:80], x[80:], y[80:])
        selections.append(info["alignment_pair_indices"])
        assert bundle.scaler.observed_counts == [80, 80, 80]
        assert pred.shape == (20, 7)
    assert selections[0] == selections[1][:10]


def test_two_space_outputs_are_three_unique_subsets():
    x, y = synthetic(80)
    scenario = _scenario("two", "spaces", sequence_indices=[0, 2])
    for method in ["RAW", "E1", "GPA"]:
        bundle, pred, _ = fit_extension(scenario, method, x[:60], y[:60], x[60:], y[60:])
        assert pred.shape == (20, 3)
        assert bundle.scaler.observed_counts == [60, 60]


def test_incomplete_alignment_uses_only_complete_bags_and_censored_head_inputs():
    x, y = synthetic(120)
    observed = training_observed_masks(100, 0.6, DATA_SEED)
    scenario = _scenario("incomplete", "incomplete_train", incomplete_fraction=0.6, gcpa_epochs=2)
    sentinel = x[:100].copy()
    sentinel[~observed] = np.nan
    a, pa, info = fit_extension(scenario, "GPA", x[:100], y[:100], x[100:], y[100:])
    b, pb, _ = fit_extension(scenario, "GPA", sentinel, y[:100], x[100:], y[100:])
    np.testing.assert_allclose(pa, pb, atol=0, rtol=0)
    assert info["complete_bags"] == 40
    assert observed[np.array(info["alignment_pair_indices"])].all()
    assert a.scaler.observed_counts == b.scaler.observed_counts


def test_center_holdout_selection_never_reads_original_test_labels(tmp_path):
    x, _ = synthetic(120)
    rows = [
        dict(
            patient_id=str(i),
            label=str(i % 2),
            center=["PCNN", "RUMC", "ZGT"][i % 3],
            split="train" if i < 60 else "val" if i < 90 else "test",
        )
        for i in range(120)
    ]

    class GuardedCohort(Cohort):
        def labels(self, indices):
            assert all(self.rows[i]["split"] != "test" for i in indices)
            return super().labels(indices)

    cohort = GuardedCohort(x[:, :, None, :].repeat(5, 2), rows, "synthetic", tmp_path / "none.npz")
    scenario = _scenario("center", "center_holdout", heldout_center="ZGT")
    train, val, evaluate = scenario_split(cohort, scenario)
    assert not set(train) & set(val)
    assert not set(train) & set(evaluate)
    assert not set(val) & set(evaluate)
    assert all(rows[i]["center"] != "ZGT" and rows[i]["split"] != "test" for i in np.r_[train, val])
    assert all(rows[i]["center"] == "ZGT" for i in evaluate)


def test_distillation_is_crossfit_and_test_inference_is_t2_only():
    x, y = synthetic(100)
    scenario = _scenario("distill", "distillation", source_only=True)
    bundle, pred, info = fit_extension(scenario, "DISTILL", x[:80], y[:80], x[80:], y[80:])
    assert pred.shape == (20, 1)
    assert len(info["teacher_oof_predictions"]) == 80
    for fold in info["teacher_folds"]:
        assert not set(fold["fit_indices"]) & set(fold["holdout_indices"])
    foreign = x[80:].copy()
    foreign[:, 1:] = np.nan
    np.testing.assert_allclose(bundle.predict(foreign), pred, rtol=0, atol=0)
    np.testing.assert_allclose(bundle.predict_t2(x[80:, 0]), pred, rtol=0, atol=0)


def test_extension_selection_and_lock_validation(tmp_path):
    x, y = synthetic(80)
    rows = [
        dict(
            patient_id=str(i),
            label=str(y[i]),
            center="synthetic",
            split="train" if i < 40 else "val" if i < 60 else "test",
        )
        for i in range(80)
    ]
    cohort = Cohort(
        x[:, :, None, :].repeat(5, 2).astype("f"), rows, "synthetic", tmp_path / "cache.npz"
    )
    directory = tmp_path / "extensions"
    records = select_extensions(cohort, directory, ["spaces_t2w_hbv"], seeds=(11,))
    assert len(records) == 4
    selection_hashes = {r["id"]: sha256(Path(r["directory"]) / "selection.json") for r in records}
    repeated = select_extensions(cohort, directory, ["spaces_t2w_hbv"], seeds=(11,))
    assert repeated == records
    assert not list(directory.glob("**/test_pred.npy"))
    lock = tmp_path / "lock.json"
    write_json(lock, dict(feature_sha256="synthetic", extension_bundles={}))
    with pytest.raises(ValueError, match="not included"):
        evaluate_extensions(cohort, lock, directory)
    assert not list(directory.glob("**/test_pred.npy"))
    write_json(lock, dict(feature_sha256="synthetic", extension_bundles=selection_hashes))
    metrics = evaluate_extensions(cohort, lock, directory)
    assert len(metrics) == 12
    folder = Path(records[0]["directory"])
    prediction = predict_extension_bundle(folder, cohort.patient_features()[60:])
    assert prediction.shape == (20, 3)
    assert (directory / "metrics.csv").exists()


@pytest.mark.parametrize("family", ["F1", "hemis", "embracenet", "sfusion"])
def test_bound_strongest_fusion_refits_two_space_inputs_without_fake_subsets(family):
    x, y = synthetic(80)
    scenario = _scenario("two", "spaces", sequence_indices=[0, 2])
    config = {"C": 0.1} if family == "F1" else dict(hidden_size=8, max_epochs=2, patience=2)
    binding = dict(
        family=family, config=config, source_selection_sha256="synthetic-validation-selection"
    )
    bundle, pred, info = fit_extension(
        scenario,
        "LEARNED",
        x[:60],
        y[:60],
        x[60:],
        y[60:],
        learned_comparator=binding,
    )
    assert pred.shape == (20, 3)
    np.testing.assert_allclose(bundle.predict(x[60:][:, [0, 2]]), pred, rtol=0, atol=0)
    assert info["head"]["selection_provenance"] == binding
    if family != "F1":
        assert info["head"]["config"]["validation_masks"] == [
            [True, False, False],
            [False, False, True],
            [True, False, True],
        ]


def test_attention_mil_is_slice_permutation_invariant_and_missing_safe():
    from medicalprohrust.experiments.extensions import AttentionMILClassifier, fit_mil_scenario
    from medicalprohrust.experiments.fusion import subset_masks

    torch.manual_seed(4)
    model = AttentionMILClassifier(input_dim=8, hidden_size=8, dropout=0).eval()
    x = torch.randn(7, 3, 5, 8)
    mask = subset_masks()
    with torch.inference_mode():
        original = model(x, mask)
        permuted = model(x[:, :, [3, 1, 4, 0, 2]], mask)
        sentinel = x.clone()
        sentinel[~mask] = torch.nan
        hidden = model(sentinel, mask)
    torch.testing.assert_close(original, permuted, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(original, hidden, atol=0, rtol=0)
    x.requires_grad_(True)
    model(x, mask).sum().backward()
    assert (x.grad[~mask] == 0).all()
    train, y = synthetic(60)
    slices = np.repeat(train[:, :, None, :], 5, axis=2)
    scenario = _scenario("mil", "attention_mil", head="attention_mil")
    config = dict(
        hidden_size=8,
        learning_rate=1e-3,
        weight_decay=1e-4,
        max_epochs=2,
        patience=2,
        batch_size=16,
    )
    bundle, p, info = fit_mil_scenario(
        scenario, slices[:40], y[:40], slices[40:], y[40:], head_config=config
    )
    assert p.shape == (20, 7)
    assert not info["slice_labels_used"]
    expected = slices[:40].transpose(0, 2, 1, 3).reshape(40 * 5, 3, 8).mean(0)
    np.testing.assert_allclose(bundle.scaler.means, expected)
    np.testing.assert_allclose(bundle.predict(slices[40:]), p, atol=0, rtol=0)


def test_center_comparator_family_selection_has_no_heldout_center_or_test_labels(
    tmp_path, monkeypatch
):
    import medicalprohrust.experiments.neural_runner as neural
    from medicalprohrust.experiments.extensions import select_center_comparator

    x, y = synthetic(120)
    rows = [
        dict(
            patient_id=str(i),
            label=str(y[i]),
            center=["PCNN", "RUMC", "ZGT"][i % 3],
            split="train" if i < 60 else "val" if i < 90 else "test",
        )
        for i in range(120)
    ]
    cohort = Cohort(
        x[:, :, None, :].repeat(5, 2).astype("f"),
        rows,
        "source_synthetic",
        tmp_path / "features.npz",
    )
    calls = []

    def fake_select(kind, source, output_dir, seeds):
        development = np.r_[source.indices("train"), source.indices("val")]
        assert all(rows[i]["center"] != "ZGT" and rows[i]["split"] != "test" for i in development)
        assert all(
            source.rows[i]["split"] == "unused"
            for i, row in enumerate(rows)
            if row["center"] == "ZGT" or row["split"] == "test"
        )
        calls.append(kind)
        data = dict(
            selected_trial=0,
            selected_config=dict(hidden_size=8, max_epochs=2, patience=2),
            trials=[dict(val_mean_missing_auc=0.99, parameter_count=100)],
        )
        write_json(Path(output_dir) / "selection.json", data)
        return data

    monkeypatch.setattr(neural, "select_cohort", fake_select)
    scenario = _scenario("center_ZGT", "center_holdout", heldout_center="ZGT")
    directory = tmp_path / "center"
    binding = select_center_comparator(cohort, scenario, directory)
    assert binding["selected_using"] == "source_center_inner_validation_only"
    assert binding["family"] in {"concat_mlp", "hemis", "embracenet", "sfusion"}
    assert len(calls) == 4
    again = select_center_comparator(cohort, scenario, directory)
    assert again == binding
    assert len(calls) == 4
