"""Synthetic-only tests for the isolated practical experiment lifecycle."""

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from medicalprohrust.experiments.data import Cohort, sha256, write_json
from medicalprohrust.practical.data import PracticalData, _hash
from medicalprohrust.practical.onboarding import FrozenUniverse
from medicalprohrust.practical.runner import (
    BaseBundle,
    _adapter_state,
    _restore,
    _select,
    create_lock,
    direct_probe,
    evaluate,
    expected_record_ids,
    fit_binary,
    new_adapter,
    report,
    validate_lock,
)


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        yield
    torch.set_num_threads(old)


def test_anchor_only_cv_and_single_class_baselines():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(12, 8))
    y = np.tile([0, 1], 6)
    model, metadata = direct_probe(x, y, 11)
    assert len(metadata["folds"]) == 3
    for fold in metadata["folds"]:
        assert not set(fold["fit_indices"]) & set(fold["holdout_indices"])
    all_negative = np.zeros(5, dtype=int)
    prior, details = direct_probe(x[:5], all_negative, 11)
    assert prior.prior == pytest.approx(1 / 7)
    assert details["policy"] == "Laplace_prior"
    np.testing.assert_array_equal(prior.predict(x), np.full(len(x), 1 / 7))
    minority = np.array([0, 0, 0, 0, 1])
    _, details = direct_probe(x[:5], minority, 11)
    assert details["policy"] == "fixed_C1_minority1"
    assert not details["cv"]
    knn = fit_binary(x[:5], all_negative, kind="knn")
    assert knn.prior == pytest.approx(1 / 7)


@pytest.mark.parametrize("old_spaces", [1, 2])
def test_adapter_packet_roundtrip_for_all_native_and_reduced_policies(old_spaces):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, old_spaces, 12))
    anchors = rng.normal(size=(10, 12))
    test = rng.normal(size=(8, 12))
    for dimension, policies in [
        (4, [("GPA_ADD", None), ("RIDGE_ADD", None)]),
        (8, [("GPA_ADD", None), ("RIDGE_ADD", None)]),
        (
            12,
            [
                ("GPA_ADD_FULL", None),
                ("GPA_ADD_LIFT", 4),
                ("RIDGE_ADD", None),
                ("PAIRWISE_ADD_FULL", None),
                ("PAIRWISE_ADD_LIFT", 4),
            ],
        ),
    ]:
        method = "GPA_ADD_FULL" if dimension == 12 else "GPA_ADD"
        base = BaseBundle(
            FrozenUniverse(method, dimension=dimension).fit_base(x),
            {},
            tuple(range(old_spaces)),
            {},
        )
        before = base.universe.transform_old(x)
        digest = base.universe.base_state_digest_
        for policy, k in policies:
            universe = new_adapter(base, policy, k).fit_new(anchors, x[:10])
            packet = dict(adapter_method=policy, anchor_dimension=k, state=_adapter_state(universe))
            restored = _restore(base, packet)
            np.testing.assert_array_equal(
                universe.transform_new(test), restored.transform_new(test)
            )
            np.testing.assert_array_equal(before, restored.transform_old(x))
            assert restored.base_state_digest_ == digest
            assert base.universe.base_state_digest_ == digest
            assert not hasattr(base.universe, "new_map_")


def synthetic_data(tmp_path):
    rng = np.random.default_rng(19)
    n = 120
    d = 16
    grades = np.arange(n) % 4
    latent = rng.normal(size=(n, d))
    latent[:, 0] += grades * 0.7
    features = np.stack(
        [
            latent @ np.linalg.qr(rng.normal(size=(d, d)))[0] + 0.05 * rng.normal(size=(n, d))
            for _ in range(3)
        ],
        1,
    )
    feature_path = tmp_path / "features.npz"
    np.savez_compressed(feature_path, features=features)
    config = dict(
        anchor_budgets=[5, 10, 20],
        repeat_seeds=[11, 12],
        secondary_dimension_anchor_budgets=[],
        synthetic_test_fixture=True,
        bootstrap_repeats=20,
    )
    config_path = tmp_path / "config.json"
    write_json(config_path, config)
    rows = [
        dict(
            patient_id=str(i),
            study_id=str(i),
            center=["A", "B"][i % 2],
            label=str(int(grades[i] >= 2)),
            split="train" if i < 72 else "val" if i < 96 else "test",
        )
        for i in range(n)
    ]
    cohort = Cohort(
        np.repeat(features[:, :, None, :], 5, 2).astype("f"),
        rows,
        sha256(feature_path),
        feature_path,
    )
    labels = {f"isup_ge{k}": (grades >= k).astype(np.uint8) for k in (1, 2, 3)}
    source = np.arange(48)
    anchors = np.arange(48, 72)
    val = np.arange(72, 96)
    test = np.arange(96, 120)
    paths = dict(features=feature_path, config=config_path)
    data = PracticalData(
        cohort,
        source,
        anchors,
        val,
        test,
        labels,
        grades,
        config,
        config_path,
        paths,
        {k: sha256(p) for k, p in paths.items()},
        "",
    )
    data.fingerprint = _hash(data.identity_payload())
    return data


def test_synthetic_select_lock_evaluate_report_and_resume(tmp_path, monkeypatch):
    import medicalprohrust.practical.runner as runner

    data = synthetic_data(tmp_path)
    output = tmp_path / "new_practical"
    monkeypatch.setattr(runner, "OUTPUT", output)
    monkeypatch.setattr(
        runner,
        "write_data_protocol",
        lambda data, path: write_json(
            path / "data_protocol.json", dict(fingerprint=data.fingerprint)
        ),
    )
    monkeypatch.setattr(runner, "verify_review", lambda *args: dict(synthetic_only=True))
    # Guard task-array indexing: source selection is forbidden from touching test labels.
    original_labels = data.labels

    class GuardedLabels(np.ndarray):
        def __new__(cls, values):
            return np.asarray(values).view(cls)

        def __getitem__(self, key):
            if (
                isinstance(key, np.ndarray)
                and key.ndim == 1
                and key.dtype.kind in "iu"
                and (key >= 96).any()
            ):
                raise AssertionError("Selection accessed test diagnosis values")
            return super().__getitem__(key)

    data.labels = {task: GuardedLabels(y) for task, y in data.labels.items()}
    data.fingerprint = _hash(data.identity_payload())
    selected = _select(data, output)
    assert {item["id"] for item in selected["records"]} == expected_record_ids(data)
    digest = sha256(output / "selection.json")
    again = _select(data, output)
    assert again == selected
    assert sha256(output / "selection.json") == digest
    assert not (output / "results/predictions.npz").exists()
    with pytest.raises(FileNotFoundError):
        evaluate(data, output)
    create_lock(data, output)
    data.labels = original_labels
    evaluated = evaluate(data, output)
    assert evaluated["patients"] == 24
    results = report(data, output)
    assert results
    assert (output / "results/summary.csv").is_file()
    validate_lock(data, output)
    # Native FULL/LIFT/RIDGE must point at exactly the same existing source head file.
    records = [
        r
        for r in selected["records"]
        if r["spec"]["kind"] == "adapter"
        and r["spec"]["target"] == 0
        and r["spec"]["method"]
        in {
            "GPA_ADD_FULL",
            "GPA_ADD_LIFT",
            "RIDGE_ADD_FULL",
            "PAIRWISE_ADD_FULL",
            "PAIRWISE_ADD_LIFT",
        }
    ]
    assert len({r["spec"]["base_sha256"] for r in records}) == 1
    first = output / selected["records"][0]["path"]
    with first.open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError, match="artifact changed"):
        validate_lock(data, output)


def test_actual_native384_head_is_unchanged_across_full_lift_ridge_packet_roundtrips():
    rng = np.random.default_rng(20)
    source = rng.normal(size=(40, 1, 384))
    native = FrozenUniverse("GPA_ADD_FULL", dimension=384).fit_base(source)
    z = native.transform_old(source)[:, 0]
    head = fit_binary(z, (source[:, 0, 0] > 0).astype(int), standardize=False)
    base = BaseBundle(native, {"isup_ge2": head}, (0,), {})
    coefficients = head.model.coef_.copy()
    intercept = head.model.intercept_.copy()
    expected = head.predict(z)
    new = rng.normal(size=(10, 384))
    query = rng.normal(size=(5, 384))
    for method, k in [
        ("GPA_ADD_FULL", None),
        ("GPA_ADD_LIFT", 8),
        ("RIDGE_ADD", None),
        ("PAIRWISE_ADD_FULL", None),
        ("PAIRWISE_ADD_LIFT", 8),
    ]:
        universe = new_adapter(base, method, k).fit_new(new, source[:10])
        packet = dict(adapter_method=method, anchor_dimension=k, state=_adapter_state(universe))
        restored = _restore(base, packet)
        assert restored.transform_new(query).shape == (5, 384)
        np.testing.assert_array_equal(restored.transform_new(query), universe.transform_new(query))
        np.testing.assert_array_equal(head.model.coef_, coefficients)
        np.testing.assert_array_equal(head.model.intercept_, intercept)
        np.testing.assert_array_equal(head.predict(native.transform_old(source)[:, 0]), expected)


def test_pairwise_registry_is_complete_only_and_uses_same_native_dimension():
    from medicalprohrust.practical.runner import h12_regimes, pairwise_specs

    for n in (5, 10, 20, 50):
        specs = pairwise_specs(n, 384)
        assert len(specs) == 2
        for label, policy, dimension, k in specs:
            assert label == policy
            assert dimension == 384
            assert h12_regimes(label) == ("complete_two_old",)
            assert k is None if label == "PAIRWISE_ADD_FULL" else k == min(8, n - 1)
