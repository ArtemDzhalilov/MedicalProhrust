import json

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from medicalprohrust.experiments.gcpa_fusion import MASK, Fusion, predict, score, train
from medicalprohrust.experiments.metrics import mean_missing_auc
from scripts.report_gcpa_fusion import holm, metrics
from scripts.run_gcpa_fusion import CONFIG, VARIANTS, partitions, validate

CFG = json.loads(CONFIG.read_text())


@pytest.mark.parametrize("name", VARIANTS)
def test_missing_invariance(name):
    model = Fusion(name, CFG).eval()
    x = torch.randn(7, 3, 384)
    u = torch.randn(7, 3, 128)
    p = model(x, u, MASK)[0]
    q = model(
        x.masked_fill(~MASK[:, :, None], float("nan")),
        u.masked_fill(~MASK[:, :, None], float("nan")),
        MASK,
    )[0]
    torch.testing.assert_close(p, q)
    with pytest.raises(ValueError):
        model(x, u, MASK & False)


def test_gradients_and_replay():
    x = torch.randn(16, 3, 384)
    u = torch.randn(16, 3, 128)
    y = torch.arange(16).float() % 2
    model = Fusion("E2", CFG)
    loss, _ = model.objective(x, u, y)
    loss.backward()
    assert model.correct.fc2.weight.grad.norm() > 0
    assert all(m[1].weight.grad.norm() > 0 for m in model.project)
    args = ("E2", dict(CFG, epochs=2), 11, (x[:12], u[:12], y[:12]), (x[12:], u[12:], y[12:]))
    a, b = [train(*args)[0] for _ in range(2)]
    np.testing.assert_array_equal(predict(a, x, u), predict(b, x, u))


def test_patient_splits():
    ids = np.arange(885)
    y = ids % 2
    c = (ids % 3).astype(str)
    seen = []
    for a, b, t in partitions(y, c, CFG):
        assert not (set(a) & set(b) or set(a) & set(t) or set(b) & set(t))
        seen.extend(t)
        for i in [a, b, t]:
            assert len(set(zip(c[i], y[i]))) == 6
    assert sorted(seen) == ids.tolist()
    x = np.random.default_rng(1).normal(size=(3, 3, 384))
    with pytest.raises(ValueError):
        validate(x, [1, 1, 2])
    x[1, 2] = x[0, 2]
    with pytest.raises(ValueError):
        validate(x, [1, 2, 3])


def test_bootstrap_ties():
    y = np.array([0, 1, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.3, 0.2, 0.1])
    w = np.array([[1, 1, 1, 1, 1], [0, 2, 0, 2, 1]])
    for (auc, ap), weights in zip(metrics(y, p, w), w):
        a, b = np.repeat(y, weights), np.repeat(p, weights)
        np.testing.assert_allclose([auc, ap], [roc_auc_score(a, b), average_precision_score(a, b)])
    prob = np.tile(p[:, None], (1, 7))
    prob[:, -1] = y
    assert score(torch.Tensor(y), prob) == pytest.approx(mean_missing_auc(y, prob))
    np.testing.assert_allclose(holm([0.03, 0.01, 0.9]), [0.06, 0.03, 0.9])


def test_outer_rows_do_not_change_fits(tmp_path):
    from scripts.run_gcpa_fusion import classical, neural

    # Controlled numeric fixtures, never used in research results.
    cfg = dict(CFG, seeds=[11], epochs=1, gcpa_epochs=1, gpa_iterations=1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(170, 3, 384)).astype("float32")
    y = np.arange(len(x)) % 2
    split = (np.arange(130), np.arange(130, 150), np.arange(150, 170))

    def fit(folder):
        folder.mkdir()
        return {**neural(x, y, split, cfg, folder, ["E4"]), **classical(x, y, split, cfg, folder)}

    before = fit(tmp_path / "before")
    x[151:] *= 100
    y[150:] = 1 - y[150:]
    after = fit(tmp_path / "after")
    for key in before:
        np.testing.assert_allclose(before[key][0], after[key][0], atol=1e-6)
