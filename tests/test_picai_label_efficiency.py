import json

import numpy as np
import torch

from scripts.run_picai_label_efficiency import CONFIG, predict_fold, splits


def test_nested_indices_and_seeds():
    cfg = json.loads(CONFIG.read_text())
    y = np.arange(885) % 4 == 0
    seen = []
    seeds = set()
    for f, tr, te, draws in splits(y, cfg, 20):
        assert len(tr) == 708 and not np.intersect1d(tr, te).size
        seen.extend(te)
        for b, r, s, i in draws:
            assert len(np.unique(tr[i])) == len(i) == b
            assert not np.intersect1d(tr[i], te).size
            assert abs(y[tr[i]].sum() - b * y[tr].mean()) <= 1
            seeds.add(s)
    assert sorted(seen) == list(range(885)) and len(seeds) == 500


def test_test_rows_and_hidden_labels_do_not_affect_other_predictions():
    cfg = json.loads(CONFIG.read_text())
    cfg.update(pca_dim=4, alignment=dict(max_iter=8, gcpa_epochs=2, gcpa_check_every=1))
    rng = np.random.default_rng(42)
    x = rng.normal(size=(70, 3, 8))
    y = np.arange(60) % 2

    def run():
        return next(predict_fold(x[:60], y, x[60:], [(30, 0, 9, np.arange(30))], cfg, 12))[4]

    with torch.random.fork_rng(devices=[]):
        a = run()
        x[-1] *= 1000
        y[30:] = 1 - y[30:]
        np.testing.assert_allclose(a[:, :-1], run()[:, :-1], atol=1e-7)
        x[30:60] *= 100
        np.testing.assert_allclose(a[3, :-1], run()[3, :-1], atol=1e-7)


def test_metrics_ties_and_missing_definition():
    from sklearn.metrics import average_precision_score

    from medicalprohrust.experiments.metrics import mean_missing_auc
    from scripts.report_picai_label_efficiency import estimates

    y = np.arange(20) % 2
    p = np.random.default_rng(7).random((20, 7)).round(1)
    result = estimates(y, p)
    for i in [0, 5]:
        keep = np.arange(len(y)) != i - 1
        np.testing.assert_allclose(result[0, i, 0], mean_missing_auc(y[keep], p[keep]))
        np.testing.assert_allclose(
            result[1, i, 0], np.mean([average_precision_score(y[keep], s) for s in p[keep, :6].T])
        )
