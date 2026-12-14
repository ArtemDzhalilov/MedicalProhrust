import numpy as np
import pytest

from scripts.picai_second_evaluate import queue_summary
from scripts.picai_second_features import MM
from scripts.picai_second_infer import review
from scripts.picai_second_train import peaks


def test_peak_separation():
    values = np.zeros(len(MM))
    values[len(MM) // 2] = 1
    idx, summary = peaks(values)
    assert np.array_equal(MM[idx[0]], [0, 0, 0])
    assert len(summary) == 7
    assert min(np.linalg.norm(MM[a] - MM[b]) for a in idx for b in idx if a != b) >= 10


def test_gate_and_invalid_input():
    assert not review({"gate": 0.3}, 0.3, 0.3, None, None, None)["eligible"]
    with pytest.raises(ValueError):
        review({"gate": 0.3}, np.nan, 0, None, None, None)


def test_only_negative_decisions_can_enter_queue():
    x = np.arange(12)
    result = queue_summary(
        {"score": x, "global": -x},
        x < 10,
        {"case": x == 9, "hit": x == 9},
        np.ones((1, len(x))),
        False,
    )
    assert result["queues"][10]["methods"]["score"]["hit"] == 1
    assert result["queues"][10]["methods"]["global"]["hit"] == 0
