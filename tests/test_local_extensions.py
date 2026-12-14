import numpy as np
import torch

from scripts.run_local_extensions import Alignment, supervised


def test_gcpa_patient_split():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(10, 52, 3, 8))
    # With one epoch and no validation-based model choice, changing only
    # a held-out bag cannot alter the fitted network.
    validation = int(torch.randperm(10, generator=torch.Generator().manual_seed(13))[0])

    def correct(data, rows):
        alg = Alignment("GCPA", seed=13, gcpa_epochs=1)
        alg.diagnostics = {}
        alg._fit_corrector(data.reshape(-1, 3, 8), rows_per_patient=rows)
        assert alg.diagnostics["gcpa_validation_patients"] == 1
        return alg.corrector_.state_dict()

    w = correct(x, 52)
    x[validation] *= -1
    v = correct(x, 52)
    for k in w:
        torch.testing.assert_close(w[k], v[k], atol=0, rtol=0)
    correct(x[:, 0], 1)


def test_supervised_rotation():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 52, 3, 5))
    r, loss = supervised(x, np.arange(30) % 2)
    assert loss[1] < loss[0]
    np.testing.assert_array_equal(r[0], np.eye(5))
    aligned = np.einsum("npmd,mdk->npk", x, r) / 3
    np.testing.assert_allclose(aligned, sum(x[:, :, i] @ r[i] for i in range(3)) / 3, atol=1e-10)
    np.testing.assert_allclose(
        aligned.mean(1), x.mean(1).reshape(30, -1) @ r.reshape(15, 5) / 3, atol=1e-10
    )
