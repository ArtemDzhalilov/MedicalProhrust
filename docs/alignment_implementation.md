# Alignment integration mapping and audit

Status: implemented and locally tested; independent integration review remains pending.
No clinical results are claimed here.
Source: [Multi-way Representation Alignment, v2](https://arxiv.org/html/2602.06205v2),
Sections 3.2–3.4 and Appendices D/E. Author repository: [acharaakshit/multiway-alignment](https://github.com/acharaakshit/multiway-alignment),
MIT, pinned revision `e4f854e02fa47314aa63f35f9234be8b08f12e1c`.
Audited source snapshots are retained in ignored `data/model_sources/multiway_alignment/`.
The implementation follows the mathematical description and adapts the reference
corrector architecture; no dependency on the external latentis framework is added.

## Contracts and file placement

`medicalprohrust/experiments/alignment.py` owns train-only standardization, optional
per-space PCA, alignment fitting and held-out transformation. Runners own cohort
selection and labels; `fit` deliberately accepts no diagnoses. The input is finite
`[patients, spaces, dimensions]`, output preserves patient/space order. Feature
extractors and frozen medical encoders remain unchanged.

| Paper concept | Reference location | Local abstraction / action |
|---|---|---|
| Standardize each representation | Section 3 | Standardizer.fit/transform; implement new |
| Orthogonal pairwise maps | Section 3.1 | PW first-space hub / PairwiseMapping; implement new |
| Alternating consensus and Procrustes | Section 3.2 | Alignment GPA; implement new |
| Normalized fixed consensus directions | Appendix D Eq.10 | GCPA targets; implement new |
| Shared near-identity residual MLP | Appendix D Eq.11 | SharedCorrector; implement new |
| Cosine alignment + hinged drift trust | Appendix D Eqs.12–13 | gcpa_loss; implement new |
| Held-out shared correction | Appendix D Eq.14 | Alignment.transform; implement new |
| Thin SVD / block smallest eigenvectors | Appendix E | GCCA feature-side maps; implement new |
| Optional train-fitted rank reduction | Experiment plan | Per-space PCA; explicit project adaptation |
| Ridge / regularized CCA | Project transfer controls | PairwiseMapping; explicit baseline |

All listed mandatory mechanisms are implemented. `tests/test_alignment.py`
validates orthogonality, convergence, identity-direction initialization, trust loss,
frozen training statistics, GCCA held-out agreement, serialization, training
reproducibility and invalid-input rejection. Local validation: **12 tests passed**.
The corrector state dictionary and forward computation were also checked directly
against the pinned author class with nonzero residual weights, tolerance 2e-7 abs.
The parent integration will add independent semantic and project reviews.

## Explicit local choices and source differences

Primary input dimension is 384. Defaults use a small-cohort adaptation selected
before evaluation: 200 maximum patient epochs, batch size 256, 10% internal
**training-patient** holdout, validation once per epoch and patience 20. Every
shuffled training patient is seen once per epoch; each batch includes all their
views. Training remains label-free. Exact validation over all holdout patient/view
combinations replaces the author's stochastic 50 validation batches.

Preserved author settings: LayerNorm–GELU gated residual MLP, hidden multiplier 2,
zero final-layer/gate initialization, AdamW lr=0.002, weight_decay=0.0001, dropout=0,
cosine drift tolerance=0.08, trust weight=0.7 and gradient clipping=1. Targets are
fixed after GPA. The author's configuration instead uses 50 epochs × 200 random
view/minibatch updates, requested batch 4096 clipped to available patients. That
sampling mode is separately selectable with `gcpa_sampling="author"`,
`gcpa_epochs=50`, `gcpa_steps_per_epoch=200`, `gcpa_batch_size=4096`; our cohort
optimizer budget is not claimed to reproduce the original benchmark schedule.

GPA uses deterministic pairwise-to-first-space orthogonal initialization instead
of unprojected random matrices. Its alternating objective is unchanged. Numerical
linear algebra is float64; correction optimization is float32. Optional PCA is
trained before alignment. No held-out patients are used to fit statistics/maps.

**GCCA discrepancy:** Appendix E defines `Q=V Sigma^-1 Phi`, whereas the audited
repository's `gcca.py` uses `Q=V Phi`. Primary `gcca_whiten=True` follows the paper;
`False` exposes the reference-code variant explicitly. Singular values below
relative 1e-6 are removed before inversion. `rank` exceeding a retained view rank
is rejected, not silently filled. A degenerate zero consensus is rejected.

GCPA returns normalized corrected directions by default, unlike GPA's original
norms. A normalized-GPA control or `gcpa_rescale=True` (restore original per-row
norm, supported by author code) should accompany scale-sensitive linear probing.
The corrector is nonlinear; exact orthogonal cycle consistency is not claimed.

## Source hashes

- `gpa.py`: `15a2fcb2e7980f168e0fc7f329880b82ff34451e9120575cc9bc391611072c11`
- `gcca.py`: `b7f24e9ca05886d7af385bde9c51e3f1effb7b5dca976a166bafed4b55daab0e`
- `alignment.yaml`: `fab79c7553854f62ef22794c2e7b3b5b10a23e3b18b1b39d72984eb1a8992118`

## Reference license and attribution

The following license is retained for adapted reference architecture:

```text
MIT License

Copyright (c) 2026 Akshit Achara, Tatiana Gaintseva, Matéo Mahaut, Pritish Chakraborty, Viktor Stenby Johansson, Melih Barsbey, Donato Crisostomi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
