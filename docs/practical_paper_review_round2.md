# Practical experiments: independent paper-content review, round 2

**PASS. Maximum unresolved finding score: 0/10; required maximum: 3/10.**

Reviewed the current implementation and protocol afresh against [Multi-way Representation Alignment v2, Appendix A.2](https://arxiv.org/html/2602.06205v2#A2), the pinned author GPA code, and native alignment/classifier/metrics conventions. The previous failed review was inspected only after examining the current packet. No implementation files were edited. Project-structure approval remains a separate gate.

## Findings

No unresolved paper-content findings. The previously missing promised pairwise comparison is now implemented and connected to selection, locking, evaluation, paired effects and human reporting.

## Verified contracts

### Direct pairwise math

old0 is selected before finite-feature checks. FULL solves min_Q ||Znew Q-Zold0||F with Q orthogonal, then stores Q Rold0; target standardization is anchor-only, old0 standardization is frozen source-only.

Evidence: `medicalprohrust/practical/onboarding.py:326-386`.

### Matched pairwise LIFT

Source-common PCA mean/components and rank are shared with consensus LIFT. Only old0 is used for pairwise anchor reference. Anchor-only new PCA and orthogonal map reconstruct into the original full-D head coordinates.

Evidence: `medicalprohrust/practical/onboarding.py:183-196`, `medicalprohrust/practical/onboarding.py:244-293`, `medicalprohrust/practical/onboarding.py:351-398`, `medicalprohrust/practical/onboarding.py:453-465`.

### Frozen base and heads

Native FULL/LIFT/RIDGE/pairwise conditions share one source-only base/head checkpoint. Adapter packet restoration clones that base; H2 loops over three existing heads after one adapter fit. No pairwise-head refit or target diagnoses enter maps.

Evidence: `medicalprohrust/practical/runner.py:228-264`, `medicalprohrust/practical/runner.py:405-450`, `medicalprohrust/practical/runner.py:842-874`.

### Complete-only registry and budget

Exactly240 added pairwise records:3targets x4budgets x10repeats x2methods, complete only. Full expected selection matrix1984. Used anchor inputs2n, available complete inputs3n. H1/H2 share each fitted adapter.

Evidence: `medicalprohrust/practical/runner.py:286-298`, `medicalprohrust/practical/runner.py:734-754`, `medicalprohrust/practical/runner.py:853-860`, `configs/practical_experiments.json:231-250`.

### Previous semantic contracts

Diagnosis-independent source/anchor split and nested draws; anchor-only direct CV with explicit single-class fallback; source-validation H3 roles; native384 fixed-head primary comparisons; paired patient/repeat uncertainty and patient-block swaps; primary Holm families6/6/2 retained.

Evidence: `medicalprohrust/practical/data.py:57-126`, `medicalprohrust/practical/runner.py:180-212`, `medicalprohrust/practical/runner.py:515-665`, `medicalprohrust/practical/runner.py:1194-1451`.

### Paper and interpretation scope

Paper AppendixA.2 frozen-old-map incremental addition is mapped correctly. LIFT/few-shot/mixed/classification are declared adaptations. New report includes primary AUPRC,18 H2 per-head reference/delta/retention rows, separate control contrasts, ADC-derived input-budget caveat, prior-test exploratory scope and source600 versus old885 distinction.

Evidence: `docs/onboarding_mapping.md:5-33`, `docs/practical_experiments_protocol.md:128-157`, `medicalprohrust/practical/summary.py:390-565`, `medicalprohrust/practical/summary.py:589-598`.

## Independent validation

The targeted synthetic-only suite passed **46 tests in 7.59 s**:

```text
.venv/bin/python -m pytest -q tests/test_onboarding.py tests/test_practical_runner.py tests/test_practical_data.py tests/test_practical_statistics.py
```

These tests supplement direct mathematical and call-path inspection; they are not the reason alone for passing the method. An additional independently constructed n=5,D=32 problem checked the Procrustes optimum using the nuclear-norm identity `min ||AQ-B||² = ||A||²+||B||²−2||AᵀB||*`, rather than comparing two copies of the implementation. FULL residual62.238252043302566 matched the closed-form62.23825204330245; LIFT residual101.76694682204288 matched101.7669468220429. Both maps were orthogonal to1e-12, preserved native old coordinates exactly, and counted10 used anchor inputs.

A registry-only calculation on the production config found **1984 expected records**, including **240 pairwise records**, all complete-only. The selection/lock exact-ID matrix check covers these records. The17 original package source hashes all match the old pretest lock. This is a source-code immutability check, not a new audit of all472 historical fitted artifacts.

Only synthetic fits/evaluation were executed. At inspection the practical output directory contained preparation artifacts; no clinical selection, fitted models, practical lock or new clinical predictions were present.

## Interpretation limits

- Passing review establishes implementation/protocol consistency, not clinical benefit.
- FULL384 is underidentified with5/10/20/50anchors; arbitrary null-space completion is a reference, not uniquely recovered anatomy.
- LIFT preserves native384 head compatibility while discarding source-private directions; performance remains to be measured.
- Pairwise controls are frozen-native-head old0 controls, not reproduction of all directed paper PW evaluations.
- HBV and ADC are separate input bags but not independent physical acquisitions.
- Old test was previously inspected; new inference is exploratory. H3 role selection uses all3 source/validation sequences.

H1 primary: native384 LIFT n20 versus direct LR/kNN across three heldout sequences, Holm6. H2 primary: macro three-head LIFT versus direct LR at n5complete15 inputs and n10mixed20 inputs, Holm6; per-head preservation intervals remain descriptive and uncorrected. H3 primary: native384 fixed-head replacement/addition versus the identical WEAK_NATIVE384 head at n20, Holm2. A successful result supports these registered comparisons; it does not isolate a universal advantage of all Procrustes mappings.

## Remaining gate

The independent project-structure review may now begin. Clinical selection, locking and evaluation require both gates to pass, followed by an actual results/provenance audit.

## Exact packet hashes

The accompanying JSON is the machine-readable gate record. Hashes include all practical runtime modules, CLI, config, new tests, protocol/mapping and inspected native/reference dependencies.

- `AGENTS.md`: `8e66b03a720f48650ae3f8dd2e39cb106cf511d58f5be8c40954d73beadbab15`
- `configs/practical_experiments.json`: `15078e128bb2c85089b25a818f9df12dfa552211a15b1d222a64a7fa66cbed48`
- `docs/practical_experiments_protocol.md`: `9af86bb90024170dbd63ed388b84287e251702fbe7aa4172748d513092f38ef9`
- `docs/onboarding_mapping.md`: `67b53cdcdd337a42d041366a05e050c5552a2df534c82044974248401b15701d`
- `scripts/run_practical_experiments.py`: `8447e3f6f0790aa7d7962168db3883d1efc3c22e9bd631befccc42d87b38b490`
- `medicalprohrust/practical/__init__.py`: `17853cb19042967ed474fce4b50ce6cfbe46e9f35bc2003e4f8812559c8a2481`
- `medicalprohrust/practical/data.py`: `603ccc2d86dc6e862217f39c347aaf8f161947296f82ea923e18b66c6394ad4c`
- `medicalprohrust/practical/onboarding.py`: `05fc86b4ba8786a61cdb8424a46ef40532c13281b331386f4979a83762645a69`
- `medicalprohrust/practical/runner.py`: `46559403b0c5f66216cf08f5c4f02268fadd3c193249d46b858d53a591267ce5`
- `medicalprohrust/practical/statistics.py`: `3e51b999497fba48016cb59aa9043dbba9aa9b231d4470e0381103fd16ec1e1f`
- `medicalprohrust/practical/summary.py`: `8bfdaea9318f15f31b0ccea844f0fd33144865b468b9dfd50a98fcf42cacc474`
- `tests/test_onboarding.py`: `a2d2fb403a8d74c5923ff28df7798217ac0cb5876cd4c01f79cbab1943df9d77`
- `tests/test_practical_data.py`: `978525fe861929c1031a51559f0fece417d0a43e98333d69fd99e9d9e5664807`
- `tests/test_practical_runner.py`: `ba4397b86829f6a735b39a3b0edaba35906f1a799be4f3e437a745a9c4fd0688`
- `tests/test_practical_statistics.py`: `4e18dcac5f2e68639959173cda0b1b5494eb6758959c03368254b03059782099`
- `medicalprohrust/experiments/alignment.py`: `91a40c38b7718f60574eff8ba312457ef07e90c2c94f7eb1efe3c7dcfc30067b`
- `medicalprohrust/experiments/classical.py`: `344e637c9d61a5bcf0049bb304bb453567e6b25f442cd60e511dda086e0672d0`
- `medicalprohrust/experiments/metrics.py`: `555f2da55e97d928faf13a2e3f098b9e4d32ec79be3315b452d1243ea7b7fcc9`
- `medicalprohrust/experiments/data.py`: `72e93ff9e9182b66e81823b109d1791c9b330039a2b9c9071f6b1b7471499588`
- `medicalprohrust/experiments/runner.py`: `21cd42478bdb372118a2972b1ced7f61a22bde5a6cd5b6c8382f49d1b75bfc46`
- `data/model_sources/multiway_alignment/gpa.py`: `15a2fcb2e7980f168e0fc7f329880b82ff34451e9120575cc9bc391611072c11`
- `data/model_sources/multiway_alignment/alignment.yaml`: `fab79c7553854f62ef22794c2e7b3b5b10a23e3b18b1b39d72984eb1a8992118`
- `data/model_sources/multiway_alignment/LICENSE`: `c2dbe82150382ff041a9859f889808963e7606ebadbacf269d025abb381da624`
