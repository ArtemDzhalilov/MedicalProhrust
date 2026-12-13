# Repository Guidelines

## Project Purpose

MedicalProhrust investigates alignment of separately specialized, frozen medical
image encoders using [Multi-way Representation Alignment](https://arxiv.org/html/2602.06205v2).
The dataset is **PI-CAI**. Three spaces represent prostate
MRI T2W, high-b-value DWI/HBV, and ADC. ADC is diffusion-derived, not an independent
physical imaging modality. The endpoint is clinically significant prostate cancer
(ISUP >=2), versus benign/indolent findings.

## Dataset Protocol

**PI-CAI is the only dataset in scope.** Use only PI-CAI for all new runs,
training, tuning and evaluation. Do not add, download or run experiments on any
other dataset. Keep reports, scripts and derived artifacts scoped to PI-CAI.

Use the [pinned public release](https://zenodo.org/records/6624726) and pinned
`picai_labels` clinical metadata. The source describes 1,500 studies/1,476 patients.
Choose one earliest dated examination per patient without looking at diagnosis.
Produce five anatomical levels per sequence: **15 retained images per patient**.
The user explicitly permits 3D source inputs processed into compact 2D subsets;
keep final data below 15 GB and remove temporary/unneeded imaging data.

Select levels using image geometry only, never tumor masks or diagnostic labels.
Preserve float32 MRI values in compressed NumPy archives. Spatial resampling using
physical coordinates is not motion or distortion correction. Missing a lesion
in sparse slices is possible: diagnosis labels belong to patient bags, not slices.
Verified output: 1,476 patients, 22,140 slices, approximately 3.25 GB; train/val/test
885/295/296 patients.
Read actual reports before making further verification claims.

## Structure & Commands

- `scripts/`: preparation and verification.
- `tests/`: meaningful selection, geometry, integrity and leakage checks.
- `configs/`: current experiment protocol.
- `docs/`: PI-CAI preparation reports and protocols.
- `data/`, `outputs/`: ignored images, metadata, manifests and QA.

After cloning, follow [the data and artifact setup guide](docs/restore_artifacts.md)
to download the pinned data and weights and rebuild the feature cache.

Use Python 3.12 from the repository root:

```bash
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m scripts.prepare_picai --workers 4
.venv/bin/python -m scripts.verify_picai
.venv/bin/python -m scripts.download_provicnet
.venv/bin/python -m pytest -q
.venv/bin/ruff check scripts tests
.venv/bin/ruff format scripts tests
```

Preparation must resume completed patients, validate downloaded members, and
avoid accumulating full imaging archives. Delete source/legacy images only
within the user's authorized replacement scope; retain small provenance reports.

## Experiment Integrity

Keep patients and detected duplicates within one split. Fit normalization, PCA,
and alignment on training patients only. Target diagnoses are evaluation-only
in zero-target-label transfer. Do not use PSA, PI-RADS, pathology, masks, source
identifiers or filenames as predictive inputs. Encoders may be adapted separately
before freezing; account for that data budget and audit pretraining overlap.

## Style, Tests & Contributions

Use four-space indentation, snake_case, pinned dependencies and Ruff. Name pytest
files `test_*.py`; no coverage threshold is defined. Record seeds, exclusions,
source hashes, geometry and patient-clustered uncertainty. No Git history defines
commit conventions; use focused imperative subjects. PRs should describe the
change, protocol, checks and limitations. Keep credentials and imaging data out
of Git; preserve source attribution and licensing terms.
