# Dataset reselection: three imaging spaces

Audit date: 2026-10-22. Requested direction: at least three modality-specific
encoder spaces, rather than three general encoders of the same US image.
Existing constraints remain >=1,000 patients, <=16 original images per patient,
and <15 GB. No replacement satisfying all constraints has been verified.
The user subsequently accepted PI-CAI with a compact derivative of native 3D scans.
PI-CAI is now prepared and verified (1,476 patients, 15 slices each); superseded
BUS-CoT imaging has been removed after replacement verification.

## US3M: verified file-list candidate, below patient minimum

Primary sources: [authors' repository](https://github.com/TimesXY/TDF_Net),
[authors' Kaggle release](https://www.kaggle.com/datasets/timesxy/multimodal-breast-ultrasound-dataset-us3m).
The authors report 145 benign and 103 malignant cases.

The Kaggle file list was retrieved through all pages, without downloading images:
248 numbered case directories, 1,532 JPGs, 781 BUS / 253 DUS / 498 EUS images.
Every case directory contains all three filename prefixes. Maximum 13 images per
directory. The 1,534 release files sum to 65,956,167 bytes (about 66 MB).
Evidence: `data/candidate_audits/us3m_files.json` and `us3m_audit.json`.
These are filename/directory checks, not verification of diagnosis, unique patient
identity, same-lesion correspondence, or pixel integrity. Image indices across
modalities must not be treated as geometrically matched without inspection.
US3M fits the three-type, image-cap and storage criteria but fails >=1,000 patients.

## PI-CAI: candidate if original 3D restriction is relaxed

Primary sources: [pinned imaging release v2.0](https://zenodo.org/records/6624726),
[official release README](https://zenodo.org/records/6624726/files/README.md?download=1),
[maintained labels](https://github.com/DIAGNijmegen/picai_labels).

1,500 prostate MRI examinations from 1,476 patients. Every examination has axial
T2W, high-b-value DWI/HBV, and ADC; sagittal/coronal T2W are optional. The endpoint
is clinically significant prostate cancer (ISUP >=2): 425 positive and 1,075
benign/indolent examinations. This is not simply any cancer versus healthy tissue.
ADC is derived from diffusion imaging: these are three representation spaces,
not three independent physical imaging modalities.

Pinned imaging archives total approximately 26.9 GB. Native inputs are 3D, so
this candidate does not meet the original image-cap or full-release size rules.
A proposed 2D derivative could retain five anatomical locations for each of three
sequences (15 images per patient), choosing one examination per patient. This
is a proposal, not a prepared or verified cohort. Selection must avoid lesion
masks or target diagnostic labels, preserve patient-disjoint splits, and handle
spatial correspondence explicitly. Work out actual storage, temporary processing
space and minimum patient count before downloading/preparation. Original volumes
cannot be represented as a native <=16-image dataset.

## Other candidates inspected

- [MA-MoE](https://papers.miccai.org/miccai-2026/paper/1806_paper.pdf): reports
  1,216 B-mode/Elastography, 1,199 B-mode/CDFI, and 889 B-mode/CEUS paired cases.
  These are separate pairwise subsets, not evidence of complete triplets in
  >=1,000 shared patients. The paper calls the dataset private; the public
  [code repository](https://github.com/StveHok/MA-MoE) did not provide a verified
  imaging release link. Size and cross-subset patient overlap remain unknown.
- [BraTS 2021](https://www.med.upenn.edu/cbica/brats2021/): multiple MRI contrasts
  for glioma, but native 3D data; segmentation/MGMT tasks are different from the
  current benign/malignant breast-finding endpoint. It is not an exact replacement
  under the original constraints.

## Accepted decision

The user accepted PI-CAI and explicitly authorized preparing 8–16 retained images
per patient from native 3D scans, then deleting unnecessary source/legacy data.
The active protocol uses 15 slices (five each of T2W/HBV/ADC). See
`picai_preparation.md` and the actual preparation/verification reports. The
source-volume image-count restriction is superseded by this explicit instruction.
