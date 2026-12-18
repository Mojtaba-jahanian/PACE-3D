# PACE-3D — Numerical evidence and reproducibility resources

Version **1.0.0** accompanies the manuscript *Reference information and search constraints shape measured performance in localizing missing tooth sites on cone-beam computed tomography scans*. This is not a clinically validated detector or a full reproduction of the historical training/inference pipeline.

**Archived software release:** [v1.0.0](https://github.com/Mojtaba-jahanian/PACE-3D/releases/tag/v1.0.0), [version-specific DOI](https://doi.org/10.5281/zenodo.25373083). The archive retains the documentation as deposited on 18 December 2026; the main branch documentation has been synchronized with the current manuscript title and registered DOI. Code and numerical evidence are unchanged.

## Contents and provenance

- `data/`, `src/audit.py`, `tests/`: retained v0.1.0 manuscript-summary numerical checks.
- `evidence_metrics/`: recovered full-precision scalar exports for Stage 50/52/54, LOCAL-05, STEP 08 and case-level failure analyses. Grouping keys are pseudonymized; spatial coordinates and medical images are not distributed.
- `archived_modules/`: selected original code modules, retained byte-for-byte; see licensing scope below.
- `src/verify_recovered.py`: new independent scalar-export audit, distinct from archived training/inference code.
- `results/recovered_archive_replay.json`: actual execution results from the recovered **private** coordinate-level archive.
- [Recovered evidence scope](docs/RECOVERED_EVIDENCE.md) and [source map](docs/RECOVERED_SOURCE_MAP.json).

## CPU verification

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/audit.py --check
.\.venv\Scripts\python.exe src/verify_recovered.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The first audit reconstructs manuscript-summary statistics; the second verifies full-precision scalar aggregates. The original coordinate-level audit was separately executed on the private archive. This Git payload cannot rerun original raw-image inference, full-coordinate replay or training.

Public source dataset: https://doi.org/10.1038/s41597-026-07156-9 and https://doi.org/10.57760/sciencedb.26465. No raw dataset is included.

## Citation and release

Creator of this software and numerical evidence package: Mojtaba Jahanian. Code and its associated documentation are distributed under the MIT License. Numerical evidence is separately attributed and governed by the terms in [DATA_LICENSE.md](DATA_LICENSE.md). The source dataset remains under its original license. Cite the archived v1.0.0 release using the version-specific Zenodo DOI: https://doi.org/10.5281/zenodo.25373083. The concept DOI for all versions is https://doi.org/10.5281/zenodo.25373082. The software citation is Jahanian, M. (2026). *PACE-3D: Numerical Evidence and Reproducibility Resources for 3D Dental CBCT Localization* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25373083. The private coordinate-level archive is not part of this release. The 4 mm radius is an engineering threshold. Partial annotation, overlapping development cohorts, unverified patient independence and a single training initialization limit inference.
