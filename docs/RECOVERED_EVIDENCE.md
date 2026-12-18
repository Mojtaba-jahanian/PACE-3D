# Recovered evidence — scope and restrictions

The original D02 research archive was recovered and its original numerical replay scripts were executed on CPU. The recovered evidence predates D08 but supports the unchanged Results. `results/recovered_archive_replay.json` records that local execution. It does not imply the original coordinate replay can be run from this Git payload.

The new `evidence_metrics/` files contain scalar exports with pseudonymous grouping keys and no original object hashes, absolute centers, candidate coordinate arrays, anatomical images or raw DICOM. Pseudonymization is not a guarantee of anonymity; the package creator has confirmed public redistribution rights; the release excludes direct identifiers, coordinates and images. Residual linkage risk remains. The source map records the transformations and hashes of the private originals; the mapping itself is not included.

`archived_modules/` contains selected byte-identical historical algorithm modules, not a complete training pipeline. The inherited baseline architecture is retained as historical code; the package creator has confirmed redistribution rights. Source provenance is recorded in the source map. Do not infer the original training launcher, checkpoints, split manifests or independent patient identity from these modules.

The private coordinate replay archive contains more sensitive material, including medical-image panels and location/geometry exports. Keep it offline or within an approved restricted research environment; do not upload it to GitHub or Zenodo.

All conclusions remain development-only. Failed gates remain failed. No full clinical detection, patient-level independence or generalization was established.
