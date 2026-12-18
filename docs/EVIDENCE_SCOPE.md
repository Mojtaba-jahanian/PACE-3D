# Evidence coverage and limitations

Version 1.0.0 includes manuscript-summary numerical checks, recovered scalar exports from Stage 50/52/54, LOCAL-05, STEP 08 and case-level failure analyses, selected historical modules, executable CPU audits and tests. The original private coordinate archive was recovered and replayed separately; its recorded execution summary is included. See `RECOVERED_EVIDENCE.md` for the distinction between the public scalar audit and the private coordinate-level replay.

Not included: raw DICOM or medical images, original spatial annotation and candidate coordinate arrays, full split manifests, private notebooks containing sensitive material, full historical training/inference pipeline and original model checkpoints. The package does not verify patient independence or enable independent end-to-end retraining/inference. The private manuscript review and administrative artifacts are not included.
