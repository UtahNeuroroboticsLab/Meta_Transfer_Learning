# Meta Transfer Learning

Can a small adapter translate Utah EMG into a signal that preserves EMG properties and lets a frozen Meta decoder generalize to new people?

This branch contains the study protocol and reusable data-preparation tools. No experiments are approved or running here. Earlier implementations remain on main.

- [Study settings](study_config.json) are the only source of method parameters. null means undecided, not a default.
- [Working rules](AGENTS.md) govern changes and verification. [Current task](ACTIVE_TASK.md) records scope and open decisions.
- Run `python src/tools/study.py` from the repo root to list pending decisions. This reads no study data and does not train anything.

Keep shared functions in src/tools and add workflows in src/analysis only when needed. Keep raw data and weights outside Git. Track code, protocols and approved de-identified summaries on GitHub. Use commit history for earlier versions.

## Environment and experiment workflow

From the checkout root, create a separate environment with
`conda env create -f environment.yml`, then `conda activate meta-transfer-learning`.
Use that interpreter for VS Code and its Python notebook kernel. Check dependencies
with `python -m pip check`. The [environment](environment.yml) pins the Python
runtime and direct packages for preparation, synthetic tests and reporting.
It does not install MATLAB, GPU drivers, Meta's reference Python package or checkpoints.

Run `python -m src.analysis.run` to check pending decisions without loading
recordings. See [runner and report usage](src/analysis/README.md#runner-and-reports).
No training command is enabled.

## Prepare and inspect one recording

Use the project environment or the existing neuromotor environment (NumPy, SciPy, h5py, PyTorch, Matplotlib
and Jupyter). Set UTAH_DATA_ROOT outside Git to the directory containing
session_YYYYMMDD_HHMMSS folders. A dataset ID is YYYYMMDD-HHMMSS; a session
ID is the six-digit suffix, not the dataset start time.

1. For raw inputs only, add [the MATLAB tools](src/tools/matlab/) to the MATLAB
   path and call `alignAndExportKDFNS5(sessionDir,kdfFile,ns5File,outDir)`.
   Supply the matching NS2 and synchronization MAT files alongside the
   recording as described in the function. Use the dataset's external
   aligned_h5 directory for outDir. Existing exports are not replaced.
2. For aligned inputs, open [GoodChannels QC](src/analysis/goodchannels_qc.ipynb)
   from this checkout. Enter registered IDs to review one recording. The tool reads
   TrainingData_<dataset>_<session>_kdf.h5 and the matching _ns5_aligned.h5.
   It computes labels in memory, not from saved tensors. Clear notebook outputs
   before committing. Never commit participant files or local paths.
3. The legacy_goodchannels section reproduces historical labeling only.
   The detector uses all channels before retaining the configured subset.
   Whole-record normalization is not approved model preprocessing. No legacy
   train/validation/test assignments are imported.

Run synthetic checks from the repository root:
`python -m unittest discover -s tests` and
`matlab -batch "addpath('tests'); test_alignment"`.
