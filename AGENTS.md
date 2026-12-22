# Working agreement

At the start of each task read ACTIVE_TASK.md and study_config.json. Check the current Git branch and status. On each follow-up check whether the scope or protocol changed. If working outside this checkout, open these files from the requested GitHub branch first.

## Scope
- Work only on the requested step. A research goal or proposed experiment is not permission to run it. Keep the smallest useful diff. Do not create parallel notebook versions, scratch experiment folders or unrequested sweeps.
- Use the lab's Meta_Transfer_Learning repository. Commit reviewed changes on the working branch, not main. Never force-push. Record unresolved choices in ACTIVE_TASK.md. At handoff update scope, evidence and blockers; record completed decisions in Git history.
- This repository is public. Keep source data read-only and outside Git. Do not publish personal identifiers, local paths, raw signals, trial-level records, credentials or weights. Review staged files before pushing.

## Before training
- Read settings via src/tools/study.py. No fallback values, copied constants or silent overrides. Notebooks call shared tools; they must not implement separate preprocessing or scoring.
- Get agreement on the hypothesis, one intended change, comparison, split, metric and expected scientific checks before running. Do not infer participant identity from dates or assume gesture correspondence. Check labels, units, channel order and sampling rates.
- Split by the declared independent unit before windowing. Check for overlapping samples and duplicate recordings across splits. Fit transforms on training data only; select settings on validation only. No holdout statistics, calibration or checkpoint selection.
- Compare methods on identical eligible examples, context, labels, exclusions and scoring. Document extra information such as Meta pretraining and engineered features. Do not tune a baseline to a desired score.
- Test shared code on synthetic inputs. Verify counts and split integrity before plotting. Passing software tests does not validate scientific assumptions.

## Reporting
- Record the code commit, config revision, data version, split IDs (de-identified), seed, exclusions, denominators and per-holdout results before averages. Distinguish trial from window accuracy and same-person from unseen-person tests.
- For hardware translation claims report signal fidelity alongside accuracy; keep evaluation features distinct from training targets. Report negative results and deviations in a compact GitHub summary, not copies of intermediate runs.
