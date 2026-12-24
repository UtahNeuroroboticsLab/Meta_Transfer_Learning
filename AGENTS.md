# Working agreement

At the start of each task read ACTIVE_TASK.md and study_config.json. Check the current Git branch and status. On each follow-up check whether the scope or protocol changed. If working outside this checkout, open these files from the requested GitHub branch first.

## Scope
- The lab clone is the single home for project code (including parsing and labeling), notebooks, configuration, documentation and approved summaries. Other folders visible in VS Code are data or reference locations, not parallel development roots. Keep large data and generated artifacts outside the clone; reference them through local settings. The public-repository safeguards below apply regardless of file size.
- Work only on the requested step. A research goal or proposed experiment is not permission to run it. Keep the smallest useful diff. Do not create parallel notebook versions, scratch experiment folders or unrequested sweeps.
- Use the lab's Meta_Transfer_Learning repository. After each completed, validated change, review the diff, commit the task's changes and automatically push the current working branch to GitHub. Never push to main or force-push. Verify that local HEAD matches the remote branch before reporting completion. If synchronization fails, preserve the local commits and report the blocker.
- Record unresolved choices in ACTIVE_TASK.md. At handoff update scope, evidence and blockers; record completed decisions in Git history.
- This repository is public. Keep source data read-only and outside Git. Do not publish personal identifiers, local paths, raw signals, trial-level records, credentials or weights. Review staged files before pushing.

## Standard experiments
Only these three designs are in scope unless Micah explicitly approves a change. This list does not authorize training. Do not add exploratory runs, ablations, sweeps or alternate pipelines by default.

1. Unseen participant: train on all eligible data from every other participant. Test on all eligible data from the held-out participant. No target data in development.
2. Partially seen participant: train on all other participants plus half of the target participant's eligible data. Test only on the remaining half. The training half is not a holdout; keep the test half untouched. Do not describe this as unseen-person performance.
3. Within participant: use one person only. Train on all their other eligible sessions and test on one held-out session. Never pool other people into training.

Use several predeclared folds for each design. Rotate held-out people in 1, target people or complementary halves in 2, and held-out sessions within a person in 3. Keep validation inside the training portion. Do not randomly partition overlapping windows. Read fold assignments, the half-split unit and odd-count rule from study_config.json once agreed; never guess them.

For every fold, evaluate one neural approach and one non-neural baseline on exactly the same split and scored examples. Report two accuracies side by side per fold and two corresponding summaries per experiment, using the same agreed scoring unit and aggregation. Do not select the best fold.

Use src/analysis/ as the single home for all three workflows and src/tools/ for shared logic. Work from the lab checkout, not dated Codex chat folders. Reuse one runner and one approved output root outside Git for generated artifacts. Do not create per-chat copies, new run directories or extra exports unless requested. Preserve prior work; do not silently overwrite results.

## Before training
- Read settings via src/tools/study.py. No fallback values, copied constants or silent overrides. Notebooks call shared tools; they must not implement separate preprocessing or scoring.
- Get agreement on the hypothesis, one intended change, comparison, split, metric and expected scientific checks before running. Do not infer participant identity from dates or assume gesture correspondence. Check labels, units, channel order and sampling rates.
- Split by the declared independent unit before windowing. Check for overlapping samples and duplicate recordings across splits. Fit transforms on training data only; select settings on validation only. No holdout statistics, calibration or checkpoint selection.
- Compare methods on identical eligible examples, context, labels, exclusions and scoring. Document extra information such as Meta pretraining and engineered features. Do not tune a baseline to a desired score.
- Test shared code on synthetic inputs. Verify counts and split integrity before plotting. Passing software tests does not validate scientific assumptions.

## Reporting
- Record the code commit, config revision, data version, split IDs (de-identified), seed, exclusions, denominators and per-holdout results before averages. Distinguish trial from window accuracy and same-person from unseen-person tests.
- For hardware translation claims report signal fidelity alongside accuracy; keep evaluation features distinct from training targets. Report negative results and deviations in a compact GitHub summary, not copies of intermediate runs.
