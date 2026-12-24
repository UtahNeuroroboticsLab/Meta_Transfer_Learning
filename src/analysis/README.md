# Standard EMG comparisons

This is the shared workflow directory for unseen-participant, half-target and within-person held-session evaluation. See [working rules](../../AGENTS.md#standard-experiments) for split definitions and [study settings](../../study_config.json) for approved parameters.

Use one runner with shared [tools](../tools/), not three copies. For each fold, produce a paired result with the holdout key, scored example count, neural accuracy and non-neural baseline accuracy. Keep generated runs, weights and raw data out of this directory. No runner or training is enabled yet.

## Shared evaluation sequence

1. Read the approved protocol through the study loader. Build one eligibility
   manifest before splitting. Resolve source aliases and duplicates, verify
   participant ownership against the registry, and record exclusions and reasons.
2. Use the predeclared folds, not the train/test fields in older tensors.
   Each [Unit](../tools/evaluation.py) represents one independent pre-window
   unit with a canonical recording key and half-open raw sample interval.
   For session splits supply one unit per session; for trial splits supply
   one per source trial. Do not mix granularities in a fold.
3. Call validate_fold before any windowing. Development means fit plus
   validation. E01 holds out the target completely; E02 divides target units
   between development and test; E03 restricts the pool to the target and
   holds out one entire session. Odd E02 counts require an explicit decision.
4. Fit transforms on fit data only, then apply them separately to each
   partition. Keep windows, filtering context and padding inside the split.
   Apply the same eligible example IDs and labels to both methods.
5. Call paired_accuracy with the independent test manifest's truth mapping
   and two prediction mappings. Check duplicate IDs before building mappings.
   Keep the denominator and both accuracy fractions for every fold. Aggregate
   only according to the approved scoring unit and weighting rule.

These checks validate a supplied fold, not coverage across folds, the validity
of the underlying recordings, or the scientific protocol. No defaults are
selected for training. Run checks with python -m unittest discover -s tests.
