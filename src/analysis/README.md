# Standard EMG comparisons

This is the shared workflow directory for unseen-participant, half-target and within-person held-session evaluation. See [working rules](../../AGENTS.md#standard-experiments) for split definitions and [study settings](../../study_config.json) for approved parameters.

Use one runner with shared [tools](../tools/), not three copies. For each fold, produce a paired result with the holdout key, scored example count, neural accuracy and non-neural baseline accuracy. Keep generated runs, weights and raw data out of this directory. No runner or training is enabled yet.
