# Current task

Priority: standardize the three-experiment pipeline. No training authorized. The earlier Nov 25 run remains paused.

Micah confirmed seven distinct participants across seven datasets (45 sessions). See study_config.json for IDs and AGENTS.md for the three standard comparisons. Do not infer identities for future datasets.

Next: agree on the independent split unit for E02 and handling of odd counts. Before implementing a runner, settle eligibility, gestures, windowing, fold counts and assignments, the unit and odd-count rule for the half split, validation, neural method, non-neural baseline, accuracy unit, aggregation and output location. Keep numeric settings in study_config.json.

The shared MATLAB alignment tools and GoodChannels label review now live in
the clone. Synthetic alignment, Python input checks and notebook execution
passed; synthetic trial fields matched the historical builder. This does not
validate real recordings. Resolve low Oct 24 detection coverage and missing
aligned inputs before selecting eligible sessions. No exclusions approved.

Shared fold and paired-score checks pass synthetic tests. They do not assign
folds, decide eligibility, or approve model preprocessing. No runner yet.
