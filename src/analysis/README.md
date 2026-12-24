# Standard EMG comparisons

This is the shared workflow directory for unseen-participant, half-target and within-person held-session evaluation. See [working rules](../../AGENTS.md#standard-experiments) for split definitions and [study settings](../../study_config.json) for approved parameters.

Use one runner with shared [tools](../tools/), not three copies. For each fold, produce a paired result with the holdout key, scored example count, neural accuracy and non-neural baseline accuracy. Keep generated runs, weights and raw data out of this directory. The shared orchestration API is available; no training backend is enabled.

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

## Development comparison

Use the same seeded selection of distinct eligible targets for all three
designs, one target per fold. These are sampled holdouts, not exhaustive
cross-validation. Freeze assignments before inspecting scores. Report each
method's unweighted mean and sample SD across folds, not a pooled accuracy.

The linear SVM minimizes half the squared weight norm plus C times mean
squared hinge loss per one-vs-rest classifier. Do not regularize the intercept.
The neural method updates only the adapter; Meta stays frozen. Its loss is:

    cross_entropy + weight_per_group * sum_groups(mean_error + sd_error)

Use the feature order and dimensions in the study settings. Standardize
adapted and reference features with pooled Meta statistics. Within each
gesture, flatten examples and channel-windows, then compare the adapted
batch to that gesture's Meta reference. Each error is the mean squared
difference across the group's coordinates. Compute SD as the square root
of sample variance plus epsilon. Average errors equally across gestures
with enough observations; without any, use cross-entropy alone. No
off-diagonal covariance penalty or test-participant calibration.

## Matched inputs

After splitting, provide each trial as samples by channels, its start on the
resampled recording clock, and a boolean mask for the selected gesture.
Use [labeled_windows](../tools/windows.py) once for both models. It yields
(endpoint, EMG context, KDF gesture class). Only the context is model input.
GoodChannels timing selects offline examples, not an online trigger. Key each
example by recording, source trial and exclusive endpoint. The entire
trailing label interval must be active. Short history is left-padded, never
borrowed from another trial. This experimental branch selects the GoodChannels trainKin mask.
The gesture class still comes from the prompt. Project native labels to
complete recording-aligned bins, requiring every native sample to be active.
Pass the actual label clock and the corresponding preprocessed trial samples.
Never fall back to trainKin_original on missing or short bursts.

For coverage QC, compare trainKin_original and trainKin on the same registered
GoodChannels all_trials records, counting trials with at least one eligible
endpoint and the intersection of endpoint IDs. Report missing inputs separately.
A change in accuracy on different eligible sets is not a paired improvement.
The offline detector uses whole-record statistics; do not reuse its normalized
waveform as model input or claim online performance.

The adapter receives the shared context. The SVM takes nonoverlapping
chunks in chronological order, then configured feature order, then channel.
Crossings require strictly opposite signs; zeros do not count. Fit the
feature scaler only on the fit rows and reuse it for validation and test.
The SVM features are distinct from the neural alignment loss features.

## Runner and reports

- From the checkout root, `python -m src.analysis.run` checks protocol completeness.
  Pending choices return a nonzero exit status. This command never trains.
- The [runner](run.py) accepts an independently verified mapping of opaque
  split IDs to Unit objects and three callbacks. Supply the complete eligible
  pool; IDs must not encode raw trial records. The protocol's splits.assignments
  maps each design to an ordered list of objects with target (participant ID)
  and train, validation, test (lists of IDs). List position defines fold number.
  Use the same granularity throughout. The runner checks every fold before
  calling any model. It does not choose targets, invent splits or generate data.
- prepare(parts, protocol) returns fit data, validation data, test inputs and
  separate truth. Test inputs and truth are mappings keyed by the same unique
  score IDs. Each model callback (fit, validation, protocol) returns a predictor
  taking test inputs and returning a prediction mapping. Supply fresh models
  each fold. No checkpoint or training implementation is selected here.
- Set UTAH_RESULTS_ROOT locally to one existing absolute directory outside
  the checkout once approved. run(name, units, prepare, neural, baseline)
  requires a clean Git revision and writes one exclusive-create JSON report
  per run ID, never a new experiment directory. Do not commit local reports.
  The report includes code/config provenance, data version, seed, exclusions,
  split IDs, denominators, paired fractions and experiment means/sample SDs.
  It does not store individual predictions or signals.
- `python -m src.analysis.run --plot RUN_ID` reads that report, checks the
  summary and displays three paired fold plots without re-running models or
  exporting images. Use the ID without the .json suffix.
