# Standard EMG comparisons

This is the shared workflow directory for unseen-participant, half-target and within-person held-session evaluation. See [working rules](../../AGENTS.md#standard-experiments) for split definitions and [study settings](../../study_config.json) for approved parameters.

Use one runner with shared [tools](../tools/), not three copies. For each fold, produce a paired result with the holdout key, scored example count, neural accuracy and non-neural baseline accuracy. Keep generated runs, weights and raw data out of this directory. Paired backends are available behind the protocol gate; no study run is authorized.

## Shared evaluation sequence

1. Read the approved protocol through the study loader. Build one eligibility
   manifest before splitting. Resolve source aliases and duplicates, verify
   participant ownership against the registry, and record exclusions and reasons.
2. Use the predeclared folds, not the train/test fields in older tensors.
   Each [Unit](../tools/evaluation.py) represents one independent pre-window
   unit with a canonical recording key and half-open raw sample interval.
   Supply one unit per session. [Fold generation](../tools/folds.py) assigns
   P/S codes by sorted participant and recording keys in the full registry,
   before removing unavailable sessions. The runner checks the saved plan
   against the seed and inventory; it never redraws assignments for a run.
3. Call validate_fold before any windowing. Development means fit plus
   validation. E01 holds out the target completely; E02 divides target units
   between development and test; E03 restricts the pool to the target and
   holds out one entire session. Odd E02 counts favor development.
   Validation uses one whole non-target participant in E01 and one target
   development session in E02/E03. Never transfer validation choices across
   folds or designs where these data may be test data.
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

The sole baseline is scikit-learn LinearSVC (LIBLINEAR, primal, one-vs-rest,
L2 penalty, squared hinge). Pass C directly to LinearSVC: it weights the
sum of losses, not the previous mean. The synthetic intercept feature has
scale 1 and its coefficient is regularized. Nonconvergence stops the run.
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

## Neural components

[Adapter](../tools/neural.py) maps retained Utah channels to a learned Meta
representation, not reconstructed electrode measurements. The historical
weight-normalized temporal stack uses two depthwise/pointwise layers per
residual block, GroupNorm and SiLU. Symmetric kernels and normalization
span samples within a context. Do not reuse earlier outputs as causal scores.

Supply the raw discrete-gesture network to FrozenMetaWithAdapter. It stays
in evaluation mode with gradients flowing through it to the adapter. Returns
mapped logits (batch, Utah class, decoder time) and adapted EMG. Select the
agreed endpoint before cross-entropy; use sigmoid only for prediction.
AlignmentLoss expects differentiable adapted features and fixed native Meta
reference features in the configured group order, with Utah-order class IDs.
[Alignment features](../tools/alignment.py) use channel-major nonoverlapping
windows with MAV, log10 difference norm, ridge AR4 and a soft histogram.
Only native Meta rows set the histogram scale. Keep reference selection
independent of Utah evaluation. Do not interpret training features as
independent evidence of translation fidelity.

[Checkpoint loading](../tools/checkpoint.py) requires the external Meta
reference package on PYTHONPATH and a local discrete-gesture checkpoint
matching the configured SHA-256. No downloads. Load in an isolated training
process before concurrent work (Torch 2.4 uses process-global safe globals).
The adapter sees the full context. Trim the leading stride remainder from
its output before decoding so the final convolution ends on the last input
sample. This shifts the recurrent sequence, not the labels or the SVM.
Use only the final mapped logits per context.

## Separate signal paths

- **Timing only:** GoodChannels retains its original filtering, whole-record
  normalization and detection. Its saved ns5_vector is for QC, not training.
- **Shared model signal:** after splitting, call
  [model_partition](../tools/preprocessing.py) on the aligned NS5 export
  with one contiguous native [start, stop) range. Apply the verified notch
  at the native rate, anti-alias and resample, then high-pass once.
  The returned samples and partition_start feed both window functions.
  Convert filtered counts once to microvolts using the symmetric NS5
  header ranges in study_config.json. Check calibration before adding new
  recordings. No waveform z-score or external Reinhard compression:
  the frozen decoder compresses internally. SVM feature standardization
  remains fit-only. Both models use the same 14 retained channels in acquisition order.
  Hardware channels 11 and 13 (zero-based indices 10 and 12) are nonfunctional
  in the first 16. Do not insert zeros or apply the selection twice.
  Zero-phase filtering uses future samples within the partition, so this
  is offline preprocessing, not a causal streaming implementation.

## Matched inputs

After splitting, pass independently preprocessed EMG (complete recording-aligned
bins in a single contiguous recording partition), its absolute resampled
start index (partition_start), the trial and native label rate to
[labeled_windows](../tools/windows.py) once for both models. It yields
(exclusive recording endpoint, past-only context, KDF gesture class).
Only the context is model input. Use recorded history across trial starts.
Zero-pad only where history runs out at a recording, gap or split boundary.
Never concatenate separate intervals. Split before filtering and windowing;
overlapping contexts must stay in the same partition.

Use the first active trainKin sample in the prompted column plus the saved
pre-padding to estimate onset. Skip missed bursts and starts at sample zero
where padding may be clipped. For training positives keep only recording-grid endpoints in
[80, 120) ms after onset; do not snap to a nearby endpoint or use cue fallback.
A complete pulse contains eight endpoints on the 5 ms grid. These are
correlated windows, not independent gestures. This adapts Meta's prompt-relative pulse
to offline GoodChannels timing; it does not require sustained activation.
For validation and testing use scoring_windows once for both models.
Like Meta validation, anchor at the difference index (one grid step before
the first positive) and score [-50, 150) ms, clipped to the trial. This is
offline classification, not continuous event detection. A full interval
has 40 endpoints; each trial contributes exactly one vote per model.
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
  trial IDs (recording plus source trial). Each input maps endpoint to context.
  Each model callback (fit, validation, protocol) returns a predictor mapping
  the same trial and endpoint keys to class vectors in mapped gesture order
  (zero-based targets). Use sigmoid outputs for the NN and one-vs-rest
  decision scores for the SVM. Maximize separately across time and classes;
  ties favor earliest time then lowest class index. Supply fresh models
  each fold. For the built-in pair use run_paired(name, units, prepare,
  checkpoint=..., reference=..., device=...). Fit is (contexts, class_ids);
  reference is (native Meta contexts, mapped int64 class_ids). Both use
  batch x channels x samples. The caller supplies split-safe preparation.
  AdamW uses fixed epochs and the SVM fixed C. Neither tunes on validation;
  keep validation separate. No study loader or CLI fitting command is enabled.
- Use the user-level UTAH_RESULTS_ROOT pointing to one existing absolute
  directory outside the checkout. run(name, units, prepare, neural, baseline)
  requires a clean Git revision and writes one exclusive-create JSON report
  per run ID, never a new experiment directory. Do not commit local reports.
  The report includes code/config provenance, data version, seed, exclusions,
  split IDs, denominators, paired fractions and experiment means/sample SDs.
  It does not store individual predictions or signals.
- `python -m src.analysis.run --plot RUN_ID` reads that report, checks the
  summary and displays three paired fold plots without re-running models or
  exporting images. Use the ID without the .json suffix.
