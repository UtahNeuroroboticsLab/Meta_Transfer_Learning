# Current task

Active decision: fully continuous offline decoding for both models on
identical eight-second blocks, including background. No training authorized.
The previous trial-only implementation remains on codex/goodchannels-labels.

Shared input grid implemented: 16,000 samples, 1,598 unshifted Meta
outputs, one every 5 ms. Synthetic checks cover background, explicit
unknown masks, crossing pulses and incomplete tails. Input blocks never
depend on labels. The old runner is blocked for continuous studies.

continuous_session preserves all waveform context. For both loss and
scoring use only the returned rows, never compress time before inference.
Mask the full trial for missing or clipped onset or no pulse on the
continuous grid. Unannotated gaps are not verified background. Synthetic
checks cover cross-block masking; prior trial counts are not new counts.

Keep shorter final blocks at their actual length, without padding, when
at least one decoder kernel fits. Synthetic tests cover 83 seconds and
the 20/21-sample cutoff. Downstream models must honor the same grid.

Boundary pulses supervise every available output in both blocks. Use
the separate session event map for evaluation, one key per source trial.
A synthetic 7.980–8.020 s pulse gave four and two positive timestamps
across the decoder restart but only one reference event.

fit_continuous_pair accepts fit blocks only. It returns neural sigmoid
scores and independent LinearSVC margins at all shared timestamps.
Masked BCE includes background. Only positive endpoints with a full
one-second history in the block contribute alignment (0.1 per group).
Adapter convolutions use left padding and group normalization runs per
sample. LinearSVC uses trailing one-second features with partial chunks
at startup (empty statistics are zero); the LSTM can retain earlier
block history. Both reset at block boundaries. Offline preprocessing
is still noncausal. Synthetic paired tests and a released-checkpoint
forward check passed, not a participant performance evaluation.

Next: connect continuous scoring and reporting to the shared runner.
Set detection thresholds on validation only. Retain paired trial accuracy
and separately measure misses and false activations during continuous
evaluation; agree on matching and denominators first. Meta CLER alone
does not count all unmatched events. No real-time performance claim.

## Prior implementation and inherited study decisions

The active registry contains six distinct participants across six datasets (39 sessions). See study_config.json for IDs and AGENTS.md for the three standard comparisons. Do not infer identities for future datasets.

Development plan: three folds per experiment, with the same three distinct
eligible targets sampled once using a fixed seed. Compare scikit-learn LinearSVC
with the mean + SD adapter and frozen Meta decoder. Report paired fold
accuracies and their mean and sample SD. See study_config.json.

Right-hand Utah procedure order: left (away from palm), right (toward
palm), up, down, tap (legacy "press"). Use meta_output_ids() for both
decoder columns and teacher targets. Do not reuse historical permutations
or include index/middle outputs. Historical results have not been rescored.

Use KDF gesture identity and the GoodChannels onset-relative [80, 120) ms
pulse on a 5 ms recording grid. Score each trial once using each model's
peak class score in [-50, 150) ms relative to the grid step immediately
before pulse onset, clipped to trial bounds. Synthetic runner tests cover
paired aggregation; no real predictions have been evaluated.
Synthetic tests check boundaries,
missed bursts and ambiguous starts. No nearest-endpoint fallback. Use past-only history across trial
starts within a contiguous recording partition. Pad only at its start;
require split boundaries before preprocessing and never join gaps.
Timing is offline eligibility, not an online trigger. Accuracy is untested.

Shared offline signal preparation now reads aligned NS5 partitions separately
from GoodChannels. Preserve the native notch, resample with anti-aliasing,
then high-pass once and convert counts to microvolts using the verified
NS5 ranges. Synthetic tests check gain and reject floating-point input.
No waveform z-score or extra Reinhard pass. Use the shared 14-channel hardware
selection for both models. Meta physical units remain open.
The paired runner now accepts shared prepared inputs and independent native
Meta references. Strict local checkpoint loading matched all 20 tensors;
synthetic logits matched the released architecture. The historical MAV
feature variant matched on synthetic data. Phase-align the decoder after
the adapter so its last kernel ends at the final input sample. This does
not imply causal streaming equivalence. No study training authorized.

Next: resolve missing recordings and exclusions, native
reference timing, seed, folds, validation,
native LinearSVC C, batch size, epochs, hypothesis, data version and results root.

The shared MATLAB alignment tools and GoodChannels label review now live in
the clone. Synthetic alignment, Python input checks and notebook execution
passed; synthetic trial fields matched the historical builder. This does not
validate real recordings. Use the shared registry for eligibility; resolve
remaining missing aligned inputs before training.

Shared fold and paired-score checks pass synthetic tests. They do not assign
folds, decide eligibility, or approve model preprocessing. The shared runner, local JSON
report and plot, and pinned Python environment are in place. A synthetic
nine-fold test exercised paired scoring, report readback and plotting.
For trusted local files only (pickle metadata), use session_inventory()
in src/tools/inputs.py to check complete recordings and exact duplicate
signals. The local audit found missing pairs and no exact duplicates.
Missing recordings are not automatically excluded.
E02 splits by whole session, assigning any extra session to development,
and still scores individual trials. A future
learning curve would vary target training sessions against fixed test
sessions; its increments and compute budget remain undecided.
Use prepare_sessions as the run_paired callback. It ignores saved splits and reads NS5 separately
per recording. One session passed both window paths. Trial splits are
not supported by this callback. No real folds have been assigned.

native_reference() requires explicit local Meta paths and pairs of
zero-based prompt row and exclusive sample endpoint. Five mapped contexts
passed a format check. Use only Meta's official training partition:
each context and prompt must fit a single training interval in the
adjacent discrete_gestures_corpus.csv. Supply one eligible endpoint per
prompt. Sample up to 25 distinct prompts per gesture per recording
without replacement using the study seed. Endpoint timing remains open.
Approve one external results root before use. No real study scores were generated.
