# Current task

Experimental branch only: evaluate GoodChannels timing before any merge. No training authorized. The earlier Nov 25 run remains paused.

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

Open: exclusion reporting and data version. Defer native reference timing
pending mentor feedback on continuous decoding. No training authorized.
The config declares the unseen-participant hypothesis and fixed, untuned
model settings. Compare paired trial accuracies separately in each design.

Reserve the complete test set first, then split the training portion into
fit and validation. E01 excludes the target from both. E02 preserves the
entire target test half. E03 preserves the full held-out session. The
seed is 0. Validate on one entire other participant in E01, one target
development session in E02, and one other target session in E03.
No training authorized.

The shared MATLAB alignment tools and GoodChannels label review now live in
the clone. Synthetic alignment, Python input checks and notebook execution
passed; synthetic trial fields matched the historical builder. This does not
validate real recordings. Use the shared registry for eligibility.

Shared fold and paired-score checks pass synthetic tests. The shared runner, local JSON
report and plot, and pinned Python environment are in place. A synthetic
nine-fold test exercised paired scoring, report readback and plotting.
For trusted local files only (pickle metadata), use session_inventory()
in src/tools/inputs.py to check complete recordings and exact duplicate
signals. The local audit found missing pairs and no exact duplicates.
The nine folds use the 37 available recordings. P02S01 and P02S02 are
unavailable, not deleted. A changed inventory requires review before use.
E02 splits by whole session, assigning any extra session to development,
and still scores individual trials. A future
learning curve would vary target training sessions against fixed test
sessions; its increments and compute budget remain undecided.
Use prepare_sessions as the run_paired callback. It ignores saved splits and reads NS5 separately
per recording. One session passed both window paths. Trial splits are
not supported by this callback. The shared target order is P04, P06, P01.

native_reference() requires explicit local Meta paths and pairs of
zero-based prompt row and exclusive sample endpoint. Five mapped contexts
passed a format check. Use only Meta's official training partition:
each context and prompt must fit a single training interval in the
adjacent discrete_gestures_corpus.csv. Supply one eligible endpoint per
prompt. Sample up to 25 distinct prompts per gesture per recording
without replacement using the study seed. Endpoint timing remains open.
Use the single external UTAH_RESULTS_ROOT for reports. No real study scores were generated.
