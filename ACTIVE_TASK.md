# Current task

Experimental branch only: evaluate GoodChannels timing before any merge. No training authorized. The earlier Nov 25 run remains paused.

The active registry contains six distinct participants across six datasets (39 sessions). See study_config.json for IDs and AGENTS.md for the three standard comparisons. Do not infer identities for future datasets.

Development plan: three folds per experiment, with the same three distinct
eligible targets sampled once using a fixed seed. Compare the linear SVM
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
selection for both models. Meta physical units remain open. No model fitting or real-data runner enabled.

Neural components only: historical adapter matched exactly with shared
random weights on synthetic inputs. Verified frozen gradient flow and
grouped mean/SD arithmetic. No pretrained weights loaded. Before runner
integration, verify checkpoint, reference feature definitions and ordering,
and score timestamps: the final convolution output indexes sample 1990
of 2000 (zero-based), nine samples before the last input sample. The
adapter also mixes time within the context. Do not claim streaming parity.

Next: settle eligibility, E02 split unit and odd-count handling, seed,
assignments and validation. Confirm signal processing,
SVM C, feature extraction details, optimization, hypothesis,
data version and output location before running.

The shared MATLAB alignment tools and GoodChannels label review now live in
the clone. Synthetic alignment, Python input checks and notebook execution
passed; synthetic trial fields matched the historical builder. This does not
validate real recordings. Use the shared registry for eligibility; resolve
remaining missing aligned inputs before training.

Shared fold and paired-score checks pass synthetic tests. They do not assign
folds, decide eligibility, or approve model preprocessing. The shared runner, local JSON
report and plot, and pinned Python environment are in place. A synthetic
nine-fold test exercised paired scoring, report readback and plotting.
No study data backend or model fitting is enabled. Approve one external
results root before use. No real study scores were generated.
