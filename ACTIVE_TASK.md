# Current task

Experimental branch only: evaluate GoodChannels timing before any merge. No training authorized. The earlier Nov 25 run remains paused.

Micah confirmed seven distinct participants across seven datasets (45 sessions). See study_config.json for IDs and AGENTS.md for the three standard comparisons. Do not infer identities for future datasets.

Development plan: three folds per experiment, with the same three distinct
eligible targets sampled once using a fixed seed. Compare the linear SVM
with the mean + SD adapter and frozen Meta decoder. Report paired fold
accuracies and their mean and sample SD. See study_config.json.

Shared past-only windows and linear SVM feature extraction match the earlier
comparison design. Synthetic SVM features matched exactly. This branch selects
trainKin timing, retaining the prompted gesture identity. A local read-only
coverage check found a participant with no eligible windows under the current
trailing interval. No fallback or exclusions. Review coverage before merging;
synthetic checks cover paired window targets, not classification accuracy.
Treat detected timing as offline eligibility, not a model input or online
trigger. Review test-time availability before making deployment claims.
Next: settle eligibility, E02 split unit and odd-count handling, seed,
assignments and validation. Confirm gesture mapping, signal processing,
scoring unit, SVM C, adapter details, optimization, hypothesis,
data version and output location before running.

The shared MATLAB alignment tools and GoodChannels label review now live in
the clone. Synthetic alignment, Python input checks and notebook execution
passed; synthetic trial fields matched the historical builder. This does not
validate real recordings. Resolve low Oct 24 detection coverage and missing
aligned inputs before selecting eligible sessions. No exclusions approved.

Shared fold and paired-score checks pass synthetic tests. They do not assign
folds, decide eligibility, or approve model preprocessing. The shared runner, local JSON
report and plot, and pinned Python environment are in place. A synthetic
nine-fold test exercised paired scoring, report readback and plotting.
No study data backend or model fitting is enabled. Approve one external
results root before use. No real study scores were generated.
