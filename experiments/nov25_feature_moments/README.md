# Four-feature EMG alignment loss
README · Nov. 25 experiment · No CORAL
Purpose: train a Utah-to-Meta waveform adapter using gesture classification and four separate feature-distribution penalties. The released Meta decoder remains frozen. RMS is reserved for evaluation.
## 1. Full loss
L = LCE + β₁ D(MAV) + β₂ D(MFL) + β₃ D(AR4) + β₄ D(HIST)
All four β weights default to 0.1. No covariance-matching or separate legacy CORAL loss is included.
LCE = −(1/B) Σᵦ log p(b, yᵦ)
The correct-class probability comes from softmax over the five selected Meta logits, averaged across the seven central output bins before softmax. B is the batch size; yᵦ is the true gesture.
## 2. Feature definitions
Each 1-second, 2 kHz waveform is divided into four nonoverlapping windows of N = 500 samples per channel. With 16 channels, this gives 64 feature rows per adapted or Meta trial. These are correlated measurements, not 64 independent trials.
MAV — Mean absolute value
MAV(x) = (1/N) Σₜ |xₜ|
Typical signal amplitude, regardless of sign.
Trainer line 57 (ls is a historical variable name):
ls = windows.abs().mean(-1)
MFL — Maximum fractal length
MFL(x) = log₁₀(√max[Σₜ₌₂ᴺ (xₜ − xₜ₋₁)², 10⁻¹²])
Summarizes the size of changes between neighboring samples; the floor prevents logarithm of zero.
Trainer line 61:
mfl = windows.diff().square().sum(-1).clamp_min(1e-12).sqrt().log10()
AR(4) — Autoregressive coefficients
x̂ₜ = a₁xₜ₋₁ + a₂xₜ₋₂ + a₃xₜ₋₃ + a₄xₜ₋₄
a = (XᵀX + λI)⁻¹ Xᵀy
λ = max[0.001 × tr(XᵀX)/4, 10⁻⁸]
Subtract the window mean first. Fit four weights predicting the next sample from the previous four, with a small ridge penalty. The four weights are the feature values.
Trainer lines 19–27:
x = x - x.mean(-1, keepdim=True)
lag = x.unfold(-1, 5, 1)
a, y = lag[..., :4].flip(-1), lag[..., 4:]
at = a.transpose(-1, -2)
g = at @ a
ridge = (g.diagonal(dim1=-2, dim2=-1).mean(-1) * .001).clamp_min(1e-8)
eye = torch.eye(4, device=x.device, dtype=x.dtype)
return torch.linalg.solve_ex(g + ridge[..., None, None] * eye, at @ y)[0].squeeze(-1)
HIST — Soft amplitude histogram
Aₖ = (1/N) Σₜ sigmoid[(xₜ/s − bₖ)/0.08]
h = [1 − A₁, A₁ − A₂, …, A₇ − A₈, A₈]
Eight boundaries bₖ evenly spaced from −1 to 1 form nine soft bins including both tails. The scale s is the 95th percentile of absolute Meta source amplitudes, floored at 10⁻⁶. The same s and bins apply to both signals. This is not separately normalizing the two devices.
Trainer lines 62–64 and 96–97:
edges = torch.linspace(-1, 1, 8, device=x.device, dtype=x.dtype)
above = ((windows[..., None] / unit - edges) / .08).sigmoid().mean(-2)
hist = torch.cat((1 - above[..., :1], above[..., :-1] - above[..., 1:], above[..., -1:]), -1)
## 3. Assemble and standardize the features
φ(x) = [MAV, MFL, a₁, a₂, a₃, a₄, h₁,…,h₉]
zⱼ = (φⱼ − mⱼᴹᵉᵗᵃ)/sⱼᴹᵉᵗᵃ
Fifteen coordinates in four groups (1, 1, 4, 9). The pooled Meta source mean and standard deviation for each coordinate are fixed and shared by the two domains. Gesture-specific reference statistics are built independently for each gesture.
Trainer lines 14–16, 49–65, 68–118 and 344:
return torch.cat((ls[..., None], mfl[..., None], ar4(windows), hist), -1)
(features(adapted, unit, args.amplitude) - origin) / scale
## 4. Per-gesture feature-distribution mismatch
μ(g,f,j) = (1/n) Σₖ z(k,f,j)
σ(g,f,j) = √[(1/(n−1)) Σₖ (z(k,f,j) − μ(g,f,j))² + 10⁻⁸]
D(f) = 1/(|G| d(f)) Σ(g∈G) Σ(j=1…d(f)) [(μA−μM)² + (σA−σM)²]
A = adapted Utah; M = real Meta. G contains the gestures present and included in the batch. d(f) is 1 for MAV and MFL, 4 for AR, 9 for HIST. Average across coordinates inside each group, then across the included gestures. Each difference compares the same gesture. Meta moments use the full eligible reference pool; the adapted Utah moments use the current minibatch, not all Utah trials at once.
Trainer lines 232–254:
group = z[labels==g].flatten(0,1)
if len(group)<2:
    continue
mean = group.mean(0)
sd = (group.var(0,unbiased=True)+1e-8).sqrt()
ref_sd = (cov_ref[g].diagonal().clamp_min(0)+1e-8).sqrt()
me,se = (mean-mean_ref[g]).square(), (sd-ref_sd).square()
group_values.append(torch.stack([
    torch.stack((a.mean(),b.mean()))
    for a,b in zip(me.split(GROUP_SIZES),se.split(GROUP_SIZES))]))
return torch.stack(group_values).mean(0) if group_values else z.sum()*0+z.new_zeros((4,2))
The reference covariance diagonal supplies the individual variances for standard deviation. Off-diagonal covariances are not matched. This is mean and SD matching, not matching the entire joint distribution.
## 5. Assemble the full loss and update the adapter
Trainer lines 339–345:
raw, adapted = model.forward_with_adapter(x)
selected = raw.index_select(1, s.metacode.OUTPUT_INDICES)
mid = selected.shape[-1]//2
ce = F.cross_entropy(selected[..., mid-3:mid+4].mean(2), y)
terms = feature_moment_losses(
    (features(adapted,unit,args.amplitude)-origin)/scale,
    y,means,covs,included_mask)
loss = ce + (moment_weights * terms.sum(1)).sum()
The terms tensor has four rows and two columns (mean error and SD error). Sum each row, multiply by its own weight, then sum across groups and add cross-entropy. Backpropagation and AdamW update only the adapter; see trainer lines 299–302 and 357–359.
loss.backward()
torch.nn.utils.clip_grad_norm_(model.adapter.parameters(), 1., error_if_nonfinite=True)
optimizer.step()
## 6. Code navigation and experiment settings
Shared trainer: train_four_group_coral_nov25_v2.py (legacy filename, containing the active no-CORAL branch).
Launcher: standardized_emg_experiments/train_nov25_feature_moments.py. Lines 17–18 define the four weights; lines 25–27 select MAV, disable legacy mean/CORAL terms, and launch the active feature-moment objective.
a.amplitude,a.mean_weight,a.cov_weight = "mav",0.,0.
a.moment_weights = a.weights
fit(a)
Default split: 239 Utah training trials, 60 validation trials, 50 untouched Nov. 25 holdout trials (154914). The left/in, right/out and press/click correspondences are provisional. Meta is prompt-centered while Utah is burst-centered. Checkpoint selection uses validation accuracy then CE. RMS, spectral shape, and burst activity are evaluation checks, not terms in the objective.
Main code path: features() → reference() / feature_moment_losses() → loss = ce + (moment_weights * terms.sum(1)).sum().

## Completed run

The [results folder](standardized_emg_experiments/nov25_feature_moments_retry/) contains the adapter, protocol, progress, report, and validation and holdout diagnostics. The epoch 29 checkpoint scored 65% on validation and 78% on the 50-trial holdout. This is a result for one split, not a cross-participant estimate.

Input recordings, derived trial datasets, and Meta reference caches are not included. To rerun, set `UTAH_EMG_ROOT` to the lab `MATLAB_Jupyter` workspace containing `05_cross_user_generalization`, its runner scripts, and required local artifacts. Use `standardized_emg_experiments/train_nov25_feature_moments.py --train --out <new-directory>` for this loss.