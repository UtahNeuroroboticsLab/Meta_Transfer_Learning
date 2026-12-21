"""Candidate: four-group CORAL with streaming references and explicit scale checks.

No files are written and no real data are loaded unless called with --train.
The original trainer, model, checkpoint, and diagnostics are left untouched.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

SAMPLES = 500
GROUP_SIZES = (1, 1, 4, 9)
FEATURES = ("L-scale", "MFL (log10 L2 difference norm)", "ridge AR4", "soft histogram (9 bins)")


def ar4(x):
    x = x - x.mean(-1, keepdim=True)
    lag = x.unfold(-1, 5, 1)
    a, y = lag[..., :4].flip(-1), lag[..., 4:]
    at = a.transpose(-1, -2)
    g = at @ a
    ridge = (g.diagonal(dim1=-2, dim2=-1).mean(-1) * .001).clamp_min(1e-8)
    eye = torch.eye(4, device=x.device, dtype=x.dtype)
    return torch.linalg.solve_ex(g + ridge[..., None, None] * eye, at @ y)[0].squeeze(-1)


#
# HOW ONE GESTURE'S DISTRIBUTION ENTERS THE LOSS
#
# Real Meta source pool                    Current Utah training minibatch
#    | ALL eligible reference trials            | frozen-decoder adapter output
#    v                                          v
# 250 ms windows per channel             Same 250 ms windows per channel
#    | 15 feature values per row                | same 15 feature values
#    v                                          v
# Keep rows labeled gesture g             Keep rows labeled gesture g
#    | accumulate across every chunk            | aggregate within this batch
#    v                                          v
# Fixed Meta mean + covariance  <-------->  Adapted mean + covariance
#                  compare g to g; never pool classes for alignment
#
# Shared histogram bin scale and feature standardization come from Meta only.
# The optimizer sees these moments, not the full shape of either distribution.
# Held-out Utah trials never contribute to the reference or training moments.
#
def features(x, unit, amplitude="l_scale"):
    if x.ndim != 3 or x.shape[-1] < SAMPLES or x.shape[-1] % SAMPLES:
        raise ValueError(f"Expected [batch, channels, time], with whole {SAMPLES}-sample windows: {x.shape}")
    # [trial, channel, time] -> [trial, channel * time_windows, samples].
    # At 2 kHz each window is 500 samples; a 1 s, 16-channel trial gives
    # 4 * 16 = 64 rows. Those rows are measurements from ONE trial.
    windows = x.unfold(-1, SAMPLES, SAMPLES).flatten(1, 2)
    if amplitude == "mav":
        ls = windows.abs().mean(-1)
    else:
        rank = torch.arange(SAMPLES, device=x.device, dtype=x.dtype)
        ls = (windows.sort(dim=-1).values * (2 * rank - SAMPLES + 1) / (SAMPLES * (SAMPLES - 1))).sum(-1)
    mfl = windows.diff().square().sum(-1).clamp_min(1e-12).sqrt().log10()
    edges = torch.linspace(-1, 1, 8, device=x.device, dtype=x.dtype)
    above = ((windows[..., None] / unit - edges) / .08).sigmoid().mean(-2)
    hist = torch.cat((1 - above[..., :1], above[..., :-1] - above[..., 1:], above[..., -1:]), -1)
    return torch.cat((ls[..., None], mfl[..., None], ar4(windows), hist), -1)


class ReferenceMoments:
    """Parallel variance updates in float64; memory is O(features squared)."""

    def __init__(self):
        self.count, self.mean, self.scatter = 0, None, None

    def add(self, z):
        z = z.double()
        n = len(z)
        if not n:
            return
        mu = z.mean(0)
        carry = z - mu
        scatter = carry.T @ carry
        if self.count == 0:
            self.count, self.mean, self.scatter = n, mu, scatter
            return
        delta = mu - self.mean
        total = self.count + n
        self.scatter = self.scatter + scatter + torch.outer(delta, delta) * (self.count * n / total)
        self.mean = self.mean + delta * (n / total)
        self.count = total


@torch.no_grad()
def reference(rows, device, amplitude="l_scale"):
    # Only the histogram-unit estimate uses a subsample. The loop below
    # streams EVERY eligible Meta row into the reference moments.
    sample = rows[::max(1, len(rows)//128)]
    unit = float(torch.stack([torch.as_tensor(x).float() for x, _ in sample]).abs().quantile(.95).clamp_min(1e-6))
    pooled = ReferenceMoments()
    classes = [ReferenceMoments() for _ in range(5)]
    for i in range(0, len(rows), 32):
        block = rows[i:i+32]
        x = torch.stack([torch.as_tensor(x).float() for x, _ in block]).to(device)
        labs = [int(y) for _, y in block]
        if any(y not in range(5) for y in labs):
            raise ValueError(f"Unexpected Meta labels: {labs}")
        z = features(x, unit, amplitude)
        # Pooling across gestures here defines shared scaling constants only.
        # Each gesture's alignment target uses its own accumulator below.
        pooled.add(z.flatten(0, 1))
        for label in sorted(set(labs)):
            idx = [j for j, y in enumerate(labs) if y == label]
            classes[label].add(z[idx].flatten(0, 1))
    if any(c.count < 2 for c in classes):
        raise ValueError("Meta reference requires at least two channel-windows for every gesture.")
    scale = (pooled.scatter.diagonal() / pooled.count).clamp_min(0).sqrt().clamp_min(1e-6)
    mean_ref = torch.stack([(c.mean - pooled.mean) / scale for c in classes])
    cov_ref = torch.stack([(c.scatter / (c.count - 1)) / torch.outer(scale, scale) for c in classes])
    return unit, pooled.mean.float(), scale.float(), mean_ref.float(), cov_ref.float()


def diagnostics(d, model, test, meta, out, gesture_names=None, split="heldout"):
    """Out-of-loss checks; include counts when a spectrum is undefined."""
    import numpy as np
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import welch
    from scipy.stats import wasserstein_distance
    from scipy.spatial.distance import jensenshannon
    from matplotlib import pyplot as plt

    def checks(z):
        a = z.numpy()
        rms = np.median(np.sqrt(np.mean((a-a.mean(-1,keepdims=True))**2,axis=-1)),axis=-1)
        f, p = welch(a,fs=2000,nperseg=256,axis=-1)
        band = (f>=20)&(f<=850)
        p = p[...,band]
        total = p.sum(-1)
        frequency = f[band][(p.cumsum(-1)>=total[...,None]/2).argmax(-1)]
        frequency = np.where(total > 0, frequency, np.nan)
        # Avoid nanmedian warnings on wholly silent trials.
        mf = np.array([np.median(row[np.isfinite(row)]) if np.isfinite(row).any() else np.nan for row in frequency])
        ar = ar4(z).numpy()
        cc = []
        for n in range(1,6):
            c = ar[...,n-1].copy() if n<=4 else np.zeros_like(ar[...,0])
            for k in range(max(1,n-4),n):
                c += (k/n)*cc[k-1]*ar[...,n-k-1]
            cc.append(c)
        env = uniform_filter1d(np.median(np.abs(a),axis=1),size=100,axis=-1)
        floor, peak = np.quantile(env,[.2,.95],axis=-1)
        active_time = ((env>floor[:,None]+.25*(peak-floor)[:,None]).sum(-1)/2)
        valid = total > 0
        spectrum = (p[valid]/total[valid,None]).mean(0) if valid.any() else None
        return rms,mf,np.median(cc[-1],axis=-1),active_time,spectrum

    model.eval()
    device = d.s.metacode.DEVICE
    x = torch.stack([x for x,_ in test])
    with torch.inference_mode():
        output = torch.cat([model.adapter(batch.to(device)).cpu() for batch in x.split(16)])
    y = np.array([int(y) for _,y in test])
    rng = np.random.default_rng(7)
    report = {}
    titles = ("Native-scale RMS", "Welch median frequency (Hz)", "AR cepstral coefficient 5", "Burst active time (ms)")
    for g, name in enumerate(gesture_names or d.GESTURES):
        mask = y==g
        pool = [torch.as_tensor(x).float() for x,label in meta if int(label)==g]
        if not mask.any() or not pool:
            report[name] = dict(skipped="A group has no observations", utah_count=int(mask.sum()), meta_count=len(pool))
            continue
        select = rng.choice(len(pool),min(len(pool),int(mask.sum())),replace=False)
        before, after, reference = map(checks,(x[mask],output[mask],torch.stack([pool[i] for i in select])))
        fig, axs = plt.subplots(1,4,figsize=(14,4),constrained_layout=True)
        fig.suptitle(name)
        result = {}
        for ax,title,triplet in zip(axs,titles,zip(before,after,reference)):
            clean = [a[np.isfinite(a)] for a in triplet]
            a,b,c = clean
            ax.boxplot(clean)
            ax.set_xticks([1,2,3],["Utah input","Output","Meta"])
            ax.set_title(title)
            result[title] = dict(input_to_meta=float(wasserstein_distance(a,c)) if len(a) and len(c) else None,
                                 output_to_meta=float(wasserstein_distance(b,c)) if len(b) and len(c) else None,
                                 valid_counts=[len(a) for a in clean])
        result["paired_absolute_active_time_change_ms"] = float(np.median(np.abs(before[3]-after[3])))
        result["spectrum_js"] = {
            key: float(jensenshannon(z, reference[4],base=2)) if z is not None and reference[4] is not None else None
            for key,z in (("input_to_meta",before[4]),("output_to_meta",after[4]))
        }
        result["centered_rms_medians"] = dict(utah=float(np.median(before[0])),
                                              adapted=float(np.median(after[0])),
                                              meta=float(np.median(reference[0])))
        report[name] = result
        fig.savefig(out/f"{split}_features_g{g}.png",dpi=160)
        plt.close(fig)
    d.m.atomic_write(out/f"{split}_features.json",report)


def alignment(z, labels, mean_ref, cov_ref, included_classes=None, *, match_mean=True):
    # z contains adapted Utah measurements from THIS minibatch only.
    # One-hot membership selects each gesture's trials before calculating
    # moments. Multiple channels/windows do not create independent trials.
    # One operation per group rather than repeated graph-building slices.
    # Group-balanced weights preserve the original objective exactly.
    n, windows, dim = z.shape
    hot = F.one_hot(labels, num_classes=len(mean_ref)).to(z.dtype)
    count = hot.sum(0) * windows
    present = (count > 0).to(z.dtype)
    if included_classes is not None:
        present = present * included_classes
    mean = hot.T @ z.sum(1) / count.clamp_min(1)[:, None]
    residual = z - (hot @ mean)[:, None, :]
    per_trial = residual.transpose(1, 2) @ residual
    cov = (hot.T @ per_trial.reshape(n, -1)).view(len(mean_ref), dim, dim)
    cov = cov / (count - 1).clamp_min(1)[:, None, None]
    weights = z.new_tensor([1 / (len(GROUP_SIZES) * k) for k in GROUP_SIZES for _ in range(k)])
    mloss = ((mean - mean_ref).square() * weights).sum(-1) if match_mean else torch.zeros_like(present)
    closs = ((cov - cov_ref).square() * torch.outer(weights, weights)).sum((-1, -2))
    denominator = present.sum().clamp_min(1)
    return (mloss * present).sum() / denominator, (closs * present).sum() / (4 * denominator)


def gesture_mapping(left):
    """Return decoder IDs and MetaEvents indices, both in Utah class order."""
    meta_names = ("in", "out", "up", "down", "click")
    decoder_ids = dict(zip(meta_names, (6, 7, 8, 5, 4)))
    if left not in ("in", "out"):
        raise ValueError("Utah left must be confirmed as Meta in or out.")
    ordered = (left, "out" if left == "in" else "in", "up", "down", "click")
    return [decoder_ids[name] for name in ordered], [meta_names.index(name) for name in ordered], ordered


def feature_moment_losses(z, labels, mean_ref, cov_ref, included_classes=None):
    """Four equally defined mean + SD errors, with no off-diagonal comparison.

    z: current adapter batch, shared Meta-standardized feature coordinates.
    Reference: full eligible Meta pool for each gesture. Compute per-gesture
    marginal sample SD (not variance), then average over coordinates in each
    of MAV, MFL, AR4 and histogram and over present gestures.
    """
    group_values = []
    for g in range(len(mean_ref)):
        if included_classes is not None and not bool(included_classes[g]):
            continue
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


def fit(args):
    import diagnose_coral_waveforms as d

    m, s = d.m, d.s
    torch.set_num_threads(args.threads)
    base = d.ROOT / "05_cross_user_generalization"
    folder = base / "results/within_day_D25_Nov"
    protocol = next(r for r in json.loads((folder/"summary_checkpoint.json").read_text())["runs"]
                    if r["source_blocks"] == 6 and r["method"] == "meta_coral")
    holdout, pool = protocol["holdout"], protocol["pool"]
    if holdout in pool:
        raise ValueError("Holdout appears in the training/validation pool.")
    records = torch.load(folder/"preprocessed_records.pt", map_location="cpu", weights_only=False)
    train, val = m.split_pool(records, pool, "meta")
    for name, rows in (("training", train), ("validation", val)):
        if {int(y) for _, y in rows} != set(range(5)):
            raise ValueError(f"Missing gesture in {name} split.")
    s.metacode.load_original_meta_pipeline()
    model, device = s.metacode.model, s.metacode.DEVICE
    mapping, meta_order, meta_names = gesture_mapping(args.utah_left_meta or "in")
    included = (2,3,4) if args.utah_left_meta is None else tuple(range(5))
    included_mask = torch.tensor([i in included for i in range(5)],device=device)
    gesture_names = tuple(f"Utah {u} / Meta {v}" for u,v in
                          zip(("left","right","up","down","press"),meta_names))
    if args.utah_left_meta is None:
        gesture_names = ("Utah left / provisional Meta in", "Utah right / provisional Meta out", *gesture_names[2:])
    s.metacode.UTAH_TO_META_OUTPUTS = mapping
    s.metacode.OUTPUT_INDICES = torch.tensor(mapping, device=device)
    cache = base / "colab_cache/meta_rows.pt"
    if cache.exists():
        meta = torch.load(cache, map_location="cpu", weights_only=False)
    else:
        ds = s.MetaEvents()
        meta = [ds[i] for i in range(len(ds))]
    meta_to_utah = {meta_id: utah_id for utah_id, meta_id in enumerate(meta_order)}
    meta = [(wave, meta_to_utah[int(label)]) for wave,label in meta]
    unit, origin, scale, means, covs = reference(meta, device, args.amplitude)
    moment_weights = getattr(args,"moment_weights",None)
    if moment_weights is not None:
        if args.mean_weight or args.cov_weight:
            raise ValueError("The feature-moment protocol must not include legacy alignment losses.")
        moment_weights = torch.tensor(moment_weights,device=device,dtype=means.dtype)
    m.seed_all()
    model.adapter.load_state_dict(s.metacode.initial_adapter_state)
    model.meta_model.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.adapter.parameters(), lr=1e-3, weight_decay=1e-3)
    args.out.mkdir(exist_ok=False, parents=True)
    best_key, best_epoch, history = (-1., float("-inf")), 0, []
    report = dict(holdout=holdout, pool=pool, mapping=mapping, gesture_names=gesture_names,
                  mapping_status=("Left/right provisional readout slots, excluded from alignment" if args.utah_left_meta is None
                                  else "Left/right correspondence supplied explicitly; physical equivalence not verified by this script") + "; press/click assumed equivalent.",
                  alignment_classes=list(included),
                  train_count=len(train), val_count=len(val), meta_count=len(meta),
                  validation_selection="accuracy, then negative cross entropy; no test used in selection",
                  features=(("MAV", *FEATURES[1:]) if args.amplitude=="mav" else FEATURES),
                  segmentation=dict(window_samples=SAMPLES, sample_rate=2000, overlap=0, feature_values_per_row=15),
                  # Counts describe whole input pools, not effective sample sizes
                  # or the Utah adapted feature rows used by a single update.
                  coverage={name: {str(g):dict(trials=sum(int(y)==g for x,y in rows),
                              feature_rows=sum(x.shape[-2]*(x.shape[-1]//SAMPLES) for x,y in rows if int(y)==g))
                              for g in range(5)} for name,rows in (("utah_train_input",train),("meta_reference",meta))},
                  distribution_scope="Meta full reference pool per gesture; adapted Utah moments per gesture within each batch",
                  histogram_scale=unit, reference_mean=origin.tolist(),
                  reference_std=scale.tolist(), mean_weight=args.mean_weight, cov_weight=args.cov_weight,
                  centering_caveat="Meta reference is prompt-centered; Utah is burst-centered.")
    m.atomic_write(args.out/"protocol.json", report)
    if moment_weights is not None:
        report.update(objective="CE + sum of group weights times (squared mean difference + squared sample SD difference)",
                      moment_weights=moment_weights.tolist(), moment_groups=["MAV","MFL","AR4","histogram"])
        m.atomic_write(args.out/"protocol.json",report)
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.meta_model.eval()
        if device.type == "cuda":
            model.meta_model.lstm.dropout = 0.
            model.meta_model.lstm.train()
        totals = torch.zeros(3, device=device)
        moment_totals = torch.zeros((4,2),device=device)
        count = 0
        for x, y in s.loader(train, True, s.SEED + epoch):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            raw, adapted = model.forward_with_adapter(x)
            selected = raw.index_select(1, s.metacode.OUTPUT_INDICES)
            mid = selected.shape[-1]//2
            ce = F.cross_entropy(selected[..., mid-3:mid+4].mean(2), y)
            if moment_weights is not None:
                terms = feature_moment_losses((features(adapted,unit,args.amplitude)-origin)/scale,y,means,covs,included_mask)
                loss = ce + (moment_weights * terms.sum(1)).sum()
                moment_totals += terms.detach()*len(y)
                mean = cov = ce.new_zeros(())
            elif args.mean_weight or args.cov_weight:
                mean, cov = alignment((features(adapted, unit,args.amplitude)-origin)/scale, y, means,covs,included_mask,
                                      match_mean=bool(args.mean_weight))
            else:
                mean = cov = ce.new_zeros(())
            if moment_weights is None:
                loss = ce + args.cov_weight * cov
                if args.mean_weight:
                    loss = loss + args.mean_weight * mean
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.adapter.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack((ce.detach(), mean.detach(), cov.detach())) * len(y)
            count += len(y)
        val_result = s.eval_meta(val)
        ce, mean, cov = (totals/count).tolist()
        entry = dict(epoch=epoch, gesture_loss=ce, mean_loss=mean, covariance_loss=cov,
                     validation_accuracy=val_result["accuracy"], validation_loss=val_result["loss"])
        if moment_weights is not None:
            vals = moment_totals/count
            entry.pop("mean_loss")
            entry.pop("covariance_loss")
            entry["feature_moment_losses"] = {name:dict(mean=float(v[0]),sd=float(v[1]),weighted=float(w*v.sum()))
                for name,v,w in zip(report["moment_groups"],vals,moment_weights)}
        history.append(entry)
        print(entry, flush=True)
        key = (val_result["accuracy"], -val_result["loss"])
        if key > best_key:
            best_key, best_epoch = key, epoch
            tmp = args.out/"adapter.tmp"
            torch.save({k:v.detach().cpu() for k,v in model.adapter.state_dict().items()}, tmp)
            tmp.replace(args.out/"adapter.pt")
        m.atomic_write(args.out/"progress.json", dict(best_epoch=best_epoch, history=history))
        if epoch-best_epoch >= 10:
            break
    model.adapter.load_state_dict(torch.load(args.out/"adapter.pt", map_location=device, weights_only=True))
    test = [r["meta"] for r in records[holdout]]
    m.atomic_write(args.out/"report.json",
                   dict(report, best_epoch=best_epoch, history=history, validation=s.eval_meta(val),test=s.eval_meta(test),
                        diagnostic_reference="Meta source reference, not held-out Meta subjects"))
    diagnostics(d, model, test, meta, args.out, gesture_names)
    diagnostics(d, model, val, meta, args.out, gesture_names, split="validation")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--amplitude", choices=("l_scale","mav"), default="l_scale")
    p.add_argument("--utah-left-meta", choices=("in","out"),
                   help="Confirmed Meta equivalent of the Utah left prompt.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--mean-weight", type=float, default=.1)
    p.add_argument("--cov-weight", type=float, default=.1)
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("nov25_four_group_coral_v2"))
    args = p.parse_args()
    if not args.train:
        p.error("Training is opt-in with --train.")
    if any(not math.isfinite(x) or x < 0 for x in (args.mean_weight, args.cov_weight)):
        p.error("Loss weights must be finite and nonnegative.")
    if min(args.threads, args.epochs) < 1 or args.out.exists():
        p.error("Epochs and threads must be positive, and --out must not already exist.")
    fit(args)


if __name__ == "__main__":
    main()
