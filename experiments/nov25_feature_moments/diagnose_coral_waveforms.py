"""Post-fit signal diagnostics for the original Nov. 25 Meta-CORAL protocol."""
import importlib.util
import os
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.signal import resample_poly, welch
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

ROOT = Path(os.environ["UTAH_EMG_ROOT"])


def load(script):
    spec = importlib.util.spec_from_file_location(script, ROOT / "05_cross_user_generalization" / (script + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m = load("run_four_method_six_random_holdouts_scaling")
s = m.s
from matplotlib import pyplot as plt


def pca(arrays):
    # Same pooled standardized-feature PCA used by the D30 diagnostic.
    joined = np.concatenate(arrays)
    z = (joined-joined.mean(0))/joined.std(0).clip(1e-6)
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    return np.split(z @ vt[:2].T, np.cumsum([len(a) for a in arrays])[:-1])

LABELS = ("Raw Utah (2 kHz)", "Utah adapter input", "Adapter output", "Real Meta")
GESTURES = ("Thumb left / in*", "Thumb right / out*", "Thumb up", "Thumb down", "Thumb press / click")
CHANNELS = [0,1,2,3,4,5,6,7,8,9,11,13,14,15]
COLORS = ("#666666", "#0072b2", "#d55e00", "#009e73")


def raw_windows(folder, holdout):
    stamp = holdout.rsplit("_", 1)[1]
    f = next(folder.glob(f"Gesture_Trial_Dataset_Labeled_*_{stamp}_5Gestures_GoodChannels.pt"))
    trials = torch.load(f, map_location="cpu", weights_only=False)["all_trials"]
    samples = []
    with h5py.File(next(folder.glob(f"*_{stamp}_ns5_aligned.h5")), "r") as h5:
        data = h5["data"]
        for trial in trials:
            a, b = trial["start_idx"], trial["end_idx"]
            x = trial["ns5_vector"].numpy()
            rough = resample_poly(x, 1, 30, axis=0)
            activity = np.median(np.abs(rough - np.median(rough, axis=0)), axis=1)
            start = int(np.argmax(np.convolve(activity, np.ones(100)/100, mode="same"))) * 30 - 15000
            lo, hi = max(0,start), min(b-a,start+30000)
            segment = data[:,a+lo:a+hi].T if data.shape[0]==32 else data[a+lo:a+hi,:]
            window = np.zeros((30000,14), np.float32)
            window[lo-start:hi-start] = segment[:,CHANNELS]
            samples.append((resample_poly(window,1,15,axis=0).T, int(trial["gesture"])))
    return samples


def features(x):
    # One value per trial; channel median avoids treating channels as independent trials.
    x = x.astype(np.float64) - x.mean(-1,keepdims=True)
    freq, psd = welch(x, fs=2000, nperseg=256, axis=-1)
    band = (freq>=20) & (freq<=850)
    freq, psd = freq[band], psd[...,band]
    psd = psd / np.maximum(psd.sum(-1,keepdims=True),1e-30)
    median = freq[(psd.cumsum(-1)>=.5).argmax(-1)]
    rms = np.sqrt((x*x).mean(-1))
    wl = np.abs(np.diff(x,axis=-1)).mean(-1)
    zc = (x[...,1:]*x[...,:-1]<0).mean(-1)*2000
    return freq, psd, np.median(np.stack([rms,wl,zc,median],axis=-1),axis=1)


def diagnostics(pre, adapted, raw, meta, out):
    rng = np.random.default_rng(7)
    metrics = {}
    for g, gesture in enumerate(GESTURES):
        groups = [np.stack([np.asarray(x) for x,y in rows if y==g]) for rows in (raw,pre,adapted,meta)]
        # Equal sample count for PCA and summaries; deterministic real-Meta reference sample.
        n = min(map(len,groups))
        groups = [x if len(x)==n else x[rng.choice(len(x),n,replace=False)] for x in groups]
        fig, ax = plt.subplots(3, 4, figsize=(16,10), constrained_layout=True)
        fig.suptitle(f"Nov. 25 holdout — {gesture} | {n} windows per domain")
        for j, (label, x, color) in enumerate(zip(LABELS,groups,COLORS)):
            for ch in range(3):
                z = x[0,ch]
                ax[0,j].plot(np.arange(len(z))/2000-.5,z,lw=.65,label=f"Ch {ch}")
            ax[0,j].set(title=label, xlabel="Seconds from window center",ylabel="Native units")
            ax[0,j].legend(fontsize=8)
        stats = [features(x) for x in groups]
        # Average normalized spectra across channels, then across independent windows.
        spectra = [psd.mean(axis=(0,1)) for _,psd,_ in stats]
        def distances(i):
            a, b = stats[i][2], stats[3][2]
            return {
                "spectral_js": float(jensenshannon(spectra[i],spectra[3],base=2)),
                "zero_crossings_per_second_wasserstein": float(wasserstein_distance(a[:,2],b[:,2])),
                "median_frequency_hz_wasserstein": float(wasserstein_distance(a[:,3],b[:,3])),
            }
        before, after = distances(1), distances(2)
        metrics[gesture] = dict(n_per_domain=n, input_to_meta=before, output_to_meta=after,
                                percent_closer={k: 100*(before[k]-after[k])/before[k] if before[k] else None for k in before})
        for label,color,(f, psd, _) in zip(LABELS,COLORS,stats):
            per_trial = np.median(psd,axis=1)
            ax[1,0].semilogy(f,np.median(per_trial,axis=0).clip(1e-12),color=color,label=label)
        ax[1,0].set(title="Welch power spectrum",xlabel="Hz",ylabel="Relative power per bin")
        ax[1,0].legend(fontsize=7)
        arrays = [m.feature_matrix(torch.from_numpy(x).float()).numpy() for x in groups]
        # Balanced sample of channel-bin feature rows across domains.
        k = min(map(len,arrays))
        for xy,label,color in zip(pca([a[rng.choice(len(a),k,replace=False)] for a in arrays]),LABELS,COLORS):
            ax[1,1].scatter(*xy.T,s=4,alpha=.2,c=color,label=label)
        ax[1,1].set(title="PCA of CORAL features",xlabel="PC1",ylabel="PC2")
        ax[1,1].legend(fontsize=7)
        for panel, i, title in zip([ax[1,2],ax[1,3],ax[2,0],ax[2,1]],range(4),
                                    ("RMS (native units)","Waveform length per sample (native units)",
                                     "Zero crossings / second","Median power frequency (Hz)")):
            panel.boxplot([a[:,i] for _,_,a in stats])
            panel.set_xticks(range(1,5),["Raw","Input","Output","Meta"])
            panel.set_title(title,fontsize=9)
            if i<2: panel.set_yscale("log")
        ax[2,2].axis("off")
        ax[2,3].axis("off")
        ax[2,2].text(0,.9,"Native amplitude units differ by device.\nPSD compares shape, not absolute power.\nExample channel indices are not anatomical matches.\n*Utah left/right vs Meta in/out remains provisional.",
                     transform=ax[2,2].transAxes,va="top",fontsize=9)
        fig.savefig(out / f"gesture_{g}.png",dpi=180)
        plt.close(fig)
    m.atomic_write(out/"gesture_distance_metrics.json",metrics)


def main():
    out = Path(__file__).resolve().parent / "nov25_coral_signal_diagnostics"
    out.mkdir(exist_ok=True)
    base = ROOT / "05_cross_user_generalization"
    folder = base / "results/within_day_D25_Nov"
    old = next(r for r in json.loads((folder/"summary_checkpoint.json").read_text())["runs"]
               if r["method"]=="meta_coral" and r["source_blocks"]==6)
    records = torch.load(folder/"preprocessed_records.pt",map_location="cpu",weights_only=False)
    pre = [r["meta"] for r in records[old["holdout"]]]
    raw = raw_windows(ROOT/"00_data_preparation/session_20261125_152723/aligned_h5",old["holdout"])
    assert [y for _,y in raw]==[y for _,y in pre]
    s.metacode.load_original_meta_pipeline()
    s.metacode.UTAH_TO_META_OUTPUTS = [5,6,7,8,4]
    s.metacode.OUTPUT_INDICES = torch.tensor([5,6,7,8,4],device=s.metacode.DEVICE)
    cache = base/"colab_cache/meta_rows.pt"
    if cache.exists():
        meta = torch.load(cache,map_location="cpu",weights_only=False)
    else:
        ds = s.MetaEvents()
        meta = [ds[i] for i in range(len(ds))]
    train,val = m.split_pool(records,old["pool"],"meta")
    assert old["holdout"] not in old["pool"]
    print("Fitting original Meta-CORAL adapter; held-out data for diagnostics only",flush=True)
    ckpt = out/"adapter.pt"
    if ckpt.exists():
        s.metacode.model.adapter.load_state_dict(torch.load(ckpt,map_location="cpu"))
    else:
        result = m.train_meta_coral(train,val,val,meta)
        torch.save(s.metacode.model.adapter.state_dict(),ckpt)
        m.atomic_write(out/"validation_report.json",result)
    adapted=[]
    s.metacode.model.eval()
    with torch.no_grad():
        for x,y in s.loader(pre,False):
            _,a = s.metacode.model.forward_with_adapter(x.to(s.metacode.DEVICE))
            adapted.extend(zip(a.cpu(),y.tolist()))
    # Plot fresh Meta prompt windows from sampled source pool, never Utah holdout labels during fitting.
    diagnostics(pre,adapted,raw,meta,out)
    m.atomic_write(out/"report.json",dict(holdout=old["holdout"], mapping=[5,6,7,8,4],
                   test=s.eval_meta(pre), reference="Real Meta source-pool windows, not independent Meta test cohort"))
    print("Diagnostics saved:",out,flush=True)


if __name__=="__main__":
    main()
