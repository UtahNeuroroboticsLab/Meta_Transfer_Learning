"""Historical GoodChannels labeling for QC, not model preprocessing or splitting."""
from collections import defaultdict
from pathlib import Path
import os

import h5py
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from .study import legacy_settings, recording_registry

PROFILE = legacy_settings()


def recording_paths(dataset, session):
    if session not in recording_registry()[dataset]["session_ids"]:
        raise ValueError("Unregistered session for this dataset")
    root = Path(os.environ["UTAH_DATA_ROOT"]).expanduser().resolve(strict=True)
    aligned = root / ("session_" + dataset.replace("-", "_")) / "aligned_h5"
    block = f"TrainingData_{dataset}_{session}"
    date = dataset.split("-")[0]
    tensor = aligned / f"Gesture_Trial_Dataset_Labeled_{date}_{session}_5Gestures_GoodChannels.pt"
    return aligned, block, tensor


def label_session(dataset, session):
    """Return all trials in memory. Never overwrite saved tensors or create folds."""
    aligned, block, _ = recording_paths(dataset, session)
    return _process_block(aligned, block)


def summarize(trials):
    """Count original prompts and detected bursts, including missing classes."""
    result = {}
    for index, name in enumerate(PROFILE["gesture_names"]):
        group = [t for t in trials if t["gesture"] == index]
        hits = sum(bool(t["auto_label_events"][0]["detected"]) for t in group)
        result[name] = {"prompts": len(group), "detected": hits}
    return result


def plot_alignment(trials, gesture):
    """Display retained-channel envelopes and label spans without exporting data."""
    import matplotlib.pyplot as plt

    group = [t for t in trials if t["gesture"] == gesture]
    if not group:
        raise ValueError("No prompts for this gesture")
    fs = PROFILE["fs"]
    fig, ax = plt.subplots(figsize=(14, 3))
    offset = 0
    for trial in group:
        signal = envelope(trial["ns5_vector"].numpy())
        ax.plot((offset + np.arange(len(signal))) / fs, signal, color="black", lw=0.7)
        for key, color in (("trainKin_original", "gray"), ("trainKin", "tab:blue")):
            for start, end in intervals(trial[key][:, gesture].numpy() > 0):
                ax.axvspan((offset + start) / fs, (offset + end) / fs, color=color, alpha=.3)
        offset += trial["length"]
    ax.set(title=PROFILE["gesture_names"][gesture], xlabel="Concatenated time (s)",
           ylabel="Mean absolute EMG (normalized)")
    return fig


def intervals(mask):
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    d = np.diff(np.pad(mask.astype(np.int8), (1, 1)))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def moving_average(x, win):
    return np.convolve(x, np.ones(win, np.float32) / win, mode="same")


def envelope(emg):
    return moving_average(
        np.mean(np.abs(emg), axis=1),
        max(1, round(PROFILE["envelope_window_ms"] / 1000 * PROFILE["fs"])),
    )


def robust_med_sigma(x):
    med = float(np.median(x))
    sigma = float(1.4826 * np.median(np.abs(x - med)))
    if not np.isfinite(sigma) or sigma < 1e-8:
        sigma = float(np.std(x) + 1e-8)
    return med, sigma


def remove_short_runs(mask, min_len):
    out = np.zeros(len(mask), dtype=bool)
    for start, end in intervals(mask):
        if end - start >= min_len:
            out[start:end] = True
    return out


def preprocess_emg(raw):
    """Detector and QC only. Never use this normalized waveform as model input."""
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D EMG, got {raw.shape}")
    if raw.shape[0] == PROFILE["input_channels"] and raw.shape[1] != PROFILE["input_channels"]:
        raw = raw.T
    if raw.shape[1] != PROFILE["input_channels"]:
        raise ValueError(f"Unexpected EMG channel count: {raw.shape}")

    nyq = PROFILE["fs"] / 2
    filters = (
        butter(PROFILE["filter_order"], np.asarray(PROFILE["notch_hz"]) / nyq, btype="bandstop", output="sos"),
        butter(PROFILE["filter_order"], PROFILE["lowpass_hz"] / nyq, btype="lowpass", output="sos"),
        butter(PROFILE["filter_order"], PROFILE["highpass_hz"] / nyq, btype="highpass", output="sos"),
    )
    out = np.empty(raw.shape, dtype=np.float32)
    for channel in range(raw.shape[1]):
        x = np.asarray(raw[:, channel], dtype=np.float64)
        for sos in filters:
            x = sosfiltfilt(sos, x)
        sd = float(x.std())
        if sd < 1e-8:
            out[:, channel] = 0
            continue
        if not np.isfinite(sd):
            raise ValueError(f"Bad standard deviation for channel {channel}: {sd}")
        out[:, channel] = ((x - x.mean()) / sd).astype(np.float32)
    return out


def upsample_labels(kdf_h5, sample_count):
    with h5py.File(kdf_h5, "r") as h5:
        nip = h5["trainNIPtime"][:].reshape(-1).astype(np.int64)
        kin = h5["trainKin"][:, :PROFILE["num_classes"]].astype(np.float32)
    if not nip.size or kin.shape != (len(nip), PROFILE["num_classes"]) or not np.isfinite(kin).all():
        raise ValueError("Missing or incompatible KDF prompts")
    order = np.argsort(nip)
    nip, kin = nip[order], kin[order]
    local = nip - nip[0]
    all_samples = np.arange(sample_count, dtype=np.int64)
    preceding = np.searchsorted(local, all_samples, side="right") - 1
    valid = preceding >= 0
    labels = np.zeros((sample_count, PROFILE["num_classes"]), dtype=np.float32)
    source = kin[preceding[valid]]
    active = np.any(source != 0, axis=1)
    rows = np.flatnonzero(valid)[active]
    labels[rows, np.argmax(source[active], axis=1)] = 1
    return labels, nip[0] + all_samples


def detect_window(env, old_start, old_end, trial_end, med, sigma):
    high_thr = med + PROFILE["activity_mad_mult"] * sigma
    low_thr = med + PROFILE["low_mad_mult"] * sigma
    search_start = max(0, old_start - round(PROFILE["search_before_ms"] / 1000 * PROFILE["fs"]))
    search_end = min(
        len(env), trial_end, old_end + round(PROFILE["search_after_ms"] / 1000 * PROFILE["fs"])
    )
    segment = env[search_start:search_end]
    high = remove_short_runs(
        segment > high_thr, round(PROFILE["min_burst_ms"] / 1000 * PROFILE["fs"])
    )
    runs = intervals(high)
    if not runs:
        return None, None, False, high_thr, low_thr
    start, end = max(runs, key=lambda ab: np.sum(segment[ab[0]:ab[1]] - high_thr))
    start, end = search_start + start, search_start + end
    while start > search_start and env[start - 1] > low_thr:
        start -= 1
    while end < search_end and env[end] > low_thr:
        end += 1
    start = max(0, start - round(PROFILE["pre_pad_ms"] / 1000 * PROFILE["fs"]))
    end = min(len(env), trial_end, end + round(PROFILE["post_pad_ms"] / 1000 * PROFILE["fs"]))
    return start, end, end > start, high_thr, low_thr


def _process_block(aligned, block):
    counters = defaultdict(int)
    ns5_h5 = aligned / f"{block}_ns5_aligned.h5"
    kdf_h5 = aligned / f"{block}_kdf.h5"
    print(f"Loading and filtering {block}...")
    with h5py.File(ns5_h5, "r") as h5:
        if "Fs" in h5.attrs and float(np.asarray(h5.attrs["Fs"]).item()) != PROFILE["fs"]:
            raise ValueError("Unexpected EMG sampling frequency")
        raw = h5["data"][:]
    emg = preprocess_emg(raw)
    del raw
    labels, nip = upsample_labels(kdf_h5, len(emg))

    active = labels.sum(axis=1) > 0.5
    blocks = []
    for start, end in intervals(active):
        if end - start < PROFILE["min_active_samples"]:
            continue
        gesture = int(np.argmax(labels[start:end].sum(axis=0)))
        if gesture in range(PROFILE["num_classes"]):
            blocks.append((start, end, gesture))

    env = envelope(emg)
    trials = []
    extension = round(PROFILE["label_extend_ms"] / 1000 * PROFILE["fs"])
    for index, (old_start, old_end, gesture) in enumerate(blocks):
        segment_end = blocks[index + 1][0] if index + 1 < len(blocks) else min(
            len(emg), old_end + extension
        )
        segment_start = old_start
        local_old_end = old_end - segment_start
        trial_emg = emg[segment_start:segment_end]
        trial_env = env[segment_start:segment_end]
        original = np.zeros((len(trial_emg), PROFILE["label_columns"]), dtype=np.float32)
        original[:local_old_end, gesture] = 1
        extended = original.copy()
        extended[:min(len(extended), local_old_end + extension), :PROFILE["num_classes"]] = 0
        extended[:min(len(extended), local_old_end + extension), gesture] = 1

        rest = original[:, :PROFILE["num_classes"]].sum(axis=1) == 0
        med, sigma = robust_med_sigma(trial_env[rest] if rest.sum() > PROFILE["min_rest_samples"] else trial_env)
        new_start, new_end, detected, high, low = detect_window(
            trial_env, 0, local_old_end, len(trial_env), med, sigma
        )
        final = np.zeros((len(trial_emg), PROFILE["label_columns"]), dtype=np.float32)
        if detected:
            final[new_start:new_end, gesture] = 1

        counters[gesture] += 1
        trials.append({
            "gesture": gesture,
            "trial_num": counters[gesture],
            "source_block": block,
            "start_idx": int(segment_start),
            "end_idx": int(segment_end),
            "length": int(segment_end - segment_start),
            "active_start_idx": int(old_start),
            "active_end_idx": int(old_end),
            "active_length": int(old_end - old_start),
            "ns5_vector": torch.from_numpy(trial_emg[:, PROFILE["retained_channels"]].copy()),
            "trainKin_original": torch.from_numpy(original),
            "trainKin_forward_extended_before_relabel": torch.from_numpy(extended),
            "trainKin_relabel_seed": torch.from_numpy(original.copy()),
            "trainKin": torch.from_numpy(final),
            "trainNIPtime": torch.from_numpy(nip[segment_start:segment_end].copy()),
            "ns5_sample": torch.arange(segment_start + 1, segment_end + 1),
            "valid_mask": torch.ones(len(trial_emg), dtype=torch.float32),
            "bad_rest_mask": torch.zeros(len(trial_emg), dtype=torch.float32),
            "extreme_spike_mask": torch.zeros(len(trial_emg), dtype=torch.float32),
            "auto_label_events": [{
                "gesture": gesture, "old_start": 0, "old_end": local_old_end,
                "new_start": int(new_start) if detected else None,
                "new_end": int(new_end) if detected else None,
                "detected": bool(detected), "converted_to_rest": not bool(detected),
                "activity_threshold": float(high), "low_threshold": float(low),
            }],
            "auto_label_metadata": {
                "activity_mad_mult": PROFILE["activity_mad_mult"],
                "low_mad_mult": PROFILE["low_mad_mult"],
                "min_burst_ms": PROFILE["min_burst_ms"],
                "search_before_ms": PROFILE["search_before_ms"],
                "search_after_ms": PROFILE["search_after_ms"],
                "pre_pad_ms": PROFILE["pre_pad_ms"],
                "post_pad_ms": PROFILE["post_pad_ms"],
                "artifact_masking": False,
                "invalid_fraction": 0.0,
            },
        })
    del emg, labels, env
    print(f"  found {len(trials)} trials")
    return trials
