"""Read trusted local study files only: both legacy formats contain pickled metadata."""
import hashlib

import h5py
import numpy as np
import pandas as pd
import torch

from .evaluation import Unit
from .goodchannels import recording_paths
from .preprocessing import model_partition
from .study import legacy_settings, recording_registry, window_settings, neural_settings, gesture_mapping
from .windows import labeled_windows, scoring_windows, trial_mask, _samples


def _paths(key):
    aligned, block, labels = recording_paths(*key.split("_"))
    return aligned / f"{block}_ns5_aligned.h5", block, labels


def _trials(unit):
    _, block, labels = _paths(unit.recording)
    # Locally generated NumPy scalar metadata requires the legacy pickle reader.
    rows = torch.load(labels, map_location="cpu", mmap=True, weights_only=False)["all_trials"]
    cfg = legacy_settings()
    previous = 0
    for row in sorted(rows, key=lambda r: r["start_idx"]):
        if (row["source_block"] != block or
                not previous <= row["start_idx"] < row["end_idx"] <= unit.stop or
                not 0 <= row["gesture"] < cfg["num_classes"] or
                row["auto_label_metadata"]["pre_pad_ms"] != cfg["pre_pad_ms"]):
            raise ValueError("Inconsistent GoodChannels recording, bounds or labels")
        previous = row["end_idx"]
        yield row


def _length(data, cfg):
    if (data.ndim != 2 or data.shape.count(cfg["input_channels"]) != 1 or
            data.dtype != np.int16 or np.asarray(data.file.attrs["Fs"]).item() != cfg["fs"]):
        raise ValueError("Unexpected NS5 layout or rate")
    return data.shape[1 - data.shape.index(cfg["input_channels"])]


def session_inventory():
    """Candidate whole sessions, missing keys, and aggregate counts; never assign folds."""
    cfg = legacy_settings()
    window, _ = window_settings()
    stride = _samples(window["stride_ms"], window["sample_rate_hz"])
    units, missing, seen = {}, [], set()
    total = eligible = positives = 0
    for dataset, owner in recording_registry().items():
        for session in owner["session_ids"]:
            key = f"{dataset}_{session}"
            path, _, labels = _paths(key)
            if not path.is_file() or not labels.is_file():
                missing.append(key)
                continue
            with h5py.File(path, "r") as f:
                data = f["data"]
                length = _length(data, cfg)
                digest = hashlib.sha256()
                for start in range(0, length, cfg["fs"]):
                    span = slice(start, start + cfg["fs"])
                    samples = data[span] if data.shape[0] == length else data[:, span].T
                    digest.update(samples.tobytes())
                if digest.digest() in seen:
                    raise ValueError("Duplicate NS5 recording")
                seen.add(digest.digest())
            unit = Unit(owner["participant_id"], key, 0, length)
            before = eligible
            for trial in _trials(unit):
                first, mask = trial_mask(trial, cfg["fs"], window)
                hits = mask[(-(first + 1)) % stride::stride].sum()
                total += 1
                eligible += int(hits > 0)
                positives += int(hits)
            if eligible == before:
                raise ValueError("Session has no eligible trials")
            units[key] = unit
    return units, missing, (total, eligible, positives)


def session_examples(unit, window, *, scoring):
    """One complete independent session. Never reuse the legacy train/val/test keys."""
    path, _, _ = _paths(unit.recording)
    cfg = legacy_settings()
    with h5py.File(path, "r") as f:
        if unit.start != 0 or unit.stop != _length(f["data"], cfg):
            raise ValueError("Expected a complete session")
    signal, origin = model_partition(path, unit.start, unit.stop)
    for row in _trials(unit):
        args = signal, row, cfg["fs"], window
        if scoring:
            contexts = dict(scoring_windows(*args, partition_start=origin))
        else:
            contexts = {end: x for end, x, _ in labeled_windows(*args, partition_start=origin)}
        if contexts:
            yield (unit.recording, row["start_idx"]), contexts, int(row["gesture"])


def prepare_sessions(parts, protocol):
    """Pass as prepare to run_paired after checked_plan validates the declared folds."""
    if protocol["splits"]["half_split_unit"] != "session":
        raise ValueError("Session preparation requires a declared session split")
    window = protocol["windowing"]

    def development(units):
        x, y = [], []
        for unit in units:
            for _, contexts, label in session_examples(unit, window, scoring=False):
                x.extend(contexts.values())
                y.extend([label] * len(contexts))
        return np.stack(x), np.asarray(y, dtype=np.int64)

    examples, truth = {}, {}
    for unit in parts["test"]:
        for key, contexts, label in session_examples(unit, window, scoring=True):
            examples[key], truth[key] = contexts, label
    return development(parts["train"]), development(parts["validation"]), examples, truth


def training_intervals(root):
    """Read Meta's official interval manifest alongside the recordings."""
    split = neural_settings()["loss"]["reference_split"]
    if split != "train":
        raise ValueError("Meta references require the training split")
    corpus = pd.read_csv(root / "discrete_gestures_corpus.csv", float_precision="round_trip")
    return {name: rows[["start", "end"]].to_numpy(dtype=float)
            for name, rows in corpus[corpus["split"] == split].groupby("dataset")}


def native_reference(selection):
    """Explicit trusted Meta paths -> (prompt row, exclusive sample endpoint) pairs.

    Only complete contexts inside a single training interval are eligible.
    """
    window, _ = window_settings()
    hz = window["sample_rate_hz"]
    width = _samples(window["context_ms"], hz)
    channels = neural_settings()["adapter_architecture"]["output_channels"]
    mapping = {row["meta"]: i for i, row in enumerate(gesture_mapping())}
    x, y, seen = [], [], set()
    manifests = {}
    for path, pairs in selection.items():
        path = path.resolve()
        if path.parent not in manifests:
            manifests[path.parent] = training_intervals(path.parent)
        intervals = manifests[path.parent].get(path.name)
        if intervals is None:
            raise ValueError("Recording outside Meta training split")
        prompts = pd.read_hdf(path, "prompts")
        with h5py.File(path, "r") as f:
            data = f["data"]
            if data.attrs["task"] != "discrete_gestures":
                raise ValueError("Wrong native Meta task")
            for index, end in pairs:
                key = path, end
                if (key in seen or not 0 <= index < len(prompts) or
                        not width <= end <= len(data)):
                    raise ValueError("Repeated or invalid reference selection")
                seen.add(key)
                prompt = prompts.iloc[index]
                block = data[end-width:end]
                times = block["time"]
                if not np.any((intervals[:, 0] <= min(times[0], prompt["time"])) &
                              (max(times[-1], prompt["time"]) < intervals[:, 1])):
                    raise ValueError("Reference crosses a Meta training interval boundary")
                emg = block["emg"].T
                if (prompt["name"] not in mapping or
                        not times[0] <= prompt["time"] < times[-1] + 1 / hz or
                        not np.all(np.rint(np.diff(times) * hz) == 1) or
                        np.rint((times[-1] - times[0]) * hz) != width - 1 or
                        emg.shape != (channels, width) or not np.isfinite(emg).all()):
                    raise ValueError("Invalid Meta prompt, sample clock or EMG")
                x.append(emg)
                y.append(mapping[prompt["name"]])
    if set(y) != set(mapping.values()):
        raise ValueError("Reference must include every mapped gesture")
    return np.stack(x).astype(np.float32), np.asarray(y, dtype=np.int64)
