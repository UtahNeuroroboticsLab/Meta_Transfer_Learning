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
from .windows import (continuous_blocks, continuous_targets, labeled_windows,
                      scoring_windows, trial_mask, _samples)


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


def continuous_session(unit, window):
    """Return prepared blocks and a separate session-level evaluation map.

    Each (recording, native trial start) maps to one (start, stop, gesture)
    pulse on the model clock, even when multiple blocks contain positives.
    Count these keys, not block-local rising edges. Never pass them to inference.
    Times are inclusive sample indices. Only annotated trials with a pulse
    on the session grid establish known labels. Never infer rest in gaps.
    """
    if window["continuous"]["uncertain_intervals"] != "mask_full_trial":
        raise ValueError("Undeclared uncertainty policy")
    if window["continuous"]["boundary_events"] != "one_per_source_trial":
        raise ValueError("Unsupported boundary event policy")
    path, _, _ = _paths(unit.recording)
    cfg = legacy_settings()
    with h5py.File(path, "r") as f:
        if unit.start != 0 or unit.stop != _length(f["data"], cfg):
            raise ValueError("Expected a complete session")
    signal, origin = model_partition(path, unit.start, unit.stop)
    blocks = list(continuous_blocks(signal, window, partition_start=origin))
    if not blocks:
        raise ValueError("Session too short for a single decoder output")
    grid = np.concatenate([indices for _, indices in blocks])
    valid = np.zeros(len(grid), dtype=bool)
    events = {}
    step, remainder = divmod(cfg["fs"], window["sample_rate_hz"])
    if remainder or not step:
        raise ValueError("Invalid sample clock ratio")
    for trial in _trials(unit):
        first, mask = trial_mask(trial, cfg["fs"], window)
        hits = np.flatnonzero(mask)
        if not hits.size:
            continue
        # trial_mask uses exclusive bin ends; the decoder uses sample times.
        start, stop = first + hits[0] + 1, first + hits[-1] + 2
        stop = min(stop, (trial["end_idx"] + step - 1) // step)
        lo, hi = np.searchsorted(grid, [start, stop])
        if lo == hi:
            continue
        left, right = np.searchsorted(grid, [first, (trial["end_idx"] + step - 1) // step])
        valid[left:right] = True
        events[unit.recording, trial["start_idx"]] = (start, stop, trial["gesture"])
    prepared = []
    offset = 0
    for block, indices in blocks:
        rows, targets = continuous_targets(
            indices, events.values(), valid[offset:offset + len(indices)], cfg["num_classes"])
        prepared.append((block, indices, rows, targets))
        offset += len(indices)
    return prepared, events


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


def _sample_prompts(prompts, pairs, mapping, rng):
    """Cap eligible occurrences independently within each gesture of one file."""
    limit = neural_settings()["loss"]["max_examples_per_gesture_per_recording"]
    groups = {name: [] for name in mapping}
    seen = set()
    for index, end in pairs:
        if index in seen or not 0 <= index < len(prompts):
            raise ValueError("Repeated or invalid prompt row")
        seen.add(index)
        name = prompts.iloc[index]["name"]
        if name not in groups:
            raise ValueError("Unmapped Meta gesture")
        groups[name].append((index, end))
    selected = []
    for rows in groups.values():
        rows.sort()
        if len(rows) > limit:
            rows = [rows[i] for i in sorted(rng.choice(len(rows), limit, replace=False))]
        selected.extend(rows)
    return sorted(selected)


def native_reference(selection, *, seed):
    """Explicit trusted Meta paths -> (prompt row, exclusive sample endpoint) pairs.

    Supply eligible candidates and the study seed. Only complete contexts
    inside a single training interval are eligible.
    """
    if seed is None:
        raise ValueError("Declare the study seed before reference sampling")
    rng = np.random.default_rng(seed)
    window, _ = window_settings()
    hz = window["sample_rate_hz"]
    width = _samples(window["context_ms"], hz)
    channels = neural_settings()["adapter_architecture"]["output_channels"]
    mapping = {row["meta"]: i for i, row in enumerate(gesture_mapping())}
    x, y, seen = [], [], set()
    manifests = {}
    files = {path.resolve(): pairs for path, pairs in selection.items()}
    if len(files) != len(selection):
        raise ValueError("Repeated Meta recording")
    for path, pairs in sorted(files.items()):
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
            for index, end in _sample_prompts(prompts, pairs, mapping, rng):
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
