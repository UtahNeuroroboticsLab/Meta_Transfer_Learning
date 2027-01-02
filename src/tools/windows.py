"""Shared post-split EMG contexts and the matched LinearSVC representation."""
import numpy as np


def _samples(ms, hz):
    count, remainder = divmod(ms * hz, 1000)
    if remainder or count <= 0:
        raise ValueError("Durations must span positive whole samples")
    return int(count)


def continuous_blocks(signal, settings, *, partition_start):
    """One contiguous partition, no event information. Return absolute sample
    indices (inclusive) for Meta's unshifted outputs. Keep the final block
    unpadded if it can produce at least one decoder output.
    """
    cfg = settings["continuous"]
    if cfg["tail_policy"] != "keep_unpadded_if_decodable":
        raise ValueError("Unsupported continuous tail policy")
    hz = settings["sample_rate_hz"]
    size = _samples(cfg["sequence_ms"], hz)
    stride = _samples(settings["stride_ms"], hz)
    kernel = cfg["decoder_kernel_samples"]
    signal = np.asarray(signal)
    if (signal.ndim != 2 or not signal.size or not np.isfinite(signal).all()
            or not isinstance(partition_start, (int, np.integer)) or partition_start < 0
            or not 0 < kernel <= size or size % stride):
        raise ValueError("Invalid continuous partition or decoder grid")
    for start in range(0, len(signal) - kernel + 1, size):
        block = signal[start:start + size]
        indices = partition_start + start + np.arange(kernel - 1, len(block), stride)
        yield block.T, indices


def continuous_targets(indices, pulses, valid, classes):
    """Map absolute [start, stop) pulses to the grid, separately from inference.

    The caller must distinguish verified background from unknown labels.
    Return only supervised rows and their indices into the model output.
    """
    indices, valid = np.asarray(indices), np.asarray(valid)
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or
            np.any(indices[1:] <= indices[:-1]) or valid.shape != indices.shape
            or valid.dtype != np.bool_ or classes < 1):
        raise ValueError("Invalid output grid or supervision mask")
    rows = np.flatnonzero(valid)
    targets = np.zeros((classes, len(rows)), dtype=np.float32)
    times = indices[rows]
    for start, stop, gesture in pulses:
        if not 0 <= start < stop or not 0 <= gesture < classes:
            raise ValueError("Invalid gesture pulse")
        lo, hi = np.searchsorted(times, [start, stop])
        targets[gesture, lo:hi] = 1
    return rows, targets


def trial_mask(trial, source_hz, settings):
    """Mask each complete EMG bin by its exclusive endpoint on the native clock."""
    if settings["class_source"] != "gesture":
        raise ValueError("Expected the KDF prompt gesture as class target")
    key = settings["timing_source"]
    if key != "trainKin":
        raise ValueError("Unknown label source")
    step, remainder = divmod(source_hz, settings["sample_rate_hz"])
    if remainder or step < 1:
        raise ValueError("Expected an integer label-to-EMG clock ratio")
    start, stop = trial["start_idx"], trial["end_idx"]
    labels = np.asarray(trial[key])
    gesture = trial["gesture"]
    if (start < 0 or stop <= start or labels.ndim != 2 or
            len(labels) != stop - start or not isinstance(gesture, (int, np.integer)) or
            not 0 <= gesture < labels.shape[1]):
        raise ValueError("Invalid trial bounds or gesture column")
    first = (start + step - 1) // step
    bins = max(0, stop // step - first)
    active = np.flatnonzero(labels[:, gesture] > 0.5)
    if not active.size or active[0] == 0:
        # Missing burst or potentially clipped pre-padding: onset is unknown.
        return first, np.zeros(bins, dtype=bool)
    if active[-1] - active[0] + 1 != active.size:
        raise ValueError("Expected a single GoodChannels burst")
    pad = _samples(trial["auto_label_metadata"]["pre_pad_ms"], source_hz)
    onset = start + active[0] + pad
    lo, hi = (_samples(ms, source_hz) for ms in settings["pulse_window_ms"])
    if hi <= lo:
        raise ValueError("Invalid pulse interval")
    endpoints = (first + np.arange(1, bins + 1)) * step
    return first, (endpoints >= onset + lo) & (endpoints < onset + hi)


def scoring_windows(signal, trial, source_hz, settings, *, partition_start):
    """Score a wider interval around the rising edge, not just training positives."""
    first, pulse = trial_mask(trial, source_hz, settings)
    hz = settings["sample_rate_hz"]
    stride = _samples(settings["stride_ms"], hz)
    endpoints = first + np.arange(1, len(pulse) + 1)
    hits = endpoints[pulse & (endpoints % stride == 0)]
    if not len(hits):
        return
    # Meta indexes diff(target) at the step BEFORE the first positive.
    transition = hits[0] - stride
    lo, hi = settings["score_from_transition_ms"]
    begin = transition - _samples(-lo, hz)
    stop = transition + _samples(hi, hz)
    mask = (endpoints >= begin) & (endpoints < stop)
    yield from _contexts(signal, first, mask, settings, partition_start)


def labeled_windows(signal, trial, source_hz, settings, *, partition_start):
    """Use a contiguous, independently preprocessed portion of ONE recording.

    The caller splits before preprocessing. Supply the entire uninterrupted
    partition containing this trial; partition_start is its absolute origin
    on the resampled clock. Never stitch recordings, gaps or partitions.
    """
    first, mask = trial_mask(trial, source_hz, settings)
    for end, context in _contexts(signal, first, mask, settings, partition_start):
        yield end, context, int(trial["gesture"])


def _contexts(signal, first, mask, settings, partition_start):
    if not isinstance(partition_start, (int, np.integer)) or partition_start < 0:
        raise ValueError("Invalid partition origin")
    offset = first - int(partition_start)
    if offset < 0 or offset + len(mask) > len(signal):
        raise ValueError("Trial crosses partition boundary")
    # Include only useful history. Prefix samples supply context, not targets.
    width = _samples(settings["context_ms"], settings["sample_rate_hz"])
    left = max(0, offset - width)
    segment = signal[left:offset + len(mask)]
    eligible = np.pad(mask, (offset - left, 0))
    yield from trial_windows(segment, eligible, partition_start + left, settings)


def trial_windows(signal, mask, start, settings):
    """Yield (exclusive recording endpoint, channels x time) for one contiguous segment.

    Signal and the boolean mask for one gesture must share the configured
    sample clock. The caller supplies the selected label source, not peaks.
    """
    signal, mask = np.asarray(signal), np.asarray(mask)
    if signal.ndim != 2 or mask.shape != (len(signal),) or mask.dtype != np.bool_:
        raise ValueError("Expected samples x channels and a matching boolean mask")
    if not isinstance(start, (int, np.integer)) or start < 0 or not np.isfinite(signal).all():
        raise ValueError("Invalid trial origin or nonfinite signal")
    if (settings["grid_origin"] != "recording_start" or
            settings["padding"] != "left_zero_at_partition_start"):
        raise ValueError("Unsupported grid or padding")
    hz = settings["sample_rate_hz"]
    width = _samples(settings["context_ms"], hz)
    stride = _samples(settings["stride_ms"], hz)
    first = 1 + (-(start + 1) % stride)
    for end in range(first, len(signal) + 1, stride):
        if mask[end - 1]:
            available = signal[max(0, end - width):end]
            context = np.zeros((signal.shape[1], width), dtype=np.float32)
            context[:, -len(available):] = available.T
            yield start + end, context


def svm_features(contexts, window, features):
    """Batch x channels x time -> batch x (chunk, feature, channel)."""
    x = np.asarray(contexts, dtype=np.float32)
    hz = window["sample_rate_hz"]
    chunk = _samples(features["chunk_ms"], hz)
    width = _samples(window["context_ms"], hz)
    if x.ndim != 3 or x.shape[-1] != width or width % chunk or chunk < 3:
        raise ValueError("Expected complete contexts divisible into feature chunks")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite EMG")
    result = []
    for z in np.split(x, width // chunk, axis=-1):
        dz = np.diff(z, axis=-1)
        values = {
            "mav": np.abs(z).mean(-1),
            "rms": np.sqrt((z * z).mean(-1)),
            "mean_absolute_difference": np.abs(dz).mean(-1),
            "zero_crossing_rate": (z[..., :-1] * z[..., 1:] < 0).mean(-1),
            "slope_sign_change_rate": (dz[..., :-1] * dz[..., 1:] < 0).mean(-1),
        }
        result.extend(values[key] for key in features["order"])
    return np.concatenate(result, axis=1).astype(np.float64)


def fit_feature_scaler(fit_rows, features):
    """Fit once per fold; apply (rows - mean) / scale unchanged to all splits."""
    if features["standardization"] != "fit_partition_population_zscore":
        raise ValueError("Unsupported feature standardization")
    rows = np.asarray(fit_rows, dtype=np.float64)
    if rows.ndim != 2 or not rows.size or not np.isfinite(rows).all():
        raise ValueError("Expected a nonempty finite fit matrix")
    sd = rows.std(axis=0)
    return rows.mean(axis=0), np.where(sd < features["sd_floor"], 1.0, sd)
