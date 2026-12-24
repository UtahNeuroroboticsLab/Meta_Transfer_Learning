"""Shared post-split EMG contexts and the matched linear SVM representation."""
import numpy as np


def _samples(ms, hz):
    count, remainder = divmod(ms * hz, 1000)
    if remainder or count <= 0:
        raise ValueError("Durations must span positive whole samples")
    return int(count)


def trial_windows(signal, mask, start, settings):
    """Yield (exclusive recording endpoint, channels x time) for one trial.

    Signal and the boolean mask for one gesture must share the configured
    sample clock. The caller supplies the selected label source, not peaks.
    """
    signal, mask = np.asarray(signal), np.asarray(mask)
    if signal.ndim != 2 or mask.shape != (len(signal),) or mask.dtype != np.bool_:
        raise ValueError("Expected samples x channels and a matching boolean mask")
    if not isinstance(start, (int, np.integer)) or start < 0 or not np.isfinite(signal).all():
        raise ValueError("Invalid trial origin or nonfinite signal")
    if (settings["grid_origin"] != "recording_start" or
            settings["padding"] != "left_zero_at_trial_start"):
        raise ValueError("Unsupported grid or padding")
    hz = settings["sample_rate_hz"]
    width = _samples(settings["context_ms"], hz)
    stride = _samples(settings["stride_ms"], hz)
    tail = _samples(settings["label_duration_ms"], hz)
    if tail > width:
        raise ValueError("Label interval exceeds input context")
    first = tail + (-(start + tail) % stride)
    for end in range(first, len(signal) + 1, stride):
        if mask[end - tail:end].all():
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
