"""Offline shared model inputs, independent of GoodChannels trial tensors."""
import h5py
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .study import model_signal_settings


def model_partition(path, start, stop):
    """Read only [start, stop) native samples. Return microvolts (samples x channels), origin."""
    cfg = model_signal_settings()
    if (cfg["source"], cfg["resampling"], cfg["filter_phase"]) != (
            "aligned_ns5", "polyphase", "offline_zero_phase"):
        raise ValueError("Unsupported model signal preparation")
    units = cfg["units"]
    if (units["source"], units["model"], cfg["normalization"]) != (
            "int16_counts", "microvolts", "none"):
        raise ValueError("Unsupported Utah signal units or normalization")
    counts, uv = units["positive_full_scale_counts"], units["positive_full_scale_uv"]
    if not (0 < counts <= np.iinfo(np.int16).max and np.isfinite(uv) and uv > 0):
        raise ValueError("Invalid symmetric NS5 calibration")
    uv_per_count = uv / counts
    fs, target = cfg["fs"], cfg["sample_rate_hz"]
    step, remainder = divmod(fs, target)
    if remainder or step < 1:
        raise ValueError("Expected integer downsampling ratio")
    if not all(isinstance(i, (int, np.integer)) for i in (start, stop)):
        raise ValueError("Expected integer sample bounds")
    first = (start + step - 1) // step
    last = stop // step
    with h5py.File(path, "r") as recording:
        data = recording["data"]
        if data.dtype.kind != "i" or data.dtype.itemsize != 2:
            raise ValueError("Expected unscaled int16 NS5 counts")
        if np.asarray(recording.attrs["Fs"]).item() != fs:
            raise ValueError("Unexpected recording rate")
        if data.ndim != 2 or data.shape.count(cfg["input_channels"]) != 1:
            raise ValueError("Expected unambiguous raw acquisition channels")
        time_axis = 1 - data.shape.index(cfg["input_channels"])
        if start < 0 or stop > data.shape[time_axis] or first >= last:
            raise ValueError("Invalid recording partition")
        span = slice(first * step, last * step)
        raw = data[span, :] if time_axis == 0 else data[:, span].T

    raw = raw[:, cfg["retained_channels"]]
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite EMG")
    order = cfg["filter_order"]
    notch = butter(order, cfg["notch_hz"], btype="bandstop", fs=fs, output="sos")
    high = butter(order, cfg["highpass_hz"], btype="highpass", fs=target, output="sos")
    result = np.empty((last - first, raw.shape[1]), dtype=np.float32)
    for channel, samples in enumerate(raw.T):
        filtered = sosfiltfilt(notch, samples.astype(np.float64))
        reduced = resample_poly(filtered, 1, step)
        result[:, channel] = sosfiltfilt(high, reduced) * uv_per_count
    return result, first
