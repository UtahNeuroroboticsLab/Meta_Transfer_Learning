import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from src.tools.preprocessing import model_partition
from src.tools.study import model_signal_settings


class ModelSignalTests(unittest.TestCase):
    def test_reject_already_scaled_input(self):
        cfg = model_signal_settings()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scaled.h5"
            with h5py.File(path, "w") as f:
                f.attrs["Fs"] = cfg["fs"]
                f["data"] = np.zeros((3000, cfg["input_channels"]), np.float32)
            with self.assertRaisesRegex(ValueError, "unscaled int16"):
                model_partition(path, 0, 3000)

    def test_filters_and_partition_isolation(self):
        cfg = model_signal_settings()
        fs, hz = cfg["fs"], cfg["sample_rate_hz"]
        n = 4 * fs
        raw = np.zeros((n + 2 * fs, cfg["input_channels"]), dtype=np.int16)
        t = np.arange(n) / fs
        for i, freq in enumerate((60, 10, 1500, 150, 40)):
            raw[fs:-fs, i] = np.rint(1000 * np.sin(2 * np.pi * freq * t))
        raw[:, [10, 12]] = raw[:, 3:4]
        raw[:, 11] = raw[:, 3]
        raw[:, 13] = raw[:, 4]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.h5"
            for transpose in (False, True):
                with h5py.File(path, "w") as f:
                    f.attrs["Fs"] = fs
                    f["data"] = raw.T if transpose else raw
                signal, start = model_partition(path, fs - 1, fs + n + 1)
                self.assertEqual(start, hz)
                self.assertEqual(signal.shape, (4 * hz, 14))
                np.testing.assert_array_equal(signal[:, 10:12], signal[:, 3:5])
                self.assertFalse(signal[:, 12:].any())
                rms = np.std(signal[hz:-hz], axis=0)
                # Check filter response in count-equivalent units after calibration.
                rms /= 8191 / 32767
                self.assertTrue((rms[:3] < 35).all(), rms)
                self.assertAlmostEqual(rms[3], 707, delta=10)
                # A single zero-phase high-pass halves amplitude at cutoff.
                self.assertAlmostEqual(rms[4], 354, delta=10)
                if transpose:
                    np.testing.assert_array_equal(signal, reference)
                else:
                    reference = signal
                    raw[:fs] = 30000
                    raw[-fs:] = -30000
            with h5py.File(path, "r+") as f:
                f.attrs["Fs"] = hz
            with self.assertRaisesRegex(ValueError, "rate"):
                model_partition(path, fs, fs + n)
