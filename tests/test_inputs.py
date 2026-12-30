import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

from src.tools import inputs
from src.tools.evaluation import Unit


class InputTests(unittest.TestCase):
    def test_reference_cap_per_gesture(self):
        prompts = pd.DataFrame({"name": ["a"] * 40 + ["b"] * 3})
        pairs = [(i, i + 1) for i in range(len(prompts))]

        def sample(rows):
            return list(inputs._sample_prompts(prompts, rows, ["a", "b"], np.random.default_rng(7)))

        chosen = sample(pairs)
        self.assertEqual(chosen, sample(reversed(pairs)))
        self.assertEqual(len(chosen), 28)
        self.assertEqual(len(set(chosen)), 28)
        self.assertEqual(chosen[-3:], pairs[-3:])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            sample(pairs + [(0, 99)])

    def test_native_clock_and_order(self):
        names = [r["meta"] for r in inputs.gesture_mapping()][::-1]
        window, _ = inputs.window_settings()
        hz = window["sample_rate_hz"]
        width = inputs._samples(window["context_ms"], hz)
        channels = inputs.neural_settings()["adapter_architecture"]["output_channels"]
        data = np.zeros(width * len(names), dtype=[("time", "f8"), ("emg", "f4", (channels,))])
        data["time"] = np.arange(len(data)) / hz
        data["time"][1] += 0.1 / hz
        data["emg"][:, 0] = 3
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.h5"
            pd.DataFrame({"name": names, "time": data["time"][::width]}).to_hdf(path, key="prompts")
            with h5py.File(path, "a") as f:
                f.create_dataset("data", data=data).attrs["task"] = "discrete_gestures"
            selection = {path: [(i, (i+1)*width) for i in range(len(names))]}
            manifest = path.parent / "discrete_gestures_corpus.csv"
            header = "dataset,split,start,end\n"
            for split in ("val", "test"):
                manifest.write_text(header + f"native.h5,{split},0,10\n")
                with self.assertRaisesRegex(ValueError, "training split"):
                    inputs.native_reference(selection, seed=7)
            manifest.write_text(header + "native.h5,train,0,0.5\nnative.h5,train,0.5,10\n")
            with self.assertRaisesRegex(ValueError, "boundary"):
                inputs.native_reference(selection, seed=7)
            manifest.write_text(header + "native.h5,train,0,10\n")
            x, y = inputs.native_reference(selection, seed=7)
            np.testing.assert_array_equal(y, np.arange(len(names))[::-1])
            self.assertTrue((x[:, 0] == 3).all())
            data["time"][2:] += 1 / hz
            with h5py.File(path, "a") as f:
                f["data"][:] = data
            with self.assertRaisesRegex(ValueError, "clock"):
                inputs.native_reference(selection, seed=7)

    def test_session_gate_and_paired_inputs(self):
        parts = {k: [Unit("p", k, 0, 100)] for k in ("train", "validation", "test")}
        protocol = {"splits": {"half_split_unit": None}, "windowing": {}}
        with self.assertRaisesRegex(ValueError, "session split"):
            inputs.prepare_sessions(parts, protocol)
        protocol["splits"]["half_split_unit"] = "session"

        def rows(unit, window, *, scoring):
            self.assertEqual(scoring, unit.recording == "test")
            yield (unit.recording, 0), {1: np.ones((2, 3)), 2: np.zeros((2, 3))}, 1

        with patch.object(inputs, "session_examples", rows):
            fit, val, examples, truth = inputs.prepare_sessions(parts, protocol)
        for x, y in (fit, val):
            self.assertEqual(x.shape, (2, 2, 3))
            np.testing.assert_array_equal(y, [1, 1])
        self.assertEqual(truth, {("test", 0): 1})
        self.assertEqual(examples.keys(), truth.keys())
        self.assertEqual(set(examples["test", 0]), {1, 2})
