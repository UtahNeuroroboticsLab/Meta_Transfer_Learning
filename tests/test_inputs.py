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
    def test_uncertain_trials_keep_signal_but_not_supervision(self):
        window, _ = inputs.window_settings()
        signal = np.ones((32000, 14), dtype=np.float32)
        unit = Unit("p", "session", 0, 480000)

        def trial(start, stop, burst):
            labels = np.zeros((stop-start, 5), dtype=np.uint8)
            if burst is not None:
                labels[burst:burst+300, 2] = 1
            return dict(start_idx=start, end_idx=stop, trainKin=labels, gesture=2,
                        auto_label_metadata={"pre_pad_ms": 40})

        trials = [trial(0, 225000, 1500), trial(225000, 255000, None),
                  trial(255000, 270000, 0), trial(270000, 465000, 1500)]
        with (patch.object(inputs, "_paths", return_value=("fake", "", "")),
              patch.object(inputs.h5py, "File"),
              patch.object(inputs, "_length", return_value=unit.stop),
              patch.object(inputs, "model_partition", return_value=(signal, 0)),
              patch.object(inputs, "_trials", return_value=trials)):
            blocks, events = inputs.continuous_session(unit, window)
            self.assertEqual(set(events), {("session", 0), ("session", 270000)})
            # One 7.980–8.020 s pulse, with available labels on both sides.
            crossing = trial(225000, 255000, 10800)
            with patch.object(inputs, "_trials", return_value=[crossing]):
                split, truth = inputs.continuous_session(unit, window)
            self.assertEqual(truth, {("session", 225000): (15960, 16040, 2)})
            self.assertEqual([y[2].sum() for _, _, _, y in split], [4, 2])
        np.testing.assert_array_equal(np.concatenate([b.T for b, *_ in blocks]), signal)
        for block, times, rows, targets in blocks:
            known = (times < 15000) | ((times >= 18000) & (times < 31000))
            np.testing.assert_array_equal(rows, np.flatnonzero(known))
            self.assertEqual(targets.shape, (5, len(rows)))
            self.assertEqual(targets[2].sum(), 8)
            self.assertEqual(targets.sum(), 8)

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
