import os
import tempfile
import unittest
from unittest.mock import patch

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
from src.tools import goodchannels as gc
from src.tools.study import recording_registry


class GoodChannelsTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.enterContext(patch.dict(os.environ, UTAH_DATA_ROOT=root.name))
        self.dataset, entry = next(iter(recording_registry().items()))
        self.session = entry["session_ids"][0]
        folder, block, self.tensor = gc.recording_paths(self.dataset, self.session)
        folder.mkdir(parents=True)
        self.emg = folder / f"{block}_ns5_aligned.h5"
        with h5py.File(folder / f"{block}_kdf.h5", "w") as h:
            h["trainNIPtime"] = [0, 3000, 9000, 12000, 15999]
            kin = np.zeros((5, 5))
            kin[0, 0] = kin[2, 4] = 1
            h["trainKin"] = kin
        x = np.zeros((16000, 32))
        x[500:2200] = np.random.default_rng(7).normal(size=(1700, 32))
        x[:, 0] = 0
        with h5py.File(self.emg, "w") as h:
            h["data"] = x.T
            h.attrs["Fs"] = 30000

    def test_right_hand_output_order(self):
        from src.tools.study import meta_output_ids

        outputs = meta_output_ids()
        self.assertEqual(outputs, [7, 6, 8, 5, 4])
        self.assertEqual(set(outputs), set(range(4, 9)))

    def test_labels(self):
        trials = gc.label_session(self.dataset, self.session)
        self.assertEqual([t["gesture"] for t in trials], [0, 4])
        self.assertEqual(trials[0]["ns5_vector"].shape, (9000, 14))
        self.assertFalse(trials[0]["ns5_vector"][:, 0].any())
        self.assertTrue(trials[0]["trainKin"][:, 0].any())
        self.assertFalse(trials[1]["trainKin"].any())
        self.assertEqual(gc.summarize(trials)["thumb press"], {"prompts": 1, "detected": 0})
        self.assertFalse(self.tensor.exists())
        gc.plot_alignment(trials, 0).canvas.draw()

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            gc.recording_paths(self.dataset, "unknown")
        with h5py.File(self.emg, "r+") as h:
            h.attrs["Fs"] = 1000
        with self.assertRaisesRegex(ValueError, "sampling"):
            gc.label_session(self.dataset, self.session)
