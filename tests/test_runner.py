import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from src.analysis import run
from src.tools.evaluation import Unit, peak_predictions
from src.tools.results import plot_report, report_path, save_report
from src.tools.study import CONFIG, _read_config
from src.tools.folds import generate_assignments


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.dict(os.environ, UTAH_RESULTS_ROOT=tmp.name))
        registry = {p: {"participant_id": p, "session_ids": list("1234")} for p in "ABC"}
        self.units = {f"{p}_{s}": Unit(p, f"{p}_{s}", 0, 100)
                      for p in registry for s in registry[p]["session_ids"]}
        self.protocol = dict(recording_to_participant=registry, seed=7, data_version="synthetic",
                             gesture_mapping=["a", "b"], exclusions=[],
                             metrics=dict(unit="trial", within_trial="peak_score", aggregation="unweighted_fold_mean_and_sample_sd"),
                             splits=_read_config()["protocol"]["splits"])
        self.protocol["splits"]["assignments"] = generate_assignments(self.protocol, self.units)
        self.enterContext(patch.object(run, "load_protocol", return_value=self.protocol))
        self.enterContext(patch.object(run.subprocess, "check_output", side_effect=[b"", "synthetic"]))

    def test_no_validation_from_test(self):
        self.protocol["splits"]["validation"]["source"] = "test"
        with self.assertRaisesRegex(ValueError, "training portion"):
            run.checked_plan(self.protocol, self.units)

    def test_saved_session_plan(self):
        from src.tools.folds import aliases
        protocol = _read_config()["protocol"]
        owners, codes = aliases(protocol)
        units = {f"{d}_{s}": Unit(entry["participant_id"], f"{d}_{s}", 0, 100)
                 for d, entry in protocol["recording_to_participant"].items()
                 for s in entry["session_ids"] if codes[f"{d}_{s}"] not in {"P02S01", "P02S02"}}
        plan = run.checked_plan(protocol, units)
        self.assertEqual(len(units), 37)
        self.assertEqual([fold["target"] for _, _, fold, _ in plan], ["P04", "P06", "P01"]*3)
        for design, _, fold, parts in plan:
            target = fold["target"]
            own = {u for u in units.values() if owners[u.participant] == target}
            val = set(parts["validation"])
            test = set(parts["test"])
            if design == "E01":
                self.assertEqual(test, own)
                self.assertEqual(len({u.participant for u in val}), 1)
            else:
                self.assertTrue(val < own)
                self.assertEqual(len(val), 1)
                self.assertEqual(len(test), len(own)//2 if design == "E02" else 1)

    def test_validation_membership_and_reproducibility(self):
        self.assertEqual(generate_assignments(self.protocol, reversed(self.units)),
                         self.protocol["splits"]["assignments"])
        for design, _, fold, parts in run.checked_plan(self.protocol, self.units):
            fit, val, test = (set(parts[k]) for k in ("train", "validation", "test"))
            self.assertFalse(fit & val or val & test or fit & test)
            target = next(iter(test)).participant
            if design == "E01":
                owner = next(iter(val)).participant
                self.assertNotEqual(owner, target)
                self.assertEqual(val, {u for u in self.units.values() if u.participant == owner})
            else:
                self.assertEqual(len(val), 1)
                self.assertEqual(next(iter(val)).participant, target)
            self.assertNotIn("_", fold["target"])
        self.units.pop("A_1")
        with self.assertRaises(ValueError):
            run.checked_plan(self.protocol, self.units)

    def test_peak_checks(self):
        examples = {"trial": {20: None, 10: None}}
        tied = {20: [2, -1], 10: [-1, 2]}
        self.assertEqual(peak_predictions(examples, {"trial": tied}, 2), {"trial": 1})
        for bad in ({10: [0, 1]}, {**tied, 10: [0, float("nan")]}, {**tied, 10: [1]}):
            with self.assertRaises(ValueError):
                peak_predictions(examples, {"trial": bad}, 2)

    def test_end_to_end(self):
        def prepare(parts, protocol):
            inputs = {u.recording: {10: 1, 20: 2, 30: 3} for u in parts["test"]}
            return parts["train"], parts["validation"], inputs, dict.fromkeys(inputs, 1)

        def fake_model(value):
            return lambda fit, val, protocol: lambda inputs: {
                k: {10: [.6, .1], 20: [.2, value], 30: [.7, .1]} for k in inputs}

        path = run.run("fixture", self.units, prepare, fake_model(1), fake_model(0))
        report = json.loads(path.read_text())
        self.assertEqual(len(report["folds"]), 9)
        self.assertEqual(report["summary"]["E01"]["neural_accuracy"]["mean"], 1)
        self.assertEqual(report["summary"]["E03"]["baseline_accuracy"]["mean"], 0)
        self.assertEqual([r["n"] for r in report["folds"]], [4]*3 + [2]*3 + [1]*3)
        fig = plot_report(report)
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        self.assertEqual(len(fig.axes), 3)
        with self.assertRaises(FileExistsError):
            save_report("fixture", report)
        report["folds"].pop()
        with self.assertRaises(ValueError):
            plot_report(report)

    def test_paired_backends(self):
        import numpy as np
        from torch import nn
        from src.tools.study import _read_config

        protocol = _read_config()["protocol"]
        protocol.update({k: self.protocol[k] for k in ("seed", "data_version", "exclusions",
                         "recording_to_participant", "splits")})
        protocol["methods"]["baseline"]["C"] = 1.
        protocol["methods"]["neural"]["optimization"].update(batch_size=5, epochs=1)
        self.protocol.update(protocol)
        rng = np.random.default_rng(7)
        labels = np.arange(5)
        reference = (rng.normal(size=(5, 16, 2000)).astype("f"), labels)

        def prepare(parts, protocol):
            x = rng.normal(size=(5, 14, 2000)).astype("f")
            test = {u.recording: {100: rng.normal(size=(14, 2000)).astype("f")}
                    for u in parts["test"]}
            return (x, labels), None, test, dict.fromkeys(test, 0)

        def fresh_decoder(path):
            net = nn.Sequential(nn.Conv1d(16, 9, 21, stride=10))
            net.stride, net.left_context = 10, 20
            return net

        with patch("src.tools.backends.load_decoder", side_effect=fresh_decoder) as loader:
            path = run.run_paired("paired", self.units, prepare, checkpoint=None,
                                  reference=reference, device="cpu")
        report = json.loads(path.read_text())
        self.assertEqual(report["baseline_name"], "LinearSVC")
        rows = report["folds"]
        self.assertEqual(loader.call_count, 9)
        self.assertEqual([row["n"] for row in rows], [4]*3 + [2]*3 + [1]*3)

    def test_last_fold_checked_before_first_model(self):
        self.protocol["splits"]["assignments"]["E03"][-1]["test"] = ["A_1"]
        prepare = Mock()
        with self.assertRaises(ValueError):
            run.run("fixture", self.units, prepare, Mock(), Mock())
        prepare.assert_not_called()
        self.assertFalse(report_path("fixture").exists())

    def test_external_paths(self):
        with self.assertRaises(ValueError):
            report_path("../escape")
        with patch.dict(os.environ, UTAH_RESULTS_ROOT=str(CONFIG.parent)):
            with self.assertRaises(ValueError):
                report_path("fixture")
