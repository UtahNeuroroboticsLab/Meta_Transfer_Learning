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
from src.tools.evaluation import Unit
from src.tools.results import plot_report, report_path, save_report
from src.tools.study import CONFIG


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.dict(os.environ, UTAH_RESULTS_ROOT=tmp.name))
        registry = {p: {"participant_id": p, "session_ids": list("1234")} for p in "ABC"}
        self.units = {f"{p}_{s}": Unit(p, f"{p}_{s}", 0, 100)
                      for p in registry for s in registry[p]["session_ids"]}
        assignments = {k: [] for k in ("E01", "E02", "E03")}
        for p in registry:
            own = [i for i in self.units if i.startswith(p)]
            others = [i for i in self.units if i not in own]
            for key, dev, test in (("E01", others, own), ("E02", others + own[:2], own[2:]),
                                   ("E03", own[:-1], own[-1:])):
                assignments[key].append(dict(target=p, train=dev[1:], validation=dev[:1], test=test))
        self.protocol = dict(recording_to_participant=registry, seed=7, data_version="synthetic",
                             exclusions=[], metrics=dict(unit="trial", aggregation="unweighted_fold_mean_and_sample_sd"),
                             splits=dict(folds_per_experiment=3, half_split_unit="session",
                                         assignments=assignments, odd_extra="test"))
        self.enterContext(patch.object(run, "load_protocol", return_value=self.protocol))
        self.enterContext(patch.object(run.subprocess, "check_output", side_effect=[b"", "synthetic"]))

    def test_end_to_end(self):
        def prepare(parts, protocol):
            inputs = {u.recording: 1 for u in parts["test"]}
            return parts["train"], parts["validation"], inputs, inputs.copy()

        def fake_model(value):
            return lambda fit, val, protocol: lambda inputs: dict.fromkeys(inputs, value)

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
