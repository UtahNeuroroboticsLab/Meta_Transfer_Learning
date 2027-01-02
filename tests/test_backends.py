import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.tools import backends
from src.tools.alignment import alignment_features
from src.tools.checkpoint import load_decoder
from src.tools.neural import FrozenMetaWithAdapter
from src.tools.study import _read_config


def decoder():
    net = nn.Conv1d(16, 9, 21, stride=10)
    wrapper = nn.Sequential(net)
    wrapper.stride, wrapper.left_context = 10, 20
    return wrapper


class BackendTests(unittest.TestCase):
    def test_last_sample(self):
        model = FrozenMetaWithAdapter(decoder())
        logits, z = model(torch.randn(1, 14, 2000))
        expected = model.meta_model(z[..., -21:])[:, [7, 6, 8, 5, 4], 0]
        torch.testing.assert_close(logits[..., -1], expected, atol=1e-6, rtol=1e-5)

    def test_bad_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.ckpt"
            path.write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                load_decoder(path)

    def test_features(self):
        x = torch.zeros(1, 16, 2000)
        x[0, 0, :500] = 2
        x.requires_grad_()
        f = alignment_features(x, 1., protocol=_read_config()["protocol"])
        self.assertEqual(f.shape, (1, 64, 15))
        self.assertEqual(f[0, 0, :6].tolist(), [2, -6, 0, 0, 0, 0])
        self.assertEqual(f[0, 1, 0], 0)
        torch.testing.assert_close(f[..., 6:].sum(-1), torch.ones(1, 64))
        f.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_linear_svc_matches_library(self):
        protocol = _read_config()["protocol"]
        protocol["seed"] = 7
        cfg = protocol["methods"]["baseline"]
        rng = np.random.default_rng(7)
        x = rng.normal(size=(20, 14, 2000))
        y = np.arange(20) % 5
        with self.assertRaisesRegex(ValueError, "positive"):
            cfg["C"] = None
            backends.baseline((x, y), None, protocol)
        cfg["C"] = 0.2
        predict = backends.baseline((x, y), None, protocol)
        test = rng.normal(size=(3, 14, 2000))
        def rows(batch):
            return backends.svm_features(batch, protocol["windowing"], cfg["features"])

        scaler = StandardScaler().fit(rows(x))
        model = LinearSVC(C=0.2, dual=False, random_state=7)
        model.fit(scaler.transform(rows(x)), y)
        expected = model.decision_function(scaler.transform(rows(test)))
        actual = predict({"trial": dict(enumerate(test))})["trial"]
        np.testing.assert_allclose(np.stack(list(actual.values())), expected, atol=1e-8)

    def test_synthetic_callbacks(self):
        protocol = _read_config()["protocol"]
        protocol["seed"] = 42
        protocol["methods"]["baseline"]["C"] = 1.
        protocol["methods"]["neural"]["optimization"].update(batch_size=5, epochs=1)
        rng = np.random.default_rng(42)
        labels = np.arange(5)
        x = rng.normal(size=(5, 14, 2000)).astype("f")
        ref = rng.normal(size=(5, 16, 2000)).astype("f")
        examples = {"trial": {10: x[0], 20: x[1]}}
        net = decoder()
        before = net[0].weight.detach().clone()
        with patch.object(backends, "load_decoder", return_value=net):
            predict = backends.neural((x, labels), None, protocol, checkpoint=None,
                                      reference=(ref, labels), device="cpu")
        torch.testing.assert_close(net[0].weight, before)
        for fn in (predict, backends.baseline((x, labels), None, protocol)):
            scores = fn(examples)["trial"]
            self.assertEqual(set(scores), {10, 20})
            self.assertEqual(scores[10].shape, (5,))
            self.assertTrue(np.isfinite(scores[10]).all())

    def test_continuous_paired_scores(self):
        protocol = _read_config()["protocol"]
        protocol["seed"] = 7
        protocol["methods"]["baseline"]["C"] = 0.01
        protocol["methods"]["neural"]["optimization"].update(batch_size=2, epochs=1)
        window = protocol["windowing"]
        rng = np.random.default_rng(7)
        signal = rng.normal(size=(14, 3000)).astype("f")
        ends = backends._ends(signal, window)
        rows = np.arange(1, len(ends), 2)
        y = np.zeros((5, len(rows)), dtype="f")
        for i in range(5):
            y[i, 105+i*7:109+i*7] = 1
        tail = signal[:, :21]
        blocks = [(signal, ends-1, rows, y),
                  (tail, np.array([3020]), np.array([0]), np.zeros((5, 1))),
                  (tail, np.array([4020]), np.array([], dtype=int), np.zeros((5, 0)))]
        reference = (rng.normal(size=(5, 16, 2000)).astype("f"), np.arange(5))
        frozen = decoder()
        with patch.object(backends, "load_decoder", return_value=frozen):
            neural, baseline = backends.fit_continuous_pair(
                iter(blocks), protocol, checkpoint=None, reference=reference, device="cpu")
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in frozen.parameters()))
        changed = signal.copy()
        changed[:, 1500:] *= -5
        for predict in (neural, baseline):
            scores = predict(signal)
            self.assertEqual(scores.shape, (len(ends), 5))
            self.assertTrue(np.isfinite(scores).all())
            self.assertEqual(predict(tail).shape, (1, 5))
            np.testing.assert_allclose(scores[ends <= 1500], predict(changed)[ends <= 1500],
                                       atol=1e-6)
        features = protocol["methods"]["baseline"]["features"]
        actual = backends._rolling_features(signal, ends[-1:], window, features)
        expected = backends.svm_features(signal[None, :, ends[-1]-2000:ends[-1]], window, features)
        np.testing.assert_allclose(actual, expected, atol=2e-6)

    def test_background_bce_excludes_masked_logits(self):
        model = FrozenMetaWithAdapter(decoder(), continuous=True)
        logits = torch.zeros(1, 5, 3, requires_grad=True)
        group = [(np.ones((14, 41)), np.array([21, 41]), np.array([0, 2]), np.zeros((5, 2)))]
        with patch.object(model, "forward", return_value=(logits, None)):
            loss = backends._sequence_loss(model, group, None, None, _read_config()["protocol"], "cpu")
        loss.backward()
        self.assertTrue((logits.grad[:, :, 1] == 0).all())
        self.assertTrue((logits.grad[:, :, [0, 2]] > 0).all())
