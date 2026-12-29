import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.optimize import check_grad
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

    def test_svm_gradient(self):
        x = np.array([[1., 2.], [-1., 3.], [0., -1.]])
        args = (x, np.array([1., -1., -1.]), 2.)
        err = check_grad(lambda p: backends._binary_objective(p, *args)[0],
                         lambda p: backends._binary_objective(p, *args)[1],
                         np.array([.2, .1, -.1]))
        self.assertLess(err, 1e-5)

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
