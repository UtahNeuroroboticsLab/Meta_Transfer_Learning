import unittest

import torch
from torch import nn

from src.tools.neural import AlignmentLoss, FrozenMetaWithAdapter


class NeuralTests(unittest.TestCase):
    def test_frozen_decoder_and_mapped_gradient(self):
        decoder = nn.Sequential(nn.Dropout(), nn.Conv1d(16, 9, 1))
        decoder.stride, decoder.left_context = 1, 0
        model = FrozenMetaWithAdapter(decoder).train()
        self.assertFalse(decoder.training)
        self.assertTrue(model.adapter.training)
        x = torch.randn(2, 14, 2000)
        logits, adapted = model(x)
        self.assertEqual(adapted.shape, (2, 16, 2000))
        torch.testing.assert_close(logits, decoder(adapted)[:, [7, 6, 8, 5, 4]])
        logits[:, :, -1].square().mean().backward()
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in decoder.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.adapter.parameters()))
        self.assertGreater(model.adapter.input_projection[0].parametrizations.weight.original1.grad.abs().sum(), 0)
        with self.assertRaises(ValueError):
            model(x[:, :-1])

    def test_group_weights_reference_and_fallback(self):
        labels = torch.arange(5)
        ref = torch.arange(10.).reshape(5, 2, 1).expand(-1, -1, 15).requires_grad_()
        objective = AlignmentLoss(ref, labels)
        logits = torch.zeros(5, 5)
        ce = nn.functional.cross_entropy(logits, labels)
        torch.testing.assert_close(objective(logits, labels, ref), ce)
        torch.testing.assert_close(objective(logits, labels, ref[:, :1]), ce)
        shifted = ref.detach().clone()
        shifted[0, :, 6:] += objective.scale[6:]
        shifted.requires_grad_()
        value = objective(logits, labels, shifted)
        torch.testing.assert_close(value, ce + 0.1 / 5)
        value.backward()
        self.assertIsNone(ref.grad)
        self.assertGreater(shifted.grad.abs().sum(), 0)
        with self.assertRaises(ValueError):
            AlignmentLoss(ref[:-1], labels[:-1])

    def test_sd_only_and_missing_batch_classes(self):
        labels = torch.arange(5)
        ref = torch.tensor([-1., 1.]).view(1, 2, 1).expand(5, 2, 15)
        objective = AlignmentLoss(ref, labels)
        logits = torch.zeros(1, 5)
        actual = objective(logits, labels[:1], 2 * ref[:1])
        # Four equal groups, doubled sample SD, pooled variance 10/9.
        expected = nn.functional.cross_entropy(logits, labels[:1]) + 0.1 * 4 * 2 / (10 / 9)
        torch.testing.assert_close(actual, expected)
