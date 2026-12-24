import unittest
import numpy as np

from src.tools.study import window_settings
from src.tools.windows import trial_windows, svm_features, fit_feature_scaler


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.window, self.features = window_settings()

    def test_grid_padding_and_label_gap(self):
        signal = np.arange(1200, dtype=np.float32)[:, None]
        mask = np.ones(len(signal), dtype=bool)
        mask[600] = False
        rows = list(trial_windows(signal, mask, 10, self.window))
        self.assertEqual([e for e, _ in rows], [600, 1200])
        first = rows[0][1]
        self.assertEqual(first.shape, (1, 2000))
        self.assertFalse(first[:, :-590].any())
        np.testing.assert_array_equal(first[0, -590:], signal[:590, 0])

    def test_full_context_and_features(self):
        x = np.tile([1., -1.], 1050)[:, None]
        end, context = list(trial_windows(x, np.ones(len(x), bool), 0, self.window))[-1]
        self.assertEqual(end, 2100)
        np.testing.assert_array_equal(context[0], x[100:, 0])
        row = svm_features(context[None], self.window, self.features)
        np.testing.assert_array_equal(row[0], np.tile([1, 1, 2, 1, 1], 4))

    def test_scaler_uses_fit_only(self):
        mean, scale = fit_feature_scaler([[1, 2], [3, 2]], self.features)
        np.testing.assert_array_equal((np.array([10, 7]) - mean) / scale, [8, 5])

    def test_incomplete_mask_rejected(self):
        with self.assertRaises(ValueError):
            list(trial_windows(np.zeros((10, 2)), np.ones(9, bool), 0, self.window))
