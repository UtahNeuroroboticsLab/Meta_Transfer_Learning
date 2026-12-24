import unittest
import numpy as np

from src.tools.study import window_settings
from src.tools.windows import labeled_windows, trial_mask, trial_windows, svm_features, fit_feature_scaler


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

    def test_burst_instead_of_cue(self):
        cue = np.ones((15000, 1))
        burst = np.zeros_like(cue)
        trial = dict(start_idx=0, end_idx=len(cue), gesture=0,
                     trainKin=burst, trainKin_original=cue)
        signal = np.zeros((1000, 2))

        def ends(settings):
            return [e for e, _, _ in labeled_windows(signal, trial, 30000, settings)]

        self.assertEqual(ends(self.window), [])
        self.assertEqual(ends(dict(self.window, timing_source="trainKin_original")),
                         [500, 600, 700, 800, 900, 1000])
        burst[7500:] = 1
        self.assertEqual(ends(self.window), [1000])
        burst[7501] = 0
        self.assertEqual(ends(self.window), [])
        del trial["trainKin"]
        with self.assertRaises(KeyError):
            ends(self.window)

    def test_prompt_class_and_detected_timing(self):
        burst = np.zeros((15000, 2))
        burst[:, 0] = 1  # Another column cannot override the prompt.
        burst[7500:, 1] = 1
        trial = dict(start_idx=0, end_idx=len(burst), gesture=1, trainKin=burst)
        signal = np.zeros((1000, 2))
        rows = labeled_windows(signal, trial, 30000, self.window)
        self.assertEqual([(end, target) for end, _, target in rows], [(1000, 1)])
        with self.assertRaises(ValueError):
            trial_mask(trial, 30000, dict(self.window, class_source="trainKin"))

    def test_partial_native_bins(self):
        trial = dict(start_idx=1, end_idx=47, gesture=1, trainKin=np.ones((46, 2)))
        first, mask = trial_mask(trial, 30000, self.window)
        self.assertEqual(first, 1)
        np.testing.assert_array_equal(mask, [True, True])
