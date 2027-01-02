import unittest
import numpy as np

from src.tools.study import window_settings
from src.tools.windows import continuous_blocks, continuous_targets
from src.tools.windows import scoring_windows, labeled_windows, trial_mask, trial_windows, svm_features, fit_feature_scaler


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.window, self.features = window_settings()

    def test_continuous_grid_and_supervision(self):
        signal = np.zeros((32007, 14), dtype=np.float32)
        first, second = continuous_blocks(signal, self.window, partition_start=100)
        self.assertEqual(first[0].shape, (14, 16000))
        np.testing.assert_array_equal(first[1], np.arange(120, 16100, 10))
        self.assertEqual(len(first[1]), 1598)
        self.assertEqual(second[1][0], 16120)
        mask = np.ones(1598, dtype=bool)
        mask[0] = False
        pulses = [(200, 280, 2), (16080, 16160, 4)]
        rows, y = continuous_targets(first[1], pulses, mask, 5)
        self.assertEqual(rows[0], 1)
        self.assertFalse(y[:, 0].any())
        np.testing.assert_array_equal(y.sum(axis=1), [0, 0, 8, 0, 2])
        mask[0] = True
        _, z = continuous_targets(second[1], pulses, mask, 5)
        self.assertEqual(z[4].sum(), 4)
        with self.assertRaises(ValueError):
            continuous_targets(first[1], pulses, mask[:-1], 5)

    def test_unpadded_continuous_tails(self):
        signal = np.arange(166000, dtype=np.float32)[:, None]
        blocks = list(continuous_blocks(signal, self.window, partition_start=0))
        self.assertEqual(len(blocks), 11)
        tail, grid = blocks[-1]
        np.testing.assert_array_equal(tail.T, signal[160000:])
        np.testing.assert_array_equal(grid, np.arange(160020, 166000, 10))
        for length, count in [(16000, 1), (16020, 1), (16021, 2), (20, 0), (21, 1)]:
            blocks = list(continuous_blocks(signal[:length], self.window, partition_start=0))
            self.assertEqual(len(blocks), count)
            if length in (21, 16021):
                np.testing.assert_array_equal(blocks[-1][1], [length - 1])

    def test_grid_padding_and_label_gap(self):
        signal = np.arange(1200, dtype=np.float32)[:, None]
        mask = np.zeros(len(signal), dtype=bool)
        mask[[589, 1189]] = True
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

    def test_goodchannels_pulse(self):
        labels = np.zeros((15000, 2))
        labels[:, 0] = 1  # Never switch to another gesture.
        trial = dict(start_idx=0, end_idx=len(labels), gesture=1,
                     trainKin=labels, trainKin_original=np.ones_like(labels),
                     auto_label_metadata={"pre_pad_ms": 40})

        def targets(start):
            labels[:, 1] = 0
            if start is not None:
                labels[start:, 1] = 1
            rows = labeled_windows(np.zeros((1000, 2)), trial, 30000, self.window, partition_start=0)
            return [(end, target) for end, _, target in rows]

        self.assertEqual(targets(None), [])
        self.assertEqual(targets(0), [])  # Clipped padding.
        # Endpoint at 200 ms: padded start + 40 ms + [80, 120) ms.
        self.assertEqual(targets(2400), [(e, 1) for e in range(400, 480, 10)])
        self.assertEqual(targets(2401), [(e, 1) for e in range(410, 490, 10)])
        self.assertNotIn((400, 1), targets(1200))
        self.assertIn((400, 1), targets(1201))
        # Clip at trial end rather than inventing an eighth endpoint.
        self.assertEqual(targets(10400), [(e, 1) for e in range(940, 1010, 10)])
        with self.assertRaises(ValueError):
            trial_mask(trial, 30000, dict(self.window, timing_source="trainKin_original"))
        with self.assertRaises(ValueError):
            trial_mask(trial, 30000, dict(self.window, class_source="trainKin"))

    def test_continuous_past_and_partition_boundary(self):
        signal = np.arange(1, 4001)[:, None]
        labels = np.zeros((15000, 1))
        labels[1800:] = 1
        trial = dict(start_idx=45000, end_idx=60000, gesture=0, trainKin=labels,
                     auto_label_metadata={"pre_pad_ms": 40})

        def windows(start, stop=4000):
            return list(labeled_windows(signal[start:stop], trial, 30000,
                                        self.window, partition_start=start))

        end, full, _ = windows(0)[4]
        self.assertEqual(end, 3400)
        np.testing.assert_array_equal(full[0], signal[1400:3400, 0])
        scoring = scoring_windows(signal, trial, 30000, self.window, partition_start=0)
        self.assertEqual([e for e, _ in scoring], list(range(3250, 3650, 10)))
        self.assertEqual(len(windows(0)), 8)
        same, partial, _ = windows(2800)[4]
        self.assertEqual(same, end)
        self.assertFalse(partial[0, :1400].any())
        np.testing.assert_array_equal(partial[0, 1400:], signal[2800:3400, 0])
        with self.assertRaises(ValueError):
            windows(3001)
        with self.assertRaises(ValueError):
            windows(0, 3999)

    def test_partial_native_bins(self):
        trial = dict(start_idx=1, end_idx=47, gesture=1, trainKin=np.ones((46, 2)))
        first, mask = trial_mask(trial, 30000, self.window)
        self.assertEqual(first, 1)
        np.testing.assert_array_equal(mask, [False, False])
