import unittest

from src.tools.evaluation import Unit, paired_accuracy, validate_fold


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.a = [Unit("A", f"A_{i}", 0, 100) for i in range(3)]
        self.b = [Unit("B", f"B_{i}", 0, 100) for i in range(2)]
        self.pool = self.a + self.b

    def test_unseen(self):
        validate_fold("E01", "A", self.pool, self.b[:1], self.b[1:], self.a)
        with self.assertRaises(ValueError):
            validate_fold("E01", "A", self.pool, self.b, self.a[:1], self.a[1:])

    def test_half_requires_explicit_odd_policy(self):
        args = ("E02", "A", self.pool, self.b + self.a[:1], self.a[1:2], self.a[2:])
        validate_fold(*args, odd_extra="development")
        with self.assertRaises(ValueError):
            validate_fold(*args)
        with self.assertRaises(ValueError):
            validate_fold(*args, odd_extra="test")

    def test_even_half(self):
        validate_fold("E02", "B", self.pool, self.a[:2] + self.b[:1],
                      self.a[2:], self.b[1:])

    def test_within_person(self):
        validate_fold("E03", "A", self.pool, self.a[:1], self.a[1:2], self.a[2:])
        with self.assertRaises(ValueError):
            validate_fold("E03", "A", self.pool, self.a[:1] + self.b,
                          self.a[1:2], self.a[2:])
        extra = [Unit("A", "A_2", 100, 200)]
        with self.assertRaises(ValueError):
            validate_fold("E03", "A", self.pool + extra, self.a[:1] + extra,
                          self.a[1:2], self.a[2:])

    def test_overlap_duplicate_and_missing(self):
        for extra in ([Unit("B", "B_0", 90, 120)], self.b[:1]):
            with self.assertRaises(ValueError):
                validate_fold("E01", "A", self.pool + extra,
                              self.b[:1], self.b[1:] + extra, self.a)
        with self.assertRaises(ValueError):
            validate_fold("E01", "A", self.pool, self.b[:1], self.b[1:], self.a[:1])

    def test_paired_scores(self):
        truth = {"x": 0, "y": 1}
        self.assertEqual(paired_accuracy(truth, truth, {"y": 0, "x": 0}),
                         {"n": 2, "neural_accuracy": 1, "baseline_accuracy": .5})
        with self.assertRaises(ValueError):
            paired_accuracy(truth, truth, {"x": 0, "z": 1})

class ProtocolTests(unittest.TestCase):
    def test_nested_decisions_block_loading(self):
        from unittest.mock import patch
        from src.tools import study

        protocol = dict.fromkeys(study.REQUIRED, True)
        protocol["methods"] = {"baseline": {"C": None, "regularize_intercept": False}}
        with patch.object(study, "_read_config", return_value={"protocol": protocol}):
            with self.assertRaisesRegex(ValueError, r"methods\.baseline\.C$"):
                study.load_protocol()
            protocol["methods"]["baseline"]["C"] = 1
            self.assertEqual(study.load_protocol(), protocol)
