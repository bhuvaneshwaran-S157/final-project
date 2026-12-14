"""Unit tests for benchmark/controlled_eval.py metric calculations."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.controlled_eval import compute_prf1


class TestControlledEvalMetrics(unittest.TestCase):
    def test_compute_prf1_standard_and_zero_cases(self) -> None:
        m = compute_prf1(tp=3, fp=1, fn=1)
        self.assertEqual(m["precision"], 0.75)
        self.assertEqual(m["recall"], 0.75)
        self.assertEqual(m["f1"], 0.75)

        zero = compute_prf1(tp=0, fp=0, fn=0)
        self.assertEqual(zero["precision"], 0.0)
        self.assertEqual(zero["recall"], 0.0)
        self.assertEqual(zero["f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
