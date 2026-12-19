import math
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_results import check, indexed, rescore


class ReportVerificationTests(unittest.TestCase):
    def test_paired_keys_must_be_unique_and_complete(self):
        keys = [(0, "no_sa"), (0, "with_sa")]
        rows = [{"key": k} for k in keys]

        def key(row):
            return row["key"]

        self.assertEqual(indexed(rows[::-1], key, keys, "SA")[keys[0]], rows[0])
        for bad in (rows[:1], rows + rows[:1], rows + [{"key": (1, "no_sa")}]):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                indexed(bad, key, keys, "SA")

    def test_reject_changed_or_nonfinite_scores(self):
        check({"cost": "1.12"}, "public 4", cost=1.12)
        for cost in ("1.13", "nan", "inf"):
            with self.subTest(cost=cost), self.assertRaisesRegex(ValueError, "public 4"):
                check({"cost": cost}, "public 4", cost=1.12)

    def test_malformed_layout_rejected_before_evaluation(self):
        for blocks in ([], [[1, 2]], [[0, 0, math.nan, 1]], [[0, 0, 1, 1]] * 2):
            with self.subTest(blocks=blocks), self.assertRaisesRegex(ValueError, "case 9"):
                rescore(blocks, SimpleNamespace(n=1), None, None, None, "case 9")
