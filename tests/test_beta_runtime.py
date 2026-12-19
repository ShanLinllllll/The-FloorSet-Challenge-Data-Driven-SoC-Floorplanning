from pathlib import Path
import sys
import unittest
from unittest.mock import mock_open, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from beta_runtime import add_beta_scores, load_medians, official, score_case


def feasible_metrics():
    return {
        "is_feasible": True,
        "hpwl_gap": 0.2,
        "area_gap": -0.1,
        "violations_relative": 0.0,
        "cost": 1.1,
    }


class BetaRuntimeTests(unittest.TestCase):
    def test_medians_are_complete_unique_and_positive(self):
        data = load_medians()
        self.assertEqual(set(data), set(range(100)))
        self.assertEqual(data[0], 1.103)
        self.assertEqual(data[99], 5.47)
        for lines in ("0,1\n0,2", "0,1", "0,0", "0,nan", "0,-1"):
            with (
                self.subTest(lines=lines),
                patch.object(
                    Path, "open", mock_open(read_data="test_id,median_runtime_s\n" + lines)
                ),
                self.assertRaises(ValueError),
            ):
                load_medians()

    def test_full_bonus_and_neutral_time(self):
        fast = score_case(feasible_metrics(), 1.2, 4.0)
        self.assertAlmostEqual(fast["full_bonus_seconds"], 4.0 * 0.7 ** (1 / 0.3))
        self.assertAlmostEqual(fast["cost"], 0.77)
        self.assertEqual(fast["runtime_multiplier"], 0.7)
        self.assertAlmostEqual(score_case(feasible_metrics(), 4.0, 4.0)["cost"], 1.1)
        self.assertGreater(score_case(feasible_metrics(), 1.4, 4.0)["cost"], 0.77)

    def test_infeasible_and_capped_scores_are_recomputed(self):
        self.assertEqual(score_case({"is_feasible": False}, 0, 4.0)["cost"], 10.0)
        metrics = {**feasible_metrics(), "hpwl_gap": 22.0, "cost": 9.999999}
        self.assertAlmostEqual(score_case(metrics, 0.1, 4.0)["cost"], 8.4)
        self.assertEqual(score_case(metrics, 5.0, 4.0)["cost"], 9.999999)
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                score_case(metrics, invalid, 4.0)

    def test_shuffled_subset_uses_own_id_and_module_weight(self):
        rows = [
            {
                "block_count": n,
                "test_id": i,
                "runtime_seconds": 1.103,
                "metrics": feasible_metrics(),
            }
            for n, i in ((120, 99), (21, 0))
        ]
        expected = official.compute_total_score([0.77, 1.1], [120, 21])
        summary = add_beta_scores(rows)
        self.assertAlmostEqual(summary["weighted_cost"], expected)
        self.assertEqual(summary["full_bonus_cases"], 1)
        self.assertEqual(rows[0]["beta_proxy"]["median_seconds"], 5.47)
        self.assertEqual(rows[0]["metrics"]["cost"], 1.1)
        paired = [
            {"block_count": r["block_count"], "test_id": r["test_id"], "methods": {"gnn": r}}
            for r in rows
        ]
        self.assertEqual(add_beta_scores(paired, "gnn"), summary)
