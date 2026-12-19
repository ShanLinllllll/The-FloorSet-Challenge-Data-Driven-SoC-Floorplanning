"""Local timing proxy only. Match public cases to Beta medians by test_id."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MEDIANS = ROOT / "config/beta_runtime.csv"
SOURCE = "https://drive.google.com/file/d/1NqbQLFai8jJ_l17AMDvEUdNmI1NJ7tpQ/view?usp=sharing"
sys.path.insert(0, str(ROOT / "FloorSet/iccad2026contest"))
import iccad2026_evaluate as official


def load_medians(path=MEDIANS):
    medians = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            idx = int(row["test_id"])
            median = float(row["median_runtime_s"])
            if idx in medians or not math.isfinite(median) or median <= 0:
                raise ValueError(f"Invalid or duplicate Beta median for test_id={idx}")
            medians[idx] = median
    if set(medians) != set(range(100)):
        raise ValueError("Expected exactly the 100 Beta test IDs 0..99")
    return medians


def score_case(metrics, seconds, median):
    """Recompute before the feasible-cost cap, leaving the official neutral cost intact."""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid solve time")
    ratio = seconds / max(median, 0.01)
    if metrics["is_feasible"]:
        cost = official.compute_cost(
            metrics["hpwl_gap"], metrics["area_gap"], metrics["violations_relative"], ratio, True
        )
    else:
        cost = official.M_PENALTY
    return {
        "median_seconds": median,
        "full_bonus_seconds": median * 0.7 ** (1 / official.GAMMA),
        "runtime_multiplier": max(0.7, max(0.01, ratio) ** official.GAMMA),
        "cost": cost,
    }


def add_beta_scores(records, method=None):
    """Annotate one method of a validation run and summarize in the same case order."""
    medians = load_medians()
    costs, counts = [], []
    full_bonus = 0
    for row in records:
        run = row if method is None else row["methods"][method]
        median = medians[row["test_id"]]
        result = score_case(run["metrics"], run["runtime_seconds"], median)
        run["beta_proxy"] = result
        counts.append(row["block_count"])
        costs.append(result["cost"])
        full_bonus += int(
            run["metrics"]["is_feasible"] and run["runtime_seconds"] <= result["full_bonus_seconds"]
        )
    return {
        "weighted_cost": official.compute_total_score(costs, counts),
        "full_bonus_cases": full_bonus,
        "cases": len(costs),
        "source": SOURCE,
        "csv_sha256": hashlib.sha256(MEDIANS.read_bytes()).hexdigest(),
        "mapping": "public test_id to Beta test_id (assumed), local solve time",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path, help="Benchmark or paired comparison JSON")
    args = parser.parse_args()
    records = json.loads(args.validation.read_text(encoding="utf-8"))["cases"]
    if "methods" in records[0]:
        result = {name: add_beta_scores(records, name) for name in records[0]["methods"]}
    else:
        result = add_beta_scores(records)
    print(json.dumps(result, indent=2))
