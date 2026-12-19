"""Rescore the published public layouts and the paired annealing experiment."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_gnn_pilot import (
    BaselineConfig,
    Problem,
    evaluate_layout,
    feasible,
    np,
    official,
    reference_positions,
    solver_inputs,
    torch,
)
from experiment_artifacts import read_json, sha256
from gnn_pilot.checkpoints import load_default_checkpoint
from gnn_pilot.data import encode_inputs, fingerprint
from prepare_gnn_full_dataset import sample_of
from beta_runtime import MEDIANS, load_medians, score_case

# Kept for local experiment scripts importing the archived samples.
RESULTS = ROOT / "outputs/comparisons/wire_guard_20261213_bc2d"


def public_samples(folder=None):
    data = official.FloorplanDatasetLiteTest(str(ROOT / "FloorSet"))
    evaluator = official.ContestEvaluator(str(ROOT / "FloorSet"), verbose=False)
    for i in range(len(data)):
        raw = data[i]
        inputs = solver_inputs(raw, "validation")
        base, _ = evaluator._extract_baseline(
            i,
            raw["label"],
            inputs["b2b_connectivity"],
            inputs["p2b_connectivity"],
            inputs["pins_pos"],
            inputs["block_count"],
        )
        row = read_json(folder / f"{i:03d}.json") if folder is not None else {"id": i}
        if row["id"] != i:
            raise ValueError(f"Case index mismatch at {i}")
        yield row, inputs, base, reference_positions(raw, "validation")


def development_samples(folder):
    protocol = read_json(folder / "protocol.json")
    manifest = ROOT / "outputs/full_dataset/data/manifest.json"
    if sha256(manifest) != protocol["manifest"]:
        raise ValueError("Development manifest changed")
    for entry in read_json(manifest)["splits"]["development"]:
        n = entry["blocks"]
        if n < 81:
            continue
        path = ROOT / entry["source"]
        if sha256(path) != entry["source_sha256"]:
            raise ValueError(f"Development data changed at {path}")
        shard = torch.load(path, map_location="cpu", weights_only=True)
        for i in protocol["indices"]:
            raw = sample_of(shard, i)
            b = shard[6][i]
            base = dict(hpwl_baseline=float(b[6] + b[7]), area_baseline=float(b[0]))
            row = read_json(folder / f"{n}_{i}.json")
            if row["source"] != entry["source"] or row["index"] != i:
                raise ValueError(f"Development case mismatch at {n}_{i}")
            yield row, solver_inputs(raw, "training"), base, reference_positions(raw, "training")


def verify(folder, samples, expected, medians=None):
    counts, costs = [], {"before": [], "after": []}
    for row, inputs, base, ref in samples(folder):
        p = Problem.from_inputs(**inputs)
        key = "input_hash" if medians is None else "input_sha256"
        if p.n != row["blocks"] or row[key] != fingerprint(encode_inputs(inputs)):
            raise ValueError(f"Input mismatch in {folder} at sample {len(counts)}")
        counts.append(p.n)
        for method, values in costs.items():
            record = row[method]
            layout = record["positions"]
            m = evaluate_layout(inputs, layout, base, ref)
            if (
                m != record["metrics"]
                or not m["is_feasible"]
                or not feasible(p, np.asarray(layout))
            ):
                raise ValueError(f"Invalid layout or score in {folder} at sample {len(counts)}")
            if medians is not None:
                beta = score_case(m, record["seconds"], medians[row["id"]])
                if beta != record["beta"]:
                    raise ValueError(f"Timing score mismatch in case {row['id']}")
            values.append(m["cost"])
    if len(counts) != expected:
        raise ValueError(f"Expected {expected} samples in {folder}")
    summary = read_json(folder / "summary.json")["all"]
    for method, values in costs.items():
        weighted = official.compute_total_score(values, counts)
        if not np.isclose(weighted, summary[method]["weighted_cost"], rtol=1e-12, atol=0):
            raise ValueError(f"Weighted score mismatch for {method} in {folder}")
    print(f"{folder.name}: {2 * expected} saved layouts verified", flush=True)


def verify_legacy(folder):
    public = folder / "final42"
    protocol = read_json(public / "protocol.json")
    _, model = load_default_checkpoint()
    if model["checkpoint_sha256"] != protocol["model"]["hash"]:
        raise ValueError("Model differs from the final run")
    if sha256(official.__file__) != protocol["official"] or sha256(MEDIANS) != protocol["medians"]:
        raise ValueError("Evaluator or timing reference changed")
    verify(public, public_samples, 100, load_medians())
    verify(folder / "development", development_samples, 60)


REPORTS = ROOT / "docs/reports"


def indexed(rows, key, expected, label):
    result = {}
    for row in rows:
        idx = key(row)
        if idx in result:
            raise ValueError(f"{label}: duplicate {idx}")
        result[idx] = row
    if set(result) != set(expected):
        raise ValueError(f"{label}: unexpected or missing IDs")
    return result


def check(row, label, **values):
    for key, expected in values.items():
        actual = float(row[key])
        if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{label}: {key} = {actual}, expected {expected}")


def rescore(positions, problem, inputs, base, ref, label):
    layout = np.asarray(positions, dtype=float)
    if layout.shape != (problem.n, 4) or not np.isfinite(layout).all():
        raise ValueError(f"{label}: invalid rectangle array")
    m = evaluate_layout(inputs, positions, base, ref)
    if not m["is_feasible"] or not feasible(problem, layout):
        raise ValueError(f"{label}: hard constraint violation")
    return m


def verify_release(folder=REPORTS):
    """Verify the three published layouts per case without solver or training logs."""
    ids = range(100)
    modes = ("no_sa", "with_sa")
    with zipfile.ZipFile(folder / "floorset-ablations.zip") as archive:
        saved = json.loads(archive.read("06_stages/layouts.json"))
        raw = json.loads(archive.read("08_sa/raw.json"))

        def table(name):
            return csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig")))

        stages = indexed(
            table("06_stages/stage_cases.csv"),
            lambda r: (int(r["case_id"]), r["stage"]),
            [(i, s) for i in ids for s in ("legal", "lp", "final")],
            "stages",
        )
        paired = indexed(
            table("08_sa/cases.csv"),
            lambda r: (int(r["case_id"]), r["mode"]),
            [(i, mode) for i in ids for mode in modes],
            "SA",
        )
        summary = indexed(table("08_sa/summary.csv"), lambda r: r["mode"], modes, "SA means")
    layouts = indexed(saved["cases"], lambda r: r["id"], ids, "layouts")
    logs = indexed(raw["cases"], lambda r: r["id"], ids, "SA logs")
    with (folder / "public-validation.csv").open(encoding="utf-8-sig", newline="") as f:
        public = indexed(csv.DictReader(f), lambda r: int(r["case_id"]), ids, "public")
    _, model = load_default_checkpoint()
    if saved["checkpoint_sha256"] != model["checkpoint_sha256"]:
        raise ValueError("Model differs from the published run")
    # Git for Windows may convert the tracked timing CSV to CRLF.
    digest = hashlib.sha256(MEDIANS.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if saved["medians_sha256"] != digest or saved["evaluator_sha256"] != sha256(official.__file__):
        raise ValueError("Evaluator or timing reference changed")
    config = BaselineConfig(**saved["config"])
    medians = load_medians()
    counts, final, beta = [], [], []
    costs = {mode: [] for mode in modes}
    for row, inputs, base, ref in public_samples():
        i = row["id"]
        case = layouts[i]
        p = Problem.from_inputs(**inputs)
        if case["blocks"] != p.n or case["input_sha256"] != fingerprint(encode_inputs(inputs)):
            raise ValueError(f"Input mismatch for case {i}")
        counts.append(p.n)
        m = rescore(case["final"], p, inputs, base, ref, f"case {i}")
        final.append(m["cost"])
        beta.append(score_case(m, case["seconds"], medians[i])["cost"])
        legal = stages[i, "legal"]
        check(
            public[i],
            f"public {i}",
            blocks=p.n,
            feasible=1,
            seconds=case["seconds"],
            target_seconds=config.target_seconds(p.n),
            cost_final=m["cost"],
            hpwl_final=m["hpwl_total"],
            area_final=m["bbox_area"],
            boundary_violations=m["boundary_violations"],
            grouping_violations=m["grouping_violations"],
            mib_violations=m["mib_violations"],
            cost_legal=float(legal["cost"]),
            hpwl_legal=float(legal["hpwl"]),
            area_legal=float(legal["area"]),
        )
        check(
            stages[i, "final"],
            f"final {i}",
            n=p.n,
            cost=m["cost"],
            hpwl=m["hpwl_total"],
            area=m["bbox_area"],
            boundary=m["boundary_violations"],
            grouping=m["grouping_violations"],
            mib=m["mib_violations"],
        )
        for mode in modes:
            label = f"{mode} {i}"
            m = rescore(case[mode], p, inputs, base, ref, label)
            log = logs[i][mode]
            stats = log["sa"]
            check(log["metrics"], label, **m)
            check(
                paired[i, mode],
                label,
                blocks=p.n,
                seconds=log["seconds"],
                cost=m["cost"],
                hpwl=m["hpwl_total"],
                area=m["bbox_area"],
                soft=m["total_soft_violations"],
                lp_passes=len(log["lp"]),
                sa_seconds=log["stages"]["sa"],
                proposals=stats["proposals"],
                accepted=stats["accepted"],
            )
            if paired[i, mode]["stop_reason"] != stats["stop_reason"]:
                raise ValueError(f"{label}: incorrect stop reason")
            costs[mode].append(m["cost"])
    if len(counts) != len(ids):
        raise ValueError("Expected 100 public cases")
    for mode in modes:
        wins = sum(a < b - 1e-8 for a, b in zip(costs[mode], costs["no_sa"], strict=True))
        score = official.compute_total_score(costs[mode], counts)
        seconds = statistics.mean(logs[i][mode]["seconds"] for i in ids)
        check(
            summary[mode],
            mode,
            cases=len(ids),
            weighted_cost=score,
            mean_seconds=seconds,
            improved_vs_no_sa=wins,
        )
        print(f"{mode}: S={score:.6f}, recorded mean={seconds:.3f}s, improvements={wins}")
    score = official.compute_total_score(final, counts)
    proxy = official.compute_total_score(beta, counts)
    mean = statistics.mean(layouts[i]["seconds"] for i in ids)
    print(
        f"100 public cases, 300 layouts verified. S={score:.5f}, recorded mean={mean:.3f}s, Beta proxy={proxy:.5f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-dir", type=Path, help="Also verify a local before/after archive")
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify_release()
    if args.legacy_dir:
        verify_legacy(args.legacy_dir)
