"""Wait for the full cache, verify it independently, then launch the supervised run.

This entry point keeps the experiment moving without an interactive session.  It
never launches training unless ``verify_gnn_full_dataset.py`` passes and the
manifest accounting matches the official inventory (1,008,000 layouts minus the
1,120 development and 1,120 holdout layouts minus protected-input collisions).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

ROOT = Path(__file__).resolve().parents[1]
CST = timezone(timedelta(hours=8))
CREATE_NO_WINDOW = 0x08000000


def timestamp() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return default


def write_json_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def pid_alive(pid: int) -> bool:
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    ctypes.windll.kernel32.CloseHandle(handle)
    return True


def preparation_running() -> bool:
    record = read_json(ROOT / "outputs/full_dataset/logs/prepare_launch.json", {}) or {}
    pid = record.get("pid")
    return bool(pid) and pid_alive(int(pid))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="outputs/full_dataset/data")
    parser.add_argument("--config", default="outputs/full_dataset/run_config.json")
    parser.add_argument("--status", default="outputs/full_dataset/pipeline_status.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=51)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--wait-hours", type=float, default=8.0)
    parser.add_argument("--reencode-sources", type=int, default=30)
    args = parser.parse_args()

    data = ROOT / args.data
    status_path = ROOT / args.status
    lock_path = ROOT / "outputs/full_dataset/pipeline.lock"
    previous = read_json(lock_path, {}) or {}
    if previous.get("pid") and pid_alive(int(previous["pid"])):
        raise SystemExit(f"Pipeline already running with pid {previous['pid']}")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps({"pid": os.getpid(), "started": timestamp()}), encoding="utf-8")
    status = {"phase": "waiting_data", "updated": timestamp(), "data": args.data}
    write_json_atomic(status_path, status)
    deadline = time.time() + args.wait_hours * 3600
    manifest_path = data / "manifest.json"
    while not manifest_path.is_file():
        if time.time() > deadline:
            status.update(phase="failed", reason="manifest timeout", updated=timestamp())
            write_json_atomic(status_path, status)
            raise SystemExit(1)
        if not preparation_running():
            status.update(
                phase="failed",
                reason="preparation process absent without manifest",
                updated=timestamp(),
            )
            write_json_atomic(status_path, status)
            raise SystemExit(1)
        status["updated"] = timestamp()
        status["train_shards"] = len(list(data.glob("train_*.pt")))
        write_json_atomic(status_path, status)
        time.sleep(60)

    manifest = read_json(manifest_path)
    status.update(phase="verifying", updated=timestamp())
    write_json_atomic(status_path, status)
    log = ROOT / "outputs/full_dataset/logs/verify.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-I",
        "-B",
        "-u",
        "-X",
        "utf8",
        "scripts/verify_gnn_full_dataset.py",
        "--cache",
        args.data,
        "--output",
        str(data / "verification.json"),
        "--reencode-sources",
        str(args.reencode_sources),
    ]
    with log.open("wb") as stream:
        completed = subprocess.run(command, cwd=str(ROOT), stdout=stream, stderr=subprocess.STDOUT)
    verification = read_json(data / "verification.json")
    status["verification_command"] = " ".join(command)
    status["verification_returncode"] = completed.returncode
    status["verification"] = verification

    expected = (
        1008000
        - 2240
        - manifest.get("duplicates", {}).get("dropped_protected_split_or_public_input", 0)
    )
    train_samples = manifest.get("summary", {}).get("train", {}).get("samples")
    checks = []
    if verification is None or not verification.get("passed"):
        checks.append("independent data verification did not pass")
    if train_samples != expected:
        checks.append(f"train samples {train_samples} != expected {expected}")
    if verification:
        totals = verification.get("checks", {})
        if totals.get("cross_split_or_public_collisions"):
            checks.append("protected input collisions found")
        if totals.get("public_collisions"):
            checks.append("public validation input collisions found")
        if totals.get("reencoded_sources_matching") != totals.get("reencoded_source_files"):
            checks.append("re-encoding replay mismatch")
    if checks:
        status.update(
            phase="verification_failed",
            updated=timestamp(),
            checks=checks,
            train_samples=train_samples,
            expected_train_samples=expected,
        )
        write_json_atomic(status_path, status)
        raise SystemExit(1)

    experiment = (
        ROOT
        / "outputs/full_dataset"
        / ("training_seed_17_bs64_e50_" + datetime.now(CST).strftime("%Y%m%d_%H%M"))
    )
    if experiment.exists() and any(experiment.iterdir()):
        raise SystemExit(f"Experiment directory is not empty: {experiment}")
    experiment.mkdir(parents=True, exist_ok=True)
    config = {
        "output": str(experiment.relative_to(ROOT)),
        "cache": args.data,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "patience": args.patience,
        "lr": args.lr,
        "max_retries": 3,
        "stall_seconds": 10800,
        "python": ".venv/Scripts/python.exe",
        "comparison": {
            "enabled": True,
            "seed": 42,
            "seconds": 2.0,
            "output": str((experiment / "comparison/validation.json").relative_to(ROOT)),
        },
        "created": timestamp(),
        "pipeline": {
            "data_verification_passed": True,
            "verification_sha256": hashlib.sha256(
                (data / "verification.json").read_bytes()
            ).hexdigest(),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        },
    }
    config_path = ROOT / args.config
    write_json_atomic(config_path, config)
    write_json_atomic(experiment / "run_config.json", config)

    supervisor_log = ROOT / "outputs/full_dataset/logs/supervisor_launch.log"
    supervisor_log.parent.mkdir(parents=True, exist_ok=True)
    with supervisor_log.open("ab") as stream:
        process = subprocess.Popen(
            [
                ".venv/Scripts/python.exe",
                "-I",
                "-B",
                "-u",
                "-X",
                "utf8",
                "scripts/run_full_dataset_training.py",
                "--config",
                str(config_path.relative_to(ROOT)),
            ],
            cwd=str(ROOT),
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
        )
    status.update(
        phase="training_started",
        updated=timestamp(),
        experiment=str(experiment.relative_to(ROOT)),
        supervisor_pid=process.pid,
        config=str(config_path.relative_to(ROOT)),
        train_samples=train_samples,
    )
    lock_path.write_text(
        json.dumps(
            {
                "pid": process.pid,
                "started": timestamp(),
                "pipeline_pid": os.getpid(),
                "experiment": status["experiment"],
            }
        ),
        encoding="utf-8",
    )
    write_json_atomic(status_path, status)
    print(
        json.dumps(
            {
                "experiment": status["experiment"],
                "supervisor_pid": process.pid,
                "train_samples": train_samples,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
