"""Detached supervisor for the full FloorSet-Lite 50-epoch run.

The supervisor owns the training process: it launches ``train_gnn.py``
with a fixed configuration, watches every epoch, keeps a machine-readable
``status.json`` (also after the conversation that started it has ended), resumes
from the run's own ``last.pt`` after retryable crashes, and finally runs the
100-case comparison with the selected checkpoint.

Fatal conditions (CUDA OOM, non-finite loss, corrupted cache, configuration
mismatch) are never retried blindly: they stop the run with a recorded reason.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone

ROOT = Path(__file__).resolve().parents[1]
CST = timezone(timedelta(hours=8))
CREATE_NO_WINDOW = 0x08000000
FATAL_PATTERNS = (
    "out of memory",
    "OutOfMemoryError",
    "Nonfinite loss",
    "FloatingPointError",
    "CUDA error",
    "CUBLAS",
    "driver shutting down",
    "Resume configuration or source changed",
    "DataLoader worker",
    "corrupt",
    "FileNotFoundError",
    "Expected 100",
)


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


def append_jsonl(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def gpu_stats() -> dict:
    query = "memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
    try:
        output = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
        used, total, utilisation, temperature, power = [float(part) for part in output.split(",")]
        return {
            "memory_used_MiB": used,
            "memory_total_MiB": total,
            "utilisation_percent": utilisation,
            "temperature_C": temperature,
            "power_W": power,
        }
    except Exception as exc:  # noqa: BLE001 - monitoring must never crash training
        return {"error": f"{type(exc).__name__}: {exc}"}


class ProcessMemory(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def process_memory_mb(pid: int) -> dict:
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        handle = kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
        if not handle:
            return {}
        try:
            counters = ProcessMemory()
            counters.cb = ctypes.sizeof(ProcessMemory)
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return {
                    "working_set_MB": round(counters.WorkingSetSize / 2**20, 1),
                    "peak_working_set_MB": round(counters.PeakWorkingSetSize / 2**20, 1),
                    "private_MB": round(counters.PrivateUsage / 2**20, 1),
                }
        finally:
            kernel32.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        return {}
    return {}


def keep_awake() -> None:
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:  # noqa: BLE001
        pass


EPOCH_RE = re.compile(
    r"^EPOCH (\d+): seed=(\d+), dev=([0-9.]+), center=([0-9.]+), pair=([0-9.]+), train_s=([0-9.]+), best=(\d+), stale=(\d+)"
)
STEP_RE = re.compile(r"^epoch=(\d+), step=(\d+)/(\d+), elapsed=([0-9.]+)s, loss=([0-9.]+)")


def tail_lines(path: Path, limit: int = 400) -> list[str]:
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            block = min(size, 256 * 1024)
            stream.seek(size - block)
            data = stream.read(block).decode("utf-8", "replace")
        return data.splitlines()[-limit:]
    except OSError:
        return []


def load_status_context(config: dict) -> dict:
    cache = ROOT / config["cache"]
    manifest_path = cache / "manifest.json"
    manifest = read_json(manifest_path, {})
    train = manifest.get("splits", {}).get("train", [])
    batch = config["batch_size"]
    steps = sum((entry["samples"] + batch - 1) // batch for entry in train)
    samples = sum(entry["samples"] for entry in train)
    return {
        "cache": config["cache"],
        "manifest_sha256": (
            hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            if manifest_path.is_file()
            else None
        ),
        "train_samples": samples,
        "train_shards": len(train),
        "steps_per_epoch": steps,
        "development_samples": manifest.get("summary", {}).get("development", {}).get("samples"),
        "holdout_samples": manifest.get("summary", {}).get("holdout", {}).get("samples"),
        "max_nodes": manifest.get("n_nodes_max"),
    }


class Supervisor:
    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.config = read_json(config_path)
        if not self.config:
            raise SystemExit(f"Cannot read configuration: {config_path}")
        self.output = ROOT / self.config["output"]
        self.output.mkdir(parents=True, exist_ok=True)
        self.train_log = self.output / "train.log"
        self.train_err = self.output / "train.stderr.log"
        self.status_path = self.output / "status.json"
        self.events_path = self.output / "events.jsonl"
        self.monitor_log = self.output / "monitor.log"
        self.context = load_status_context(self.config)
        self.process = None
        self.attempts = []
        self.last_size = 0
        self.last_progress = time.time()
        self.last_monitor_write = 0.0
        self.checkpoint_cache = {}
        self.phase = "starting"

    # -- process handling -------------------------------------------------
    def training_command(self, resume: bool) -> list[str]:
        command = [
            self.config.get("python", r".venv\Scripts\python.exe"),
            "-I",
            "-B",
            "-u",
            "-X",
            "utf8",
            "scripts/train_gnn.py",
            "--cache",
            self.config["cache"],
            "--seed",
            str(self.config["seed"]),
            "--epochs",
            str(self.config["epochs"]),
            "--batch-size",
            str(self.config["batch_size"]),
            "--patience",
            str(self.config["patience"]),
            "--lr",
            str(self.config["lr"]),
            "--output",
            self.config["output"],
        ]
        if resume:
            command.append("--resume")
        return command

    def start_training(self, resume: bool) -> None:
        command = self.training_command(resume)
        append_jsonl(
            self.events_path,
            {"time": timestamp(), "event": "resume" if resume else "start", "command": command},
        )
        with self.train_log.open("ab") as out, self.train_err.open("ab") as err:
            out.write(f"\n===== {'resume' if resume else 'start'} {timestamp()} =====\n".encode())
            out.flush()
            self.process = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=out,
                stderr=err,
                creationflags=CREATE_NO_WINDOW,
            )
        self.attempts.append(
            {
                "time": timestamp(),
                "resume": resume,
                "pid": self.process.pid,
                "command": command,
            }
        )
        self.last_progress = time.time()
        self.last_size = 0
        print(f"{timestamp()} launched pid={self.process.pid} resume={resume}", flush=True)

    def classify_exit(self) -> dict:
        lines = tail_lines(self.train_log, 120) + tail_lines(self.train_err, 120)
        text = "\n".join(lines)
        fatal = [pattern for pattern in FATAL_PATTERNS if pattern.lower() in text.lower()]
        result = read_json(self.output / "result.json")
        return {
            "fatal_patterns": fatal,
            "has_result": result is not None,
            "result": result,
            "tail": lines[-25:],
        }

    # -- monitoring -------------------------------------------------------
    def history(self) -> dict:
        value = read_json(self.output / "history.json", [])
        if isinstance(value, list):
            return {"history": value}
        return value or {}

    def progress_state(self) -> dict:
        history = self.history()
        records = history.get("history", [])
        completed = len(records)
        last_line = ""
        step = 0
        steps = self.context["steps_per_epoch"] or 1
        for line in reversed(tail_lines(self.train_log, 200)):
            match = STEP_RE.match(line.strip())
            if match:
                step = int(match.group(2))
                last_line = line.strip()
                break
            match = EPOCH_RE.match(line.strip())
            if match:
                last_line = line.strip()
                break
        epoch_seconds = [
            record["train"].get("seconds", 0.0) + record["development"].get("seconds", 0.0)
            for record in records
        ]
        average_epoch_seconds = (
            sum(epoch_seconds[-5:]) / len(epoch_seconds[-5:]) if epoch_seconds else None
        )
        epochs_remaining = max(0, self.config["epochs"] - completed)
        eta_seconds = (
            average_epoch_seconds * epochs_remaining * 1.05
            if average_epoch_seconds is not None
            else None
        )
        last = records[-1] if records else {}
        best_epoch = last.get("best_epoch", 0) if last else 0
        best_value = None
        for record in records:
            if record["epoch"] == best_epoch:
                best_value = record["development"]["selection_loss"]
        samples_done = completed * self.context["train_samples"]
        if self.process is not None and step:
            samples_done += int(step / steps * self.context["train_samples"])
        return {
            "epochs_completed": completed,
            "current_epoch": last.get("epoch", 0) if last else 0,
            "step": step,
            "steps_per_epoch": steps,
            "samples_processed": min(
                samples_done, self.context["train_samples"] * self.config["epochs"]
            ),
            "samples_per_epoch": self.context["train_samples"],
            "best_epoch": best_epoch,
            "best_development_selection_loss": best_value,
            "last_train": last.get("train", {}) if last else {},
            "last_development": last.get("development", {}) if last else {},
            "learning_rate": last.get("lr") if last else None,
            "average_epoch_seconds": average_epoch_seconds,
            "eta_seconds": eta_seconds,
            "eta_finish": (
                (datetime.now(CST) + timedelta(seconds=eta_seconds)).isoformat(timespec="seconds")
                if eta_seconds
                else None
            ),
            "log_tail": last_line,
        }

    def checkpoint_state(self) -> dict:
        state = {}
        for name in ("last.pt", "best.pt"):
            path = self.output / name
            if not path.is_file():
                continue
            stat = path.stat()
            key = f"{stat.st_mtime_ns}:{stat.st_size}"
            if self.checkpoint_cache.get(name, {}).get("key") == key:
                state[name] = dict(self.checkpoint_cache[name])
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            entry = {
                "key": key,
                "path": str(path.relative_to(ROOT)),
                "bytes": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime, CST).isoformat(
                    timespec="seconds"
                ),
                "sha256": digest,
            }
            self.checkpoint_cache[name] = entry
            state[name] = dict(entry)
        return state

    def build_status(self) -> dict:
        progress = self.progress_state()
        usage = shutil.disk_usage(ROOT)
        result = read_json(self.output / "result.json")
        comparison = (
            read_json(ROOT / self.config["comparison"]["output"])
            if self.config.get("comparison", {}).get("enabled")
            else None
        )
        return {
            "updated": timestamp(),
            "phase": self.phase,
            "experiment": self.config["output"],
            "supervisor_pid": os.getpid(),
            "config": {
                key: self.config[key]
                for key in ("seed", "epochs", "batch_size", "patience", "lr", "cache")
            },
            "data": self.context,
            "training": progress,
            "checkpoints": self.checkpoint_state(),
            "gpu": gpu_stats(),
            "process": {
                "pid": self.process.pid if self.process else None,
                "running": self.process.poll() is None if self.process else False,
                "memory": process_memory_mb(self.process.pid) if self.process else {},
            },
            "disk": {
                "free_GB": round(usage.free / 2**30, 1),
                "total_GB": round(usage.total / 2**30, 1),
            },
            "attempts": self.attempts,
            "result": result,
            "comparison": comparison,
        }

    def write_status(self) -> None:
        write_json_atomic(self.status_path, self.build_status())

    def log_monitor(self) -> None:
        status = self.build_status()
        training = status["training"]
        gpu = status["gpu"]
        line = (
            f"{status['updated']} phase={status['phase']} "
            f"epoch={training['epochs_completed']}/{self.config['epochs']} "
            f"step={training['step']}/{training['steps_per_epoch']} "
            f"best={training['best_epoch']} "
            f"dev={training['last_development'].get('selection_loss')} "
            f"lr={training['learning_rate']} "
            f"epoch_s={training['average_epoch_seconds']} "
            f"eta_h={round(training['eta_seconds'] / 3600, 2) if training['eta_seconds'] else None} "
            f"gpu_MiB={gpu.get('memory_used_MiB')} util={gpu.get('utilisation_percent')} "
            f"disk_free_GB={status['disk']['free_GB']}"
        )
        with self.monitor_log.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        self.last_monitor_write = time.time()

    # -- phases -----------------------------------------------------------
    def run_training_phase(self) -> bool:
        self.phase = "training"
        self.write_status()
        self.retry_at = 0.0
        while True:
            keep_awake()
            if self.process is None:
                result = read_json(self.output / "result.json")
                if result is not None:
                    if result.get("completed_epochs", 0) >= self.config["epochs"]:
                        self.phase = "train_complete"
                        self.write_status()
                        return True
                    self.phase = "failed"
                    self.write_status()
                    append_jsonl(
                        self.events_path,
                        {"time": timestamp(), "event": "incomplete_result", "result": result},
                    )
                    return False
                resume = (self.output / "last.pt").is_file()
                if resume and self.retries() >= self.config.get("max_retries", 3):
                    self.phase = "failed"
                    self.write_status()
                    append_jsonl(
                        self.events_path,
                        {"time": timestamp(), "event": "retry_limit", "retries": self.retries()},
                    )
                    return False
                if self.retry_at and time.time() < self.retry_at:
                    time.sleep(min(10, self.retry_at - time.time()))
                    continue
                self.start_training(resume=resume)
            returncode = self.process.poll()
            if returncode is not None:
                info = self.classify_exit()
                append_jsonl(
                    self.events_path,
                    {
                        "time": timestamp(),
                        "event": "exit",
                        "pid": self.process.pid,
                        "returncode": returncode,
                        "fatal_patterns": info["fatal_patterns"],
                        "tail": info["tail"][-8:],
                    },
                )
                self.process = None
                if info["fatal_patterns"]:
                    self.phase = "failed"
                    self.write_status()
                    print(f"{timestamp()} fatal: {info['fatal_patterns']}", flush=True)
                    return False
                if not (self.output / "last.pt").is_file():
                    self.phase = "failed"
                    self.write_status()
                    print(f"{timestamp()} cannot resume: last.pt missing", flush=True)
                    return False
                result = read_json(self.output / "result.json")
                if (
                    result is not None
                    and result.get("completed_epochs", 0) >= self.config["epochs"]
                ):
                    self.phase = "train_complete"
                    self.write_status()
                    return True
                append_jsonl(
                    self.events_path,
                    {"time": timestamp(), "event": "retry", "returncode": returncode},
                )
                self.retry_at = time.time() + 30
                self.write_status()
                continue

            size = self.train_log.stat().st_size if self.train_log.exists() else 0
            if size != self.last_size:
                self.last_size = size
                self.last_progress = time.time()
            else:
                stalled = time.time() - self.last_progress
                if stalled > self.config.get("stall_seconds", 3 * 3600):
                    append_jsonl(
                        self.events_path,
                        {"time": timestamp(), "event": "stall", "seconds": stalled},
                    )
                    try:
                        self.process.terminate()
                        self.process.wait(timeout=120)
                    except Exception:  # noqa: BLE001
                        self.process.kill()
                    self.process = None
                    self.retry_at = time.time() + 30
                    continue
            self.write_status()
            if time.time() - self.last_monitor_write > 300:
                self.log_monitor()
            time.sleep(20)

    def retries(self) -> int:
        return sum(1 for attempt in self.attempts if attempt["resume"])

    def run_comparison(self) -> bool:
        settings = self.config.get("comparison", {})
        if not settings.get("enabled"):
            return True
        self.phase = "comparison"
        self.write_status()
        output = ROOT / settings["output"]
        if output.is_file():
            self.phase = "comparison_complete"
            self.write_status()
            return True
        if output.parent.exists():
            leftovers = list(output.parent.iterdir())
            if leftovers:
                if all(path.name in ("comparison.log", ".comparison.lock") for path in leftovers):
                    for path in leftovers:
                        path.unlink()
                else:
                    output.parent.rename(
                        output.parent.with_name(output.parent.name + f"_failed_{int(time.time())}")
                    )
        output.parent.mkdir(parents=True, exist_ok=True)
        log = self.output / "comparison_run.log"
        command = [
            self.config.get("python", r".venv\Scripts\python.exe"),
            "-I",
            "-B",
            "-u",
            "-X",
            "utf8",
            "scripts/compare_gnn_pilot.py",
            "--cases",
            "all",
            "--seconds",
            str(settings["seconds"]),
            "--seed",
            str(settings["seed"]),
            "--checkpoint",
            str((self.output / "best.pt").relative_to(ROOT)),
            "--output",
            settings["output"],
        ]
        append_jsonl(
            self.events_path, {"time": timestamp(), "event": "comparison", "command": command}
        )
        with log.open("wb") as stream:
            completed = subprocess.run(
                command, cwd=str(ROOT), stdout=stream, stderr=subprocess.STDOUT
            )
        append_jsonl(
            self.events_path,
            {
                "time": timestamp(),
                "event": "comparison_exit",
                "returncode": completed.returncode,
            },
        )
        if completed.returncode == 0:
            self.phase = "comparison_complete"
            self.write_status()
            return True
        self.phase = "comparison_failed"
        self.write_status()
        return False

    def run_report(self) -> bool:
        """Regenerate the acceptance package without overwriting comparison results."""
        self.phase = "report"
        self.write_status()
        command = [
            self.config.get("python", r".venv\Scripts\python.exe"),
            "-I",
            "-B",
            "-u",
            "-X",
            "utf8",
            "scripts/report_full_dataset.py",
            "--experiment",
            self.config["output"],
        ]
        append_jsonl(self.events_path, {"time": timestamp(), "event": "report", "command": command})
        log = self.output / "report.log"
        with log.open("wb") as stream:
            completed = subprocess.run(
                command, cwd=str(ROOT), stdout=stream, stderr=subprocess.STDOUT
            )
        append_jsonl(
            self.events_path,
            {
                "time": timestamp(),
                "event": "report_exit",
                "returncode": completed.returncode,
            },
        )
        return completed.returncode == 0

    def run(self) -> int:
        append_jsonl(
            self.events_path,
            {
                "time": timestamp(),
                "event": "supervisor_start",
                "pid": os.getpid(),
                "config": self.config,
                "data": self.context,
            },
        )
        completed = read_json(self.output / "result.json")
        if not (completed and completed.get("completed_epochs", 0) >= self.config["epochs"]):
            if not self.run_training_phase():
                return 1
        else:
            self.phase = "train_complete"
        if not self.run_comparison():
            return 1
        if not self.run_report():
            self.phase = "report_failed"
            self.write_status()
            return 1
        self.phase = "complete"
        self.write_status()
        append_jsonl(self.events_path, {"time": timestamp(), "event": "done"})
        return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    supervisor = Supervisor(ROOT / args.config)
    raise SystemExit(supervisor.run())


if __name__ == "__main__":
    main()
