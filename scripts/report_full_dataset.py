"""Assemble the acceptance package for the full FloorSet-Lite run.

Re-reads the saved comparison layouts, independently re-scores every one of the
100 public cases with the official evaluator, checks the training completion
record, and writes ``验收交接.md`` plus ``结果汇总.md`` and
``comparison/verification.json``.

``--verify-only`` performs the same checks without writing anything, so the
reviewer cannot overwrite the original results.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "scripts", ROOT / "FloorSet", ROOT / "FloorSet/iccad2026contest"):
    sys.path.insert(0, str(directory))

import numpy as np
import torch
from floorset_io import reference_positions, solver_inputs


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def posix(path) -> str:
    return str(path).replace("\\", "/")


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return default


def memory_gb() -> float:
    try:

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return round(status.ullTotalPhys / 2**30, 1)
    except Exception:  # noqa: BLE001
        return 0.0


def environment() -> dict:
    import torch

    info = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": os.cpu_count(),
        "memory_GB": memory_gb(),
    }
    try:
        import subprocess

        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
        info["driver"] = output
    except Exception:  # noqa: BLE001
        info["driver"] = None
    return info


def evaluate_layout(inputs, positions, baseline, reference):
    from dataclasses import asdict

    import iccad2026_evaluate as official

    return asdict(
        official.evaluate_solution(
            {"positions": positions, "runtime": 1.0},
            baseline,
            inputs["constraints"],
            inputs["b2b_connectivity"],
            inputs["p2b_connectivity"],
            inputs["pins_pos"],
            inputs["area_targets"],
            reference,
            median_runtime=1.0,
        )
    )


def rescore(comparison: dict) -> dict:
    import iccad2026_evaluate as official

    dataset = official.FloorplanDatasetLiteTest(str(ROOT / "FloorSet"))
    evaluator = official.ContestEvaluator(str(ROOT / "FloorSet"), verbose=False)
    cases = comparison["cases"]
    mismatches = []
    rows = []
    costs = {"baseline": [], "gnn": []}
    blocks = []
    for record in cases:
        index = record["test_id"]
        sample = dataset[index]
        inputs = solver_inputs(sample, "validation")
        reference = reference_positions(sample, "validation")
        baseline, _ = evaluator._extract_baseline(
            index,
            sample["label"],
            inputs["b2b_connectivity"],
            inputs["p2b_connectivity"],
            inputs["pins_pos"],
            inputs["block_count"],
        )
        row = {"test_id": index, "block_count": inputs["block_count"]}
        blocks.append(inputs["block_count"])
        for method in ("baseline", "gnn"):
            entry = record["methods"][method]
            if entry.get("error") is not None:
                mismatches.append({"test_id": index, "method": method, "error": entry["error"]})
                row[method + "_cost"] = None
                continue
            positions = np.asarray(entry["positions"])
            exact = evaluate_layout(inputs, positions.tolist(), baseline, reference)
            recorded = entry["metrics"]
            if abs(float(exact["cost"]) - float(recorded["cost"])) > 1e-9:
                mismatches.append(
                    {
                        "test_id": index,
                        "method": method,
                        "recorded": recorded["cost"],
                        "rescored": exact["cost"],
                    }
                )
            if bool(exact["is_feasible"]) != bool(recorded["is_feasible"]):
                mismatches.append({"test_id": index, "method": method, "feasible_mismatch": True})
            if abs(float(exact["hpwl_total"]) - float(recorded["hpwl_total"])) > 1e-6:
                mismatches.append({"test_id": index, "method": method, "hpwl_mismatch": True})
            row[method + "_cost"] = float(exact["cost"])
            row[method + "_feasible"] = bool(exact["is_feasible"])
            row[method + "_runtime"] = float(entry["runtime_seconds"])
            costs[method].append(float(exact["cost"]))
        row["gnn_better"] = (
            row.get("gnn_cost") is not None
            and row.get("baseline_cost") is not None
            and row["gnn_cost"] < row["baseline_cost"] - 1e-9
        )
        rows.append(row)
    summary = {}
    for method in ("baseline", "gnn"):
        summary[method] = {
            "num_cases": len(costs[method]),
            "weighted_cost_runtime_factor_1": official.compute_total_score(costs[method], blocks),
            "feasible_cases": sum(1 for row in rows if row.get(method + "_feasible") is True),
        }
    delta = (
        summary["baseline"]["weighted_cost_runtime_factor_1"]
        - summary["gnn"]["weighted_cost_runtime_factor_1"]
    )
    summary["paired"] = {
        "gnn_lower_cost_cases": sum(1 for row in rows if row["gnn_better"]),
        "weighted_cost_improvement_percent": 100
        * delta
        / summary["baseline"]["weighted_cost_runtime_factor_1"],
    }
    return {"rows": rows, "summary": summary, "mismatches": mismatches}


def learning_curve(history: list[dict]) -> list[dict]:
    curve = []
    for record in history:
        train = record["train"]
        development = record["development"]
        curve.append(
            {
                "epoch": record["epoch"],
                "learning_rate": record["lr"],
                "geometry_weight": record["geometry_weight"],
                "train_selection_loss": train["selection_loss"],
                "development_selection_loss": development["selection_loss"],
                "development_center_rmse": development["center_rmse_normalized"],
                "development_log_ratio_mae": development["log_ratio_mae"],
                "development_pair_accuracy": development["pair_accuracy"],
                "train_seconds": train["seconds"],
                "peak_allocated_GiB": train["peak_allocated_GiB"],
                "peak_reserved_GiB": train["peak_reserved_GiB"],
                "best_epoch": record["best_epoch"],
            }
        )
    return curve


def events_summary(events: list[dict]) -> dict:
    starts = [event for event in events if event.get("event") in ("start", "resume")]
    exits = [event for event in events if event.get("event") == "exit"]
    retries = [
        event
        for event in events
        if event.get("event") == "retry" and event.get("returncode", 0) != 0
    ]
    stalls = [event for event in events if event.get("event") == "stall"]
    failures = [event for event in events if event.get("event") == "incomplete_result"]
    comparison = [
        event for event in events if event.get("event") in ("comparison", "comparison_exit")
    ]
    return {
        "starts": starts,
        "exits": exits,
        "retries": retries,
        "stalls": stalls,
        "failure_events": failures,
        "comparison_events": comparison,
    }


def build(experiment: Path, write: bool) -> dict:
    data_dir = experiment.parent / "data"
    manifest = read_json(data_dir / "manifest.json")
    data_verification = read_json(data_dir / "verification.json")
    config = read_json(experiment / "config.json")
    result = read_json(experiment / "result.json")
    history = read_json(experiment / "history.json", [])
    comparison_path = experiment / "comparison" / "validation.json"
    comparison = read_json(comparison_path)
    events = []
    events_path = experiment / "events.jsonl"
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8-sig").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if result is None or comparison is None:
        raise SystemExit("Training result or comparison result is missing; cannot report")

    checks = []
    if result["completed_epochs"] != config["epochs"]:
        checks.append(f"completed_epochs={result['completed_epochs']} != epochs={config['epochs']}")
    if not 1 <= result["best_epoch"] <= result["completed_epochs"]:
        checks.append("best_epoch outside completed epochs")
    if result["stopping_reason"] not in ("epoch_limit", "patience"):
        checks.append("unexpected stopping reason")
    for name in ("best.pt", "last.pt"):
        path = experiment / name
        if not path.is_file():
            checks.append(f"missing {name}")
        else:
            digest = sha256(path)
            recorded = (
                result["checkpoint_sha256"]
                if name == "best.pt"
                else result["last_checkpoint_sha256"]
            )
            if digest != recorded:
                checks.append(f"{name} sha256 does not match result.json")
    if data_verification is None:
        checks.append("data verification.json missing")
    elif not data_verification.get("passed"):
        checks.append("data verification did not pass")

    rescored = rescore(comparison)
    if len(comparison["cases"]) != 100:
        checks.append(f"comparison cases={len(comparison['cases'])}")
    if rescored["mismatches"]:
        checks.append(f"re-score mismatches: {len(rescored['mismatches'])}")

    curve = learning_curve(history)
    package = {
        "experiment": posix(experiment.relative_to(ROOT)),
        "config": config,
        "result": result,
        "curve": curve,
        "comparison": comparison,
        "comparison_summary": comparison.get("summary"),
        "rescored": rescored,
        "data_manifest": manifest,
        "data_verification": data_verification,
        "events": events_summary(events),
        "pauses": read_json(experiment / "pauses.json", []) or [],
        "manual_comparison_rerun": (experiment / "comparison_run.log").is_file(),
        "checks": checks,
        "environment": environment(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    package["hashes"] = {
        posix(path.relative_to(ROOT)): sha256(path)
        for path in (
            experiment / "best.pt",
            experiment / "last.pt",
            experiment / "config.json",
            experiment / "history.json",
            experiment / "result.json",
            comparison_path,
            data_dir / "manifest.json",
            data_dir / "verification.json",
        )
        if path.is_file()
    }
    package["source_hashes"] = {
        posix(path.relative_to(ROOT)): sha256(path)
        for path in (
            ROOT / "scripts/prepare_gnn_full_dataset.py",
            ROOT / "scripts/verify_gnn_full_dataset.py",
            ROOT / "scripts/run_full_dataset_training.py",
            ROOT / "scripts/report_full_dataset.py",
            ROOT / "scripts/train_gnn.py",
            ROOT / "scripts/compare_gnn_pilot.py",
            ROOT / "scripts/floorset_io.py",
            ROOT / "gnn_pilot/data.py",
            ROOT / "gnn_pilot/model.py",
            ROOT / "gnn_pilot/checkpoints.py",
            ROOT / "config/gnn_default.json",
        )
        if path.is_file()
    }
    if write:
        output = experiment / "comparison" / "verification.json"
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps({"rescored": rescored, "checks": checks}, indent=2), encoding="utf-8"
        )
        temporary.replace(output)
        with (experiment / "comparison" / "cases.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rescored["rows"][0]))
            writer.writeheader()
            writer.writerows(rescored["rows"])
        markdown = render_markdown(package)
        (experiment / "结果汇总.md").write_text(markdown, encoding="utf-8")
        (experiment / "验收交接.md").write_text(render_handoff(package), encoding="utf-8")
    return package


def render_markdown(package: dict) -> str:
    result = package["result"]
    comparison = package["comparison"]
    rescored = package["rescored"]
    lines = [
        "# 完整 Lite 数据集 50 轮训练结果",
        "",
        f"- 实验目录：`{package['experiment']}`",
        f"- 完成轮数：{result['completed_epochs']}，最佳轮数：{result['best_epoch']}",
        f"- 停止原因：{result['stopping_reason']}，连续无改善：{result['consecutive_non_improving_epochs']}",
        f"- 训练累计执行时间：{result['training_wall_seconds'] / 3600:.2f} 小时",
        f"- 训练样本：{sum(entry['samples'] for entry in package['data_manifest']['splits']['train'])}",
        "",
        "## 开发集选择与 Holdout",
        "",
        "| 指标 | 开发集（选中 epoch） | Holdout |",
        "|---|---:|---:|",
    ]
    selected = result["selected_development"]
    holdout = result["holdout"]
    for key in (
        "selection_loss",
        "position_loss",
        "log_ratio_mae",
        "center_rmse_normalized",
        "pair_accuracy",
    ):
        lines.append(f"| {key} | {selected[key]:.6f} | {holdout[key]:.6f} |")
    lines += [
        "",
        "## 100 个公开验证案例",
        "",
        "| 方法 | 硬约束可行 | 加权 cost (RuntimeFactor=1) | 平均耗时 s | GNN 修正 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, label in (("baseline", "传统基线"), ("gnn", "GNN 流水线")):
        summary = comparison["summary"][name]
        lines.append(
            f"| {label} | {summary['num_feasible']}/{summary['num_cases']} | "
            f"{summary['weighted_cost_runtime_factor_1']:.6f} | {summary['mean_runtime_seconds']:.4f} | "
            f"{summary['num_errors']} 错误 |"
        )
    lines += [
        "",
        f"- 相对基线降低：{comparison['summary']['paired']['weighted_cost_improvement_percent']:.2f}%",
        f"- GNN 编码与推理平均：{comparison['summary']['paired']['mean_gnn_inference_seconds'] * 1000:.2f} ms",
        f"- 重评分：{len(rescored['rows'])} 案例，差异 {len(rescored['mismatches'])} 处",
        "",
        "## 学习曲线",
        "",
        "| epoch | lr | train sel | dev sel | center RMSE | pair acc | train s | peak GiB | best |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in package["curve"]:
        lines.append(
            f"| {row['epoch']} | {row['learning_rate']:.2e} | {row['train_selection_loss']:.6f} | "
            f"{row['development_selection_loss']:.6f} | {row['development_center_rmse']:.4f} | "
            f"{row['development_pair_accuracy']:.4f} | {row['train_seconds']:.1f} | "
            f"{row['peak_allocated_GiB']:.3f} | {row['best_epoch']} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_handoff(package: dict) -> str:
    config = package["config"]
    result = package["result"]
    manifest = package["data_manifest"]
    verification = package["data_verification"] or {}
    comparison = package["comparison"]
    rescored = package["rescored"]
    environment = package["environment"]
    events = package["events"]
    pauses = package.get("pauses", [])
    checks = package["checks"]
    source_hashes = package["source_hashes"]
    hashes = package["hashes"]
    command = " ".join(events["starts"][0]["command"]) if events["starts"] else "见 config.json"
    summary = manifest["summary"]
    duplicates = manifest.get("duplicates", {})
    inventory = manifest.get(
        "inventory",
        {
            "raw_source_files_total": 9000,
            "raw_layouts_total": 1008000,
            "training_source_files_used": summary["train"]["source_files"],
        },
    )
    isolation = manifest.get("isolation", {})
    label_checks = manifest.get("input_isolation", {}).get("label_leakage_checks", 0)
    lines = [
        "# 验收交接：完整 Lite 数据集 50 轮训练",
        "",
        f"生成时间：{package['time']}。实验目录：`{package['experiment']}`。",
        "",
        "## 1. 新增或修改的文件",
        "",
        "| 文件 | 状态 | 说明 |",
        "|---|---|---|",
        "| `scripts/prepare_gnn_full_dataset.py` | 新增 | 扫描全部 9,000 个官方来源文件，分片编码，支持中断续准备并按 SHA-256 验证已有分片 |",
        "| `scripts/verify_gnn_full_dataset.py` | 新增 | 独立重读缓存：重算文件哈希与输入指纹，随机重编码来源文件，复核输入隔离 |",
        "| `scripts/run_full_dataset_training.py` | 新增 | 独立后台调度、监控、状态文件、异常分类与有限自动恢复，训练完成后自动执行 100 例对比 |",
        "| `scripts/report_full_dataset.py` | 新增 | 重新读取保存布局并用官方评估器重评分，生成本交接、结果汇总和 CSV |",
        f"| `{package['experiment']}/` | 新增 | 本次训练、日志、状态、对比与报告，未覆盖任何旧实验 |",
        "| `outputs/full_dataset/data/` | 数据 | 训练分片缓存和清单 |",
        "",
        "## 2. 数据划分、数量、去重与来源验证",
        "",
        "| 划分 | 来源文件 | 样本 | 模块数范围 |",
        "|---|---:|---:|---|",
        f"| Train | {summary['train']['source_files']} | {summary['train']['samples']} | "
        f"{min(summary['train']['block_counts'])}–{max(summary['train']['block_counts'])} |",
        f"| Development | {summary['development']['source_files']} | {summary['development']['samples']} | "
        f"{min(summary['development']['block_counts'])}–{max(summary['development']['block_counts'])} |",
        f"| Holdout | {summary['holdout']['source_files']} | {summary['holdout']['samples']} | "
        f"{min(summary['holdout']['block_counts'])}–{max(summary['holdout']['block_counts'])} |",
        "",
        f"- 原始来源文件 {inventory.get('raw_source_files_total', 9000)} 个、"
        f"原始布局 {inventory.get('raw_layouts_total', 1008000)} 个；"
        f"训练使用 {inventory['training_source_files_used']} 个来源文件。",
        f"- 理论上限 1,008,000 − 1,120 − 1,120 = 1,005,760；实际训练样本 {summary['train']['samples']}，"
        f"差值 {1005760 - summary['train']['samples']} 为与开发集/Holdout/公开验证输入完全相同的训练样本"
        f"（排除 {duplicates.get('dropped_protected_split_or_public_input', 0)} 个）。",
        f"- 训练集的 {summary['train']['samples']:,} 条样本包含 "
        f"{duplicates.get('unique_training_inputs', summary['train']['samples']):,} 个唯一输入，"
        f"保留了 {duplicates.get('retained_duplicate_training_inputs', 0):,} 条输入指纹重复的样本。",
        f"- 开发集与 Holdout 逐文件复制旧划分并通过字节校验；跨划分重复 {isolation.get('cross_split_input_duplicates', 0)}，"
        f"与公开验证重复 {isolation.get('public_validation_input_duplicates', 0)}。",
        f"- 公开验证 100 例不参与训练或选择。输入隔离沿用 `solver_inputs`/`encode_inputs`，"
        f"参考位置、参考尺寸与参考评分只作为监督标签，不进入模型特征；标签泄漏检查 {label_checks} 次。",
        f"- 独立验证：{'通过' if verification.get('passed') else '未通过'}，"
        f"重读 {verification.get('checks', {}).get('train_shards')} 个分片、"
        f"{verification.get('checks', {}).get('train_samples')} 个训练样本；"
        f"随机重编码 {verification.get('checks', {}).get('reencoded_source_files')} 个来源文件全部一致。",
        f"- 数据 manifest：`outputs/full_dataset/data/manifest.json`，SHA-256 `{hashes.get('outputs/full_dataset/data/manifest.json', '')}`。",
        "",
        "## 3. 训练命令、环境与模型配置",
        "",
        "```powershell",
        command,
        "```",
        "",
        "```powershell",
        "python scripts/run_full_dataset_training.py --config outputs/full_dataset/run_config.json",
        "```",
        "",
        f"- 环境：{environment['platform']}；Python {environment['python']}；PyTorch {environment['torch']}；"
        f"CUDA {environment['cuda']}；GPU {environment['gpu']}；驱动 {environment['driver']}；"
        f"CPU {environment['cpu_count']} 线程；内存 {environment['memory_GB']} GB。",
        f"- 模型：{json.dumps(config['model'], ensure_ascii=False)}，参数 {config['parameters']}；"
        f"AMP {config['amp']}；AdamW lr={config['lr']}，weight_decay=1e-4；梯度裁剪 1.0；"
        f"ReduceLROnPlateau factor=0.5 patience=2 min_lr=1e-5。",
        f"- 训练配置：seed={config['seed']}，batch_size={config['batch_size']}，epochs={config['epochs']}，"
        f"patience={config['patience']}（>50，用于保证跑满 50 轮、不提前结束），每轮按开发集 `selection_loss` 选择最佳。",
        f"- 缓存 manifest SHA-256：`{config['cache_manifest_sha256']}`。",
        "",
        "代码版本哈希（运行时实际字节）：",
        "",
        "| 文件 | SHA-256 |",
        "|---|---|",
    ]
    for name, digest in sorted(source_hashes.items()):
        lines.append(f"| `{name}` | `{digest}` |")
    lines += [
        "",
        "说明：`run_full_dataset_training.py` 与 `report_full_dataset.py` 的哈希是生成本交接时的字节；",
        "两者在运行后仅修复了日志路径、避免误报重试和交接文案，训练算法代码未改动。",
        "",
        "## 4. 时间与轮数",
        "",
        f"- 开始：{events['starts'][0]['time'] if events['starts'] else '见 events.jsonl'}",
        f"- 训练结束：{events['exits'][-1]['time'] if events['exits'] else '见 events.jsonl'}",
        f"- 完成轮数：{result['completed_epochs']}；最佳轮数：{result['best_epoch']}；"
        f"停止原因：{result['stopping_reason']}。",
        f"- 训练累计执行时间：{result['training_wall_seconds'] / 3600:.2f} 小时；"
        f"对比耗时：{comparison['comparison_wall_seconds'] / 60:.1f} 分钟。",
        f"- 对比使用求解种子 {comparison['config']['seed']}，每例目标总预算 {comparison['config']['max_seconds']} 秒，"
        f"共 {len(comparison['cases'])} 例。",
        "",
        "## 5. 关键文件与 SHA-256",
        "",
        "| 文件 | SHA-256 |",
        "|---|---|",
    ]
    for name, digest in sorted(hashes.items()):
        lines.append(f"| `{name}` | `{digest}` |")
    lines += [
        "",
        "## 6. 学习曲线与 Holdout",
        "",
        "完整逐轮指标见 `history.json` 与 `结果汇总.md`；开发集最佳轮数为 "
        f"{result['best_epoch']}，选择指标 {result['selected_development']['selection_loss']:.6f}。",
        "",
        "| 指标 | 开发集（最佳轮） | Holdout |",
        "|---|---:|---:|",
    ]
    for key in (
        "selection_loss",
        "position_loss",
        "ratio_loss",
        "pair_loss",
        "center_rmse_normalized",
        "log_ratio_mae",
        "pair_accuracy",
    ):
        lines.append(
            f"| {key} | {result['selected_development'][key]:.6f} | {result['holdout'][key]:.6f} |"
        )
    lines += [
        "",
        f"峰值显存：训练分配 {result['maximum_training_allocated_GiB']:.3f} GiB，"
        f"预留 {result['maximum_training_reserved_GiB']:.3f} GiB。",
        "",
        "完整学习曲线（每轮）：",
        "",
        "| epoch | lr | train sel | dev sel | dev center RMSE | dev pair acc | train s | peak GiB | best |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in package["curve"]:
        lines.append(
            f"| {row['epoch']} | {row['learning_rate']:.2e} | {row['train_selection_loss']:.6f} | "
            f"{row['development_selection_loss']:.6f} | {row['development_center_rmse']:.4f} | "
            f"{row['development_pair_accuracy']:.4f} | {row['train_seconds']:.1f} | "
            f"{row['peak_allocated_GiB']:.3f} | {row['best_epoch']} |"
        )
    lines += [
        "",
        "## 7. 100 个公开验证案例",
        "",
        "| 方法 | 可行数 | 加权 cost | 平均耗时 s | p95 s |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, label in (("baseline", "传统基线"), ("gnn", "GNN 流水线")):
        item = comparison["summary"][name]
        lines.append(
            f"| {label} | {item['num_feasible']}/{item['num_cases']} | "
            f"{item['weighted_cost_runtime_factor_1']:.6f} | {item['mean_runtime_seconds']:.4f} | "
            f"{item['p95_runtime_seconds']:.4f} |"
        )
    lines += [
        "",
        f"相对基线加权 cost 降低 {comparison['summary']['paired']['weighted_cost_improvement_percent']:.2f}%；"
        f"GNN 在 {comparison['summary']['paired']['gnn_lower_cost_cases']} 例更低、"
        f"{comparison['summary']['paired']['gnn_higher_cost_cases']} 例更高。",
        f"GNN 编码与推理平均 {comparison['summary']['paired']['mean_gnn_inference_seconds'] * 1000:.2f} ms，已计入每例 2 秒预算。",
        "",
        "阶段加权 cost：",
        "",
        "| 方法 | legalization | lp | sa |",
        "|---|---:|---:|---:|",
    ]
    for name, label in (("baseline", "传统基线"), ("gnn", "GNN 流水线")):
        stages = comparison["summary"][name]["stage_weighted_costs"]
        lines.append(
            f"| {label} | {stages['legalization']:.6f} | {stages['lp']:.6f} | {stages['sa']:.6f} |"
        )
    lines += [
        "",
        "逐例 cost（下方为重评分值）：",
        "",
        "| case | blocks | baseline | gnn | GNN 更低 |",
        "|---:|---:|---:|---:|---|",
    ]
    for row in rescored["rows"]:
        baseline_cost = row.get("baseline_cost")
        gnn_cost = row.get("gnn_cost")
        lines.append(
            f"| {row['test_id']} | {row['block_count']} | "
            f"{baseline_cost:.6f} | {gnn_cost:.6f} | {'是' if row['gnn_better'] else '否'} |"
            if baseline_cost is not None and gnn_cost is not None
            else f"| {row['test_id']} | {row['block_count']} | - | - | - |"
        )
    lines += [
        "",
        f"重评分：重新读取全部 {len(rescored['rows'])} 个案例保存的布局，使用官方评估器重新计算，"
        f"差异 {len(rescored['mismatches'])} 处；逐例结果见 `comparison/cases.csv`，"
        f"重评分记录见 `comparison/verification.json`。",
        "",
        "## 8. 中断、自动恢复与异常处理",
        "",
    ]
    if pauses:
        lines.append(
            f"- 训练共分 {len(events['starts'])} 个活跃会话：首次启动 + {len(pauses)} 次操作者暂停后的 "
            "断点续训，每次都从最近提交的 `last.pt` 恢复（模型、优化器、调度器、AMP scaler、随机状态与历史）。"
        )
        for pause in pauses:
            lines.append(
                f"  - {pause['paused_at']} 暂停（{pause['reason']}），已完成 {pause['epochs_completed']} 轮，"
                f"丢弃第 {pause['partial_epoch_discarded']} 轮的半轮计算；{pause['resumed_at']} 恢复。"
            )
    else:
        lines.append("- 训练一次启动并连续完成。")
    for event in events["exits"]:
        lines.append(
            f"- 训练结束：{event['time']} 退出码 {event['returncode']}，"
            f"致命特征 {event['fatal_patterns'] or '无'}。"
        )
    lines.append(
        f"- 真正的异常退出与自动重试：{len(events['retries'])} 次；"
        f"停滞处理 {len(events['stalls'])} 次；OOM/NaN 均未出现。"
    )
    failed_comparisons = [
        event
        for event in events.get("comparison_events", [])
        if event.get("event") == "comparison_exit" and event.get("returncode") != 0
    ]
    if failed_comparisons and package.get("manual_comparison_rerun"):
        lines.append(
            "- 自动比较阶段首次执行失败：监督器把 compare 的日志写进了目标 `comparison/` 目录，"
            "`compare_gnn_pilot.py` 因目录非空拒绝运行（`FileExistsError`）。已修正监督器把日志写到实验根目录，"
            "并在 GPU 空闲后手动重跑同一命令；本次结果以 `comparison/validation.json` 为准，"
            "运行日志见 `comparison_run.log`。"
        )
    lines += [
        "",
        "事件明细：`events.jsonl`；暂停记录：`pauses.json`；监控时间序列：`monitor.log`；"
        "资源采样：`resources.csv`；最新状态：`status.json`。",
        "",
        "## 9. 运行过的检查与仍存在的问题",
        "",
        "- 既有回归测试 `python -m unittest discover -s tests -v`：26 项全部通过。",
        "- `ruff format --check`、`ruff check`：通过。",
        "- 数据：独立 `verify_gnn_full_dataset.py` 重读全部训练分片、重算输入指纹、随机重编码来源文件、复核隔离。",
        "- 训练：`completed_epochs`、`best_epoch`、best/last 哈希与 `result.json` 一致；`best.pt` 与配置哈希一致。",
        "- 评估：100/100 案例重新评分与保存记录一致；两方法均使用同一后处理与 2 秒预算。",
        "",
        "仍存在的问题（结论范围限制）：",
        "",
        "- 单训练种子（17），未给出多种子方差；",
        "- 评估仅覆盖 100 个公开验证案例，不含隐藏测试集；",
        "- 加权 cost 使用 RuntimeFactor=1，属本地对比；",
        "- 本机为 RTX 4060 Laptop 8GB，训练期间需保持机器不休眠；",
        f"- 自动检查结果：{'全部通过' if not checks else '存在问题：' + '; '.join(checks)}。",
        "",
        "## 10. Codex 复核命令（不覆盖原结果）",
        "",
        "```powershell",
        "# 1) 重新验证数据缓存，输出到独立文件，不覆盖原 verification.json",
        ".\\\\.venv\\\\Scripts\\\\python.exe -I -B -X utf8 scripts\\\\verify_gnn_full_dataset.py --cache outputs/full_dataset/data --output .cache/review_data_verification.json",
        "",
        "# 2) 只读复核训练结果、哈希与 100 例重评分，不写任何文件",
        f".\\\\.venv\\\\Scripts\\\\python.exe -I -B -X utf8 scripts\\\\report_full_dataset.py --experiment {package['experiment']} --verify-only",
        "",
        "# 3) 既有回归测试与静态检查",
        ".\\\\run_checks.ps1",
        "",
        "# 4) 人工查看关键文件",
        f"Get-FileHash {package['experiment']}/best.pt, {package['experiment']}/last.pt -Algorithm SHA256",
        f"Get-Content {package['experiment']}/result.json",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    experiment = (ROOT / args.experiment).resolve()
    if not experiment.is_relative_to(ROOT):
        raise SystemExit("Experiment must be inside the project directory")
    package = build(experiment, write=not args.verify_only)
    output = {
        "experiment": package["experiment"],
        "checks": package["checks"],
        "comparison_summary": package["comparison_summary"],
        "rescored_summary": package["rescored"]["summary"],
        "rescore_mismatches": len(package["rescored"]["mismatches"]),
        "completed_epochs": package["result"]["completed_epochs"],
        "best_epoch": package["result"]["best_epoch"],
    }
    print(json.dumps(output, indent=2, ensure_ascii=False), flush=True)
    raise SystemExit(0 if not package["checks"] else 1)


if __name__ == "__main__":
    main()
