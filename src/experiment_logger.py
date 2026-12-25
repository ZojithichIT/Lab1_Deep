"""Module tổng hợp log thực nghiệm chuẩn cho Lab 1 (Fashion-MNIST).

Đọc các file báo cáo JSON/CSV đã xuất trong `output/` (`preprocessing`, `training`,
`optimization`, `evaluation`) và ghi ra 4 file log chuẩn trong `logs/`:
- `logs/experiments_history.json`: lịch sử các lần chạy (append-able theo `run_id`)
- `logs/metrics_leaderboard.csv`: bảng xếp hạng tổng hợp 5 mô hình
- `logs/model_comparison_summary.txt`: báo cáo benchmark tổng hợp dạng văn bản
- `logs/pipeline_training.log`: log tiến trình 7 bước có timestamp

Chạy trực tiếp từ thư mục gốc dự án:
    python -m src.experiment_logger
"""

from __future__ import annotations

import json
import os
import platform
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    CLASS_NAMES,
    EVALUATION_OUTPUT_DIR,
    LOGS_DIR,
    OPTIMIZATION_OUTPUT_DIR,
    PREPROCESSING_OUTPUT_DIR,
    RANDOM_SEED,
    TRAINING_OUTPUT_DIR,
    check_environment,
)


def _read_json(path: Path) -> dict[str, Any]:
    """Đọc file JSON UTF-8; báo lỗi rõ ràng nếu thiếu file."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file báo cáo: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def collect_environment() -> dict[str, Any]:
    """Thu thập thông tin hệ điều hành, CPU và phiên bản thư viện."""
    env_status = check_environment(verbose=False)
    packages = env_status.get("packages", {})
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "os_platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "random_seed": RANDOM_SEED,
        "packages": packages,
    }


def load_all_artifacts() -> dict[str, Any]:
    """Nạp toàn bộ báo cáo JSON/CSV từ `output/` cho pipeline 7 bước."""
    dedup_summary = _read_json(
        PREPROCESSING_OUTPUT_DIR / "step3_1_dedup" / "dedup_summary.json"
    )
    split_summary = _read_json(
        PREPROCESSING_OUTPUT_DIR / "step3_2_split" / "split_summary.json"
    )
    scaler_summary = _read_json(
        PREPROCESSING_OUTPUT_DIR / "step4_scaled" / "scaler_minmax.json"
    )

    model_files: list[tuple[str, Path]] = [
        ("step5_training", TRAINING_OUTPUT_DIR / "baseline_softmax_summary.json"),
        ("step5_training", TRAINING_OUTPUT_DIR / "mlp_v1_plain_summary.json"),
        ("step6_optimization", OPTIMIZATION_OUTPUT_DIR / "mlp_l2_1e-4_summary.json"),
        ("step6_optimization", OPTIMIZATION_OUTPUT_DIR / "mlp_l2_5e-4_summary.json"),
        ("step6_optimization", OPTIMIZATION_OUTPUT_DIR / "mlp_l2_1e-3_summary.json"),
    ]
    model_summaries: list[tuple[str, dict[str, Any]]] = [
        (stage, _read_json(path)) for stage, path in model_files
    ]

    best_selection = _read_json(OPTIMIZATION_OUTPUT_DIR / "best_model_selection.json")
    test_summary = _read_json(EVALUATION_OUTPUT_DIR / "test_evaluation_summary.json")
    test_per_class = pd.read_csv(EVALUATION_OUTPUT_DIR / "test_per_class_metrics.csv")
    test_top_confused = pd.read_csv(
        EVALUATION_OUTPUT_DIR / "test_top_confused_pairs.csv"
    )
    test_high_loss = pd.read_csv(EVALUATION_OUTPUT_DIR / "test_high_loss_errors.csv")

    return {
        "dedup_summary": dedup_summary,
        "split_summary": split_summary,
        "scaler_summary": scaler_summary,
        "model_summaries": model_summaries,
        "best_selection": best_selection,
        "test_summary": test_summary,
        "test_per_class": test_per_class,
        "test_top_confused": test_top_confused,
        "test_high_loss": test_high_loss,
    }


def _format_arch(model_config: dict[str, Any]) -> str:
    """Biểu diễn ngắn gọn kiến trúc mô hình từ `model_config`."""
    input_dim = model_config.get("input_dim", 784)
    num_classes = model_config.get("num_classes", 10)
    hidden = model_config.get("hidden_dims")
    if not hidden:
        return f"{input_dim}->{num_classes} (Linear)"
    hidden_str = "->".join(str(x) for x in hidden)
    return f"{input_dim}->{hidden_str}->{num_classes}"


def build_leaderboard(
    model_summaries: list[tuple[str, dict[str, Any]]],
    test_summary: dict[str, Any],
) -> list[dict[str, Any]]:
    """Tổng hợp và xếp hạng 5 mô hình theo `val_acc` giảm dần, tie-break `val_loss` tăng dần."""
    selected_model = test_summary.get("model_name")
    rows: list[dict[str, Any]] = []

    for stage, summary in model_summaries:
        model_name = summary["model_name"]
        cfg = summary.get("model_config", {})
        is_selected = model_name == selected_model
        rows.append(
            {
                "stage": stage,
                "model_name": model_name,
                "architecture": _format_arch(cfg),
                "model_config": cfg,
                "num_parameters": int(summary["num_parameters"]),
                "epochs": int(summary["epochs"]),
                "lr": float(summary["lr"]),
                "weight_decay": float(summary.get("weight_decay", 0.0)),
                "l2_lambda": float(summary.get("l2_lambda", 0.0)),
                "seed": int(summary.get("seed", RANDOM_SEED)),
                "best_epoch": int(summary["best_epoch"]),
                "train_acc_at_best": float(summary["train_acc_at_best"]),
                "val_acc": float(summary["val_acc"]),
                "val_loss": float(summary["val_loss"]),
                "val_macro_f1": float(summary["val_macro_f1"]),
                "shirt_f1": float(summary["shirt_f1"]),
                "overfit_gap_pct": float(summary["overfit_gap_pct"]),
                "weight_l2_norm": float(summary["weight_l2_norm"]),
                "avg_epoch_time_sec": float(summary["avg_epoch_time_sec"]),
                "total_train_time_sec": float(summary["total_train_time_sec"]),
                "test_acc": float(test_summary["test_acc"]) if is_selected else None,
                "test_loss": float(test_summary["test_loss"]) if is_selected else None,
                "test_macro_f1": (
                    float(test_summary["test_macro_f1"]) if is_selected else None
                ),
                "checkpoint_path": summary.get("checkpoint_path", ""),
            }
        )

    rows.sort(key=lambda r: (-r["val_acc"], r["val_loss"]))
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx
    return rows


def _write_leaderboard_csv(leaderboard: list[dict[str, Any]], out_path: Path) -> None:
    """Xuất bảng xếp hạng 5 mô hình ra CSV (phẳng hóa `model_config`)."""
    flat_rows: list[dict[str, Any]] = []
    for row in leaderboard:
        cfg = row["model_config"]
        flat_rows.append(
            {
                "rank": row["rank"],
                "model_name": row["model_name"],
                "stage": row["stage"],
                "architecture": row["architecture"],
                "num_parameters": row["num_parameters"],
                "dropout": cfg.get("dropout", 0.0),
                "use_batchnorm": cfg.get("use_batchnorm", False),
                "epochs": row["epochs"],
                "lr": row["lr"],
                "l2_lambda": row["l2_lambda"],
                "seed": row["seed"],
                "best_epoch": row["best_epoch"],
                "train_acc_at_best": row["train_acc_at_best"],
                "val_acc": row["val_acc"],
                "val_loss": row["val_loss"],
                "val_macro_f1": row["val_macro_f1"],
                "shirt_f1": row["shirt_f1"],
                "overfit_gap_pct": row["overfit_gap_pct"],
                "weight_l2_norm": row["weight_l2_norm"],
                "total_train_time_sec": row["total_train_time_sec"],
                "test_acc": row["test_acc"],
                "test_loss": row["test_loss"],
                "test_macro_f1": row["test_macro_f1"],
                "checkpoint_path": row["checkpoint_path"],
            }
        )
    pd.DataFrame(flat_rows).to_csv(out_path, index=False)


def _append_experiments_history(
    run_entry: dict[str, Any], out_path: Path
) -> list[dict[str, Any]]:
    """Nối thêm bản ghi lần chạy mới vào `logs/experiments_history.json`."""
    history: list[dict[str, Any]] = []
    if out_path.is_file():
        try:
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except json.JSONDecodeError:
            history = []

    run_idx = len(history) + 1
    run_entry = {
        "run_id": f"run_{run_idx}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        **run_entry,
    }
    history.append(run_entry)
    out_path.write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return history


def _build_summary_text(
    env: dict[str, Any],
    artifacts: dict[str, Any],
    leaderboard: list[dict[str, Any]],
) -> str:
    """Tạo báo cáo benchmark dạng plain-text chuẩn cho `logs/model_comparison_summary.txt`."""
    dedup = artifacts["dedup_summary"]
    split = artifacts["split_summary"]
    scaler = artifacts["scaler_summary"]
    best = artifacts["best_selection"]
    test = artifacts["test_summary"]
    per_class = artifacts["test_per_class"]
    top_confused = artifacts["test_top_confused"]
    high_loss = artifacts["test_high_loss"]

    pkgs = env["packages"]
    sep = "=" * 104
    dash = "-" * 104

    lines: list[str] = [
        sep,
        "LAB 1: FASHION-MNIST IMAGE CLASSIFICATION (SOFTMAX BASELINE vs MLP + L2) - BENCHMARK REPORT",
        sep,
        f"Generated Timestamp : {env['timestamp']}",
        (
            f"Environment         : Python {env['python_version']} | "
            f"PyTorch {pkgs.get('torch')} | NumPy {pkgs.get('numpy')} | "
            f"Pandas {pkgs.get('pandas')} | Seed={env['random_seed']}"
        ),
        "",
        sep,
        "1. DATASET AUDIT & PREPROCESSING SUMMARY (STEPS 1-4)",
        sep,
        f"- Raw Train CSV     : {dedup['original_count']:,} images (28x28 = 784 pixels, 10 balanced classes)",
        (
            f"- Exact Deduplication: removed {dedup['removed_count']} duplicate rows "
            f"({dedup['label_conflicts']} label conflicts) -> {dedup['unique_count']:,} unique samples"
        ),
        (
            f"- Stratified Split  : Train={split['train_samples']:,} ({(1 - split['val_ratio_actual'])*100:.1f}%) | "
            f"Val={split['val_samples']:,} ({split['val_ratio_actual']*100:.1f}%) | Overlap={split['cross_overlap_count']}"
        ),
        (
            f"- Feature Scaling   : {scaler['method']} (scale_factor={scaler['scale_factor']}, "
            f"range=[0.0, 1.0], 784 pixels kept, PCA skipped)"
        ),
        f"- Independent Test  : {test['test_checks']['num_samples']:,} samples (opened once at Step 7, no deduplication)",
        "",
        sep,
        "2. COMPLETE 5-MODEL VALIDATION LEADERBOARD (SORTED BY VAL ACC DESC, VAL LOSS ASC)",
        sep,
        (
            f"{'Rank':<4} | {'Model Name':<18} | {'Params':>7} | {'L2':>6} | {'Ep':>4} | "
            f"{'TrainAcc':>8} | {'ValAcc':>8} | {'ValLoss':>7} | {'MacroF1':>8} | {'ShirtF1':>8} | {'||W||2':>6}"
        ),
        dash,
    ]

    for row in leaderboard:
        lines.append(
            f"#{row['rank']:<3} | {row['model_name']:<18} | {row['num_parameters']:>7,} | "
            f"{row['l2_lambda']:>6.0e} | {row['best_epoch']:>2}/{row['epochs']:<2} | "
            f"{row['train_acc_at_best']*100:>7.2f}% | {row['val_acc']*100:>7.2f}% | "
            f"{row['val_loss']:>7.4f} | {row['val_macro_f1']*100:>7.2f}% | "
            f"{row['shirt_f1']*100:>7.2f}% | {row['weight_l2_norm']:>6.2f}"
        )

    lines.extend(
        [
            dash,
            "",
            sep,
            "3. BEST MODEL SELECTION & L2 REGULARIZATION TRADE-OFF (STEPS 5-6)",
            sep,
            f"- Selection Criterion: {best['selection_criterion']}",
            (
                f"- Selected Model     : {best['model_name']} (l2_lambda={best['l2_lambda']}, "
                f"best_epoch={best['best_epoch']})"
            ),
            (
                f"- Validation Metrics : Val Acc={best['val_acc']*100:.2f}% | Val Loss={best['val_loss']:.4f} | "
                f"Macro-F1={best['val_macro_f1']*100:.2f}% | Shirt F1={best['shirt_f1']*100:.2f}% | "
                f"Gap={best['overfit_gap_pct']:+.2f}%"
            ),
            "",
            sep,
            f"4. FINAL INDEPENDENT TEST EVALUATION ({test['test_checks']['num_samples']:,} SAMPLES - {test['model_name']})",
            sep,
            (
                f"- Test Accuracy      : {test['test_acc']*100:.2f}% "
                f"(Val={test['val_reference']['val_acc']*100:.2f}%, "
                f"Delta={-test['generalization_gap']['val_minus_test_acc_pct']:+.2f}%)"
            ),
            (
                f"- Test Loss (CE)     : {test['test_loss']:.4f} "
                f"(Val={test['val_reference']['val_loss']:.4f}, "
                f"Delta={test['generalization_gap']['test_minus_val_loss']:+.4f})"
            ),
            (
                f"- Test Macro-F1      : {test['test_macro_f1']*100:.2f}% "
                f"(Val={test['val_reference']['val_macro_f1']*100:.2f}%, "
                f"Delta={-test['generalization_gap']['val_minus_test_macro_f1_pct']:+.2f}%)"
            ),
            (
                f"- Shirt F1 (Class 6) : {test['test_shirt_f1']*100:.2f}% "
                f"(Val={test['val_reference']['shirt_f1']*100:.2f}%, "
                f"Delta={(test['test_shirt_f1']-test['val_reference']['shirt_f1'])*100:+.2f}%)"
            ),
            (
                f"- Errors & Calib.    : {test['num_errors']:,}/{test['test_checks']['num_samples']:,} "
                f"({test['error_rate_pct']:.2f}%) | High-Conf Errors (P>=90%): "
                f"{test['high_conf_errors_ge_90']} ({test['high_conf_errors_ge_90_pct']:.1f}% of errors)"
            ),
            (
                f"- Confidence / Loss  : Correct mean_conf={test['mean_correct_conf']*100:.2f}% "
                f"(loss={test['mean_correct_loss']:.4f}) | Wrong mean_conf={test['mean_error_conf']*100:.2f}% "
                f"(loss={test['mean_error_loss']:.4f})"
            ),
            dash,
            f"{'Cls':<3} | {'Class Name':<13} | {'Support':>7} | {'Precision':>9} | {'Recall':>8} | {'Test F1':>8} | {'Val F1':>8} | {'Delta':>7}",
            dash,
        ]
    )

    for _, r in per_class.iterrows():
        lines.append(
            f"{int(r['label']):<3} | {r['class_name']:<13} | {int(r['support']):>7} | "
            f"{r['precision']*100:>8.2f}% | {r['recall']*100:>7.2f}% | "
            f"{r['f1']*100:>7.2f}% | {r['val_f1']*100:>7.2f}% | {r['delta_f1_pct']:>+6.2f}%"
        )

    lines.extend(
        [
            dash,
            "",
            sep,
            "5. TOP CONFUSED PAIRS & HIGH-LOSS ERROR ANALYSIS",
            sep,
            "- Top 5 Confused Pairs on Test:",
        ]
    )
    for idx, r in top_confused.head(5).iterrows():
        lines.append(
            f"  #{idx+1}: {r['true_name']} -> {r['pred_name']} | count={int(r['count'])} ({r['row_pct']:.1f}%)"
        )

    lines.append("- Top 5 High-Loss Errors on Test:")
    for _, r in high_loss.head(5).iterrows():
        true_name = CLASS_NAMES[int(r["true_label"])]
        pred_name = CLASS_NAMES[int(r["pred_label"])]
        lines.append(
            f"  #{int(r['rank'])} idx={int(r['test_idx'])}: true={true_name} -> pred={pred_name} "
            f"| loss={r['loss']:.4f} | pred_prob={r['pred_prob']*100:.2f}%"
        )

    lines.extend(
        [
            sep,
            "END OF LAB 1 BENCHMARK REPORT",
        ]
    )
    return "\n".join(lines) + "\n"


def _build_pipeline_log(
    env: dict[str, Any],
    artifacts: dict[str, Any],
    leaderboard: list[dict[str, Any]],
) -> str:
    """Tạo log thực thi 7 bước chuẩn timestamp cho `logs/pipeline_training.log`."""
    ts = env["timestamp"]
    dedup = artifacts["dedup_summary"]
    split = artifacts["split_summary"]
    scaler = artifacts["scaler_summary"]
    best = artifacts["best_selection"]
    test = artifacts["test_summary"]

    def log(msg: str) -> str:
        return f"{ts} | INFO    | {msg}"

    sep = "=" * 92
    dash = "-" * 92
    lines: list[str] = [
        log(sep),
        log("LAB 1 FASHION-MNIST PIPELINE EXECUTION SUMMARY (7 STEPS: EDA -> MLP + L2 -> TEST EVAL)"),
        log(sep),
        log(f"[1/7] Environment & Seed: Python {env['python_version']} | PyTorch {env['packages'].get('torch')} | seed={env['random_seed']}"),
        log(f"[2/7] EDA Audit: {dedup['original_count']:,} train images (28x28=784), 10 balanced classes, 0 NaN"),
        log(dash),
        log(
            f"[3/7] Deduplication & Stratified Split: {dedup['original_count']:,} -> {dedup['unique_count']:,} "
            f"(-{dedup['removed_count']} dup, {dedup['label_conflicts']} conflicts) | "
            f"Train={split['train_samples']:,} / Val={split['val_samples']:,} (overlap={split['cross_overlap_count']})"
        ),
        log(
            f"[4/7] Feature Scaling: {scaler['method']} (scale_factor={scaler['scale_factor']}) -> float32 [0.0, 1.0], 784 features"
        ),
        log(dash),
        log("[5/7] Step 5 Training (Baseline Softmax vs MLP v1 Plain, 20 epochs):"),
    ]

    for row in leaderboard:
        if row["stage"] == "step5_training":
            lines.append(
                log(
                    f"  -> {row['model_name']:<18} | params={row['num_parameters']:,} | best_ep={row['best_epoch']}/{row['epochs']} | "
                    f"val_acc={row['val_acc']*100:.2f}% | val_loss={row['val_loss']:.4f} | shirt_f1={row['shirt_f1']*100:.2f}% | "
                    f"time={row['total_train_time_sec']:.2f}s"
                )
            )

    lines.append(log(dash))
    lines.append(log("[6/7] Step 6 Optimization (Pure L2 Regularization Sweep, 25 epochs):"))
    for row in leaderboard:
        if row["stage"] == "step6_optimization":
            lines.append(
                log(
                    f"  -> {row['model_name']:<18} | l2={row['l2_lambda']:.0e} | best_ep={row['best_epoch']}/{row['epochs']} | "
                    f"val_acc={row['val_acc']*100:.2f}% | val_loss={row['val_loss']:.4f} | shirt_f1={row['shirt_f1']*100:.2f}% | "
                    f"||W||2={row['weight_l2_norm']:.2f} | time={row['total_train_time_sec']:.2f}s"
                )
            )
    lines.append(
        log(
            f"  -> Best Model Selected ({best['selection_criterion']}): {best['model_name']} "
            f"(val_acc={best['val_acc']*100:.2f}%, val_loss={best['val_loss']:.4f})"
        )
    )

    lines.extend(
        [
            log(dash),
            log(
                f"[7/7] Final Test Evaluation ({test['test_checks']['num_samples']:,} samples, {test['model_name']}): "
                f"Test Acc={test['test_acc']*100:.2f}% | Test Loss={test['test_loss']:.4f} | "
                f"Macro-F1={test['test_macro_f1']*100:.2f}% | Shirt F1={test['test_shirt_f1']*100:.2f}% | "
                f"Errors={test['num_errors']:,} (P>=90%: {test['high_conf_errors_ge_90']})"
            ),
            log(dash),
            log("FINAL VALIDATION LEADERBOARD:"),
        ]
    )

    for row in leaderboard:
        lines.append(
            log(
                f"  #{row['rank']} {row['model_name']:<18} | Val Acc={row['val_acc']*100:.2f}% | "
                f"Val Loss={row['val_loss']:.4f} | Macro-F1={row['val_macro_f1']*100:.2f}% | "
                f"Shirt F1={row['shirt_f1']*100:.2f}%"
            )
        )
    lines.append(log(sep))
    return "\n".join(lines) + "\n"


def export_logs(logs_dir: Path = LOGS_DIR) -> dict[str, Path]:
    """Tổng hợp toàn bộ artifact từ `output/` và xuất 4 file log chuẩn vào `logs/`."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    env = collect_environment()
    artifacts = load_all_artifacts()
    leaderboard = build_leaderboard(
        artifacts["model_summaries"], artifacts["test_summary"]
    )

    history_path = logs_dir / "experiments_history.json"
    leaderboard_path = logs_dir / "metrics_leaderboard.csv"
    summary_path = logs_dir / "model_comparison_summary.txt"
    pipeline_log_path = logs_dir / "pipeline_training.log"

    run_entry = {
        "timestamp": env["timestamp"],
        "environment": env,
        "preprocessing_summary": artifacts["dedup_summary"],
        "split_summary": artifacts["split_summary"],
        "scaler_summary": artifacts["scaler_summary"],
        "leaderboard": leaderboard,
        "best_model_selection": artifacts["best_selection"],
        "test_evaluation": artifacts["test_summary"],
    }

    _append_experiments_history(run_entry, history_path)
    _write_leaderboard_csv(leaderboard, leaderboard_path)
    summary_path.write_text(
        _build_summary_text(env, artifacts, leaderboard), encoding="utf-8"
    )
    pipeline_log_path.write_text(
        _build_pipeline_log(env, artifacts, leaderboard), encoding="utf-8"
    )

    return {
        "experiments_history": history_path,
        "metrics_leaderboard": leaderboard_path,
        "model_comparison_summary": summary_path,
        "pipeline_training_log": pipeline_log_path,
    }


if __name__ == "__main__":
    exported = export_logs()
    print("=== Exported Lab 1 Experiment Logs ===")
    for name, path in exported.items():
        print(f"  - {name:<26}: {path}")
