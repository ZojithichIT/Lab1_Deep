"""Module đánh giá cuối cùng trên tập Test và phân tích lỗi High-Loss (Bước 7).

Nguyên tắc kỷ luật thực nghiệm:
- Thuần NumPy/PyTorch/pandas (KHÔNG import matplotlib/seaborn để tách biệt khỏi `evaluation_plots.py`).
- Mở tập Test (`fashion-mnist_test.csv`, `10,000` mẫu) ĐÚNG `1` lần duy nhất sau khi đã chốt mô hình.
- KHÔNG khử trùng lặp trên tập Test và KHÔNG fit lại scaler (bắt buộc nạp lại `scaler_minmax.json`
  đã fit trên Train ở Bước 4 để tránh data leakage).
"""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại (như `Path | str`)
from __future__ import annotations

import json  # Đọc/ghi file báo cáo JSON
from pathlib import Path  # Quản lý đường dẫn file đa nền tảng
from typing import Any  # Kiểu gợi ý cho dictionary kết quả trả về

import numpy as np  # Xử lý mảng số học thuần
import pandas as pd  # Xuất bảng báo cáo CSV gọn sạch
import torch  # Nạp checkpoint và chạy suy luận (inference)
import torch.nn as nn  # Lớp hàm mất mát CrossEntropyLoss
from torch.utils.data import DataLoader, TensorDataset  # Chia batch suy luận

# Nhập hằng số cấu hình và các module nội bộ đã hoàn thiện ở các bước trước
from src.config import (
    CLASS_NAMES,
    EVALUATION_OUTPUT_DIR,
    MODELS_DIR,
    NUM_CLASSES,
    NUM_FEATURES,
    PREPROCESSING_OUTPUT_DIR,
    TEST_CSV_PATH,
    TRAINING_OUTPUT_DIR,
)
from src.data_loader import load_fashion_mnist_csv
from src.models import FashionMLP, SoftmaxRegression, count_parameters
from src.preprocessing import PixelScaler
from src.trainer import compute_classification_metrics, get_device

# Đường dẫn mặc định tới scaler đã fit ở Bước 4 và checkpoint mô hình cuối đã chốt
DEFAULT_SCALER_PATH: Path = PREPROCESSING_OUTPUT_DIR / "step4_scaled" / "scaler_minmax.json"
DEFAULT_CHECKPOINT_PATH: Path = MODELS_DIR / "mlp_v1_plain_best.pt"
DEFAULT_VAL_SUMMARY_PATH: Path = TRAINING_OUTPUT_DIR / "mlp_v1_plain_summary.json"
DEFAULT_VAL_PER_CLASS_PATH: Path = TRAINING_OUTPUT_DIR / "mlp_v1_plain_val_per_class.csv"


def _write_json(payload: dict[str, Any], path: Path) -> Path:
    """Hàm nội bộ: ghi dictionary ra file JSON chuẩn UTF-8 dễ đọc."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


def load_trained_model(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """
    Nạp checkpoint `.pt` đã huấn luyện, dựng lại kiến trúc mạng và chuyển sang chế độ `eval()`.

    Lưu ý trên PyTorch 2.16: truyền `weights_only=False` vì file checkpoint cục bộ lưu kèm
    dictionary metadata (`model_config`, `best_epoch`, `val_acc`...) bên cạnh `state_dict`.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file checkpoint mô hình: {ckpt_path}")

    target_device = device if device is not None else get_device()

    # Nạp checkpoint lên đúng thiết bị đích
    checkpoint = torch.load(ckpt_path, map_location=target_device, weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"Định dạng checkpoint không hợp lệ (thiếu 'state_dict'): {ckpt_path}")

    model_config = checkpoint.get("model_config", {})
    if not isinstance(model_config, dict):
        raise ValueError(f"model_config trong checkpoint phải là dict, nhận: {type(model_config)}")

    # Tự động phân biệt kiến trúc FashionMLP và SoftmaxRegression theo khóa `hidden_dims`
    if "hidden_dims" in model_config:
        model: nn.Module = FashionMLP(
            input_dim=int(model_config.get("input_dim", NUM_FEATURES)),
            hidden_dims=tuple(int(d) for d in model_config["hidden_dims"]),
            num_classes=int(model_config.get("num_classes", NUM_CLASSES)),
            dropout=float(model_config.get("dropout", 0.0)),
            use_batchnorm=bool(model_config.get("use_batchnorm", False)),
        )
    else:
        model = SoftmaxRegression(
            input_dim=int(model_config.get("input_dim", NUM_FEATURES)),
            num_classes=int(model_config.get("num_classes", NUM_CLASSES)),
        )

    # Nạp trọng số đã lưu và khóa chế độ suy luận (tắt Dropout/cố định BatchNorm nếu có)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(target_device)
    model.eval()

    # Tách phần metadata (không giữ `state_dict` nặng trong dict báo cáo)
    metadata = {k: v for k, v in checkpoint.items() if k != "state_dict"}
    metadata["checkpoint_path"] = str(ckpt_path)
    metadata["device"] = str(target_device)
    metadata["num_parameters"] = int(count_parameters(model)["total"])
    return model, metadata


def prepare_test_data(
    test_csv_path: Path | str = TEST_CSV_PATH,
    scaler_path: Path | str = DEFAULT_SCALER_PATH,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Nạp tập Test thô và chuẩn hóa bằng đúng `PixelScaler` đã fit trên tập Train.

    Tuyệt đối KHÔNG khử trùng lặp (deduplicate) trên tập Test và KHÔNG gọi `.fit()` lại.
    """
    # Đọc toàn bộ ảnh Test dạng uint8 để kiểm tra gốc & tính độ phủ vật thể
    x_test_raw, y_test_raw = load_fashion_mnist_csv(
        csv_path=test_csv_path,
        dtype=np.uint8,
        verbose=verbose,
    )

    # Kiểm tra chất lượng cơ bản (sanity check) trước khi đưa vào mô hình
    if x_test_raw.ndim != 2 or x_test_raw.shape[1] != NUM_FEATURES or x_test_raw.shape[0] == 0:
        raise ValueError(f"Kích thước tập Test không hợp lệ: {x_test_raw.shape}")
    if np.isnan(x_test_raw).any() or np.isnan(y_test_raw).any():
        raise ValueError("Tập Test chứa giá trị NaN bất thường.")

    pixel_min = int(x_test_raw.min())
    pixel_max = int(x_test_raw.max())
    if pixel_min < 0 or pixel_max > 255:
        raise ValueError(f"Giá trị pixel Test vượt ngoài [0, 255]: [{pixel_min}, {pixel_max}].")

    y_test = y_test_raw.astype(np.int64)
    unique_labels, class_counts = np.unique(y_test, return_counts=True)
    if int(unique_labels.min()) < 0 or int(unique_labels.max()) >= NUM_CLASSES:
        raise ValueError(f"Nhãn Test vượt ngoài [0, {NUM_CLASSES - 1}].")

    # Nạp đúng tham số chuẩn hóa Min-Max đã fit trên tập Train ở Bước 4
    scaler = PixelScaler.load(scaler_path)
    x_test_scaled = scaler.transform(x_test_raw)

    # Tính độ phủ vật thể (% pixel > 0) cho từng ảnh Test — khép vòng phân tích ngoại lai EDA
    coverage_pct = (x_test_raw > 0).mean(axis=1) * 100.0

    test_checks: dict[str, Any] = {
        "test_csv_path": str(Path(test_csv_path)),
        "num_samples": int(x_test_raw.shape[0]),
        "num_features": int(x_test_raw.shape[1]),
        "raw_dtype": str(x_test_raw.dtype),
        "raw_min": pixel_min,
        "raw_max": pixel_max,
        "scaled_dtype": str(x_test_scaled.dtype),
        "scaled_min": float(x_test_scaled.min()),
        "scaled_max": float(x_test_scaled.max()),
        "scaled_mean": float(x_test_scaled.mean()),
        "scaled_std": float(x_test_scaled.std()),
        "nan_count": 0,
        "num_classes": int(len(unique_labels)),
        "class_counts": {int(lbl): int(cnt) for lbl, cnt in zip(unique_labels, class_counts)},
        "deduplicated": False,  # Ghi rõ nguyên tắc không loại trùng tập Test
    }

    if verbose:
        print(
            f"Đã chuẩn hóa Test bằng {scaler.method} (scale_factor={scaler.scale_factor_}): "
            f"shape={x_test_scaled.shape}, dtype={x_test_scaled.dtype}, "
            f"range=[{test_checks['scaled_min']:.4f}, {test_checks['scaled_max']:.4f}], "
            f"mean={test_checks['scaled_mean']:.4f}, std={test_checks['scaled_std']:.4f}"
        )

    return {
        "x_test_raw": x_test_raw,
        "x_test_scaled": x_test_scaled,
        "y_test": y_test,
        "coverage_pct": coverage_pct,
        "scaler_params": scaler.get_params(),
        "test_checks": test_checks,
    }


def compute_top_confused_pairs(
    confusion_matrix: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    top_n: int = 15,
) -> pd.DataFrame:
    """Trích xuất các cặp nhầm lẫn lớn nhất ngoài đường chéo (`nhãn thật → nhãn dự đoán`)."""
    cm = np.asarray(confusion_matrix, dtype=np.int64)
    num_classes = len(class_names)
    if cm.shape != (num_classes, num_classes):
        raise ValueError(f"Confusion matrix phải có shape ({num_classes}, {num_classes}), nhận {cm.shape}.")

    row_sums = cm.sum(axis=1)
    rows: list[dict[str, Any]] = []
    for true_idx in range(num_classes):
        denom = float(row_sums[true_idx])
        for pred_idx in range(num_classes):
            if true_idx == pred_idx:
                continue  # Bỏ qua các ô đoán đúng trên đường chéo chính
            count = int(cm[true_idx, pred_idx])
            if count <= 0:
                continue
            row_pct = (count / denom * 100.0) if denom > 0 else 0.0
            rows.append(
                {
                    "true_label": true_idx,
                    "true_name": class_names[true_idx],
                    "pred_label": pred_idx,
                    "pred_name": class_names[pred_idx],
                    "count": count,
                    "row_pct": round(float(row_pct), 2),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=["true_label", "true_name", "pred_label", "pred_name", "count", "row_pct"]
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["count", "row_pct"], ascending=[False, False]).reset_index(drop=True)
    return df.head(int(top_n)).reset_index(drop=True)


def build_high_loss_errors_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    sample_losses: np.ndarray,
    coverage_pct: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    top_k: int = 50,
) -> pd.DataFrame:
    """
    Lọc các mẫu đoán sai và xếp hạng giảm dần theo `Cross-Entropy Loss` từng ảnh.

    Mục đích: phát hiện các ca mô hình "sai nhưng quá tự tin" (overconfident errors) hoặc
    các mẫu có dấu hiệu nhiễu nhãn / hình dáng bất thường (liên hệ với độ phủ `coverage_pct`).
    """
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    pr = np.asarray(probs, dtype=np.float64)
    losses = np.asarray(sample_losses, dtype=np.float64).ravel()
    cov = np.asarray(coverage_pct, dtype=np.float64).ravel()

    n_samples = yt.shape[0]
    if yp.shape != (n_samples,) or losses.shape != (n_samples,) or cov.shape != (n_samples,):
        raise ValueError("Kích thước các mảng đầu vào không khớp nhau.")
    if pr.shape != (n_samples, len(class_names)):
        raise ValueError(f"Mảng probs phải có shape ({n_samples}, {len(class_names)}), nhận {pr.shape}.")

    # Lấy chỉ số toàn bộ mẫu đoán sai trên tập Test
    error_indices = np.flatnonzero(yp != yt)
    if error_indices.size == 0:
        return pd.DataFrame(
            columns=[
                "rank",
                "test_idx",
                "true_label",
                "true_name",
                "pred_label",
                "pred_name",
                "loss",
                "pred_prob",
                "true_prob",
                "confidence_gap",
                "coverage_pct",
            ]
        )

    # Sắp xếp các ca sai theo loss giảm dần (loss cao nhất = đoán sai tự tin nhất)
    order = np.argsort(-losses[error_indices])
    top_indices = error_indices[order[: int(top_k)]]

    rows: list[dict[str, Any]] = []
    for rank, idx_val in enumerate(top_indices, start=1):
        idx = int(idx_val)
        true_lbl = int(yt[idx])
        pred_lbl = int(yp[idx])
        pred_prob = float(pr[idx, pred_lbl])
        true_prob = float(pr[idx, true_lbl])
        rows.append(
            {
                "rank": rank,
                "test_idx": idx,
                "true_label": true_lbl,
                "true_name": class_names[true_lbl],
                "pred_label": pred_lbl,
                "pred_name": class_names[pred_lbl],
                "loss": round(float(losses[idx]), 6),
                "pred_prob": round(pred_prob, 6),
                "true_prob": round(true_prob, 6),
                "confidence_gap": round(pred_prob - true_prob, 6),
                "coverage_pct": round(float(cov[idx]), 2),
            }
        )

    return pd.DataFrame(rows)


def evaluate_on_test(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    test_csv_path: Path | str = TEST_CSV_PATH,
    scaler_path: Path | str = DEFAULT_SCALER_PATH,
    val_summary_path: Path | str = DEFAULT_VAL_SUMMARY_PATH,
    val_per_class_path: Path | str = DEFAULT_VAL_PER_CLASS_PATH,
    batch_size: int = 256,
    top_k_errors: int = 50,
    save_dir: Path | str | None = EVALUATION_OUTPUT_DIR,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Thực hiện đánh giá cuối cùng ĐÚNG `1` lần trên tập Test và xuất trọn bộ báo cáo Bước 7.

    Lưu `5` file vào `save_dir`:
    - `test_evaluation_summary.json`
    - `test_per_class_metrics.csv`
    - `test_confusion_matrix.csv`
    - `test_top_confused_pairs.csv`
    - `test_high_loss_errors.csv`
    """
    # 1. Nạp mô hình cuối đã chốt và dữ liệu Test chuẩn hóa bằng scaler Train
    model, metadata = load_trained_model(checkpoint_path=checkpoint_path)
    device = torch.device(metadata["device"])
    test_bundle = prepare_test_data(
        test_csv_path=test_csv_path,
        scaler_path=scaler_path,
        verbose=verbose,
    )

    x_test_raw = test_bundle["x_test_raw"]
    x_test_scaled = test_bundle["x_test_scaled"]
    y_test = test_bundle["y_test"]
    coverage_pct = test_bundle["coverage_pct"]

    # 2. Chạy suy luận 1 lượt dưới torch.no_grad() (shuffle=False để giữ nguyên chỉ số gốc)
    dataset = TensorDataset(
        torch.from_numpy(x_test_scaled),
        torch.from_numpy(y_test),
    )
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False)
    criterion_none = nn.CrossEntropyLoss(reduction="none")

    prob_chunks: list[np.ndarray] = []
    loss_chunks: list[np.ndarray] = []
    pred_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_x)
            batch_losses = criterion_none(logits, batch_y)
            batch_probs = torch.softmax(logits, dim=1)
            batch_preds = torch.argmax(logits, dim=1)

            loss_chunks.append(batch_losses.cpu().numpy())
            prob_chunks.append(batch_probs.cpu().numpy())
            pred_chunks.append(batch_preds.cpu().numpy())

    sample_losses = np.concatenate(loss_chunks).astype(np.float64)
    probs = np.concatenate(prob_chunks).astype(np.float64)
    y_pred = np.concatenate(pred_chunks).astype(np.int64)

    # 3. Tính các chỉ số đánh giá tổng quát và từng lớp (tái sử dụng hàm ở src/trainer.py)
    metrics = compute_classification_metrics(y_test, y_pred, class_names=CLASS_NAMES)
    test_loss = float(sample_losses.mean())
    test_acc = float(metrics["accuracy"])
    test_macro_f1 = float(metrics["macro_f1"])
    per_class_df = metrics["per_class_df"].copy()
    cm = metrics["confusion_matrix"]

    # Tách chỉ số riêng của lớp 6 (Shirt) — lớp khó nhất đã theo dõi xuyên suốt từ EDA
    shirt_row = per_class_df.loc[per_class_df["label"] == 6, "f1"]
    test_shirt_f1 = float(shirt_row.iloc[0]) if len(shirt_row) > 0 else float("nan")

    # Thống kê hành vi tự tin (calibration / overconfidence) giữa nhóm đúng vs nhóm sai
    correct_mask = y_pred == y_test
    error_mask = ~correct_mask
    num_correct = int(correct_mask.sum())
    num_errors = int(error_mask.sum())
    error_rate_pct = float(num_errors / len(y_test) * 100.0)

    pred_max_conf = probs.max(axis=1)
    mean_correct_loss = float(sample_losses[correct_mask].mean()) if num_correct > 0 else 0.0
    mean_error_loss = float(sample_losses[error_mask].mean()) if num_errors > 0 else 0.0
    mean_correct_conf = float(pred_max_conf[correct_mask].mean()) if num_correct > 0 else 0.0
    mean_error_conf = float(pred_max_conf[error_mask].mean()) if num_errors > 0 else 0.0
    high_conf_errors_ge_90 = int((pred_max_conf[error_mask] >= 0.90).sum()) if num_errors > 0 else 0
    high_conf_errors_ge_90_pct = (
        float(high_conf_errors_ge_90 / num_errors * 100.0) if num_errors > 0 else 0.0
    )

    # 4. Đối chiếu Validation vs Test để kiểm chứng năng lực tổng quát hóa (generalization gap)
    with Path(val_summary_path).open("r", encoding="utf-8") as f:
        val_summary = json.load(f)
    val_per_class_df = pd.read_csv(val_per_class_path)

    # Gắn cột F1 tập Validation và chênh lệch ΔF1 = (Test - Val) vào bảng từng lớp
    val_f1_map = dict(zip(val_per_class_df["label"].astype(int), val_per_class_df["f1"].astype(float)))
    per_class_df["val_f1"] = per_class_df["label"].map(val_f1_map)
    per_class_df["delta_f1_pct"] = (per_class_df["f1"] - per_class_df["val_f1"]) * 100.0

    val_vs_test_rows = [
        {
            "metric": "Accuracy (%)",
            "val": round(float(val_summary["val_acc"]) * 100.0, 2),
            "test": round(test_acc * 100.0, 2),
            "delta_test_minus_val": round((test_acc - float(val_summary["val_acc"])) * 100.0, 2),
        },
        {
            "metric": "Cross-Entropy Loss",
            "val": round(float(val_summary["val_loss"]), 4),
            "test": round(test_loss, 4),
            "delta_test_minus_val": round(test_loss - float(val_summary["val_loss"]), 4),
        },
        {
            "metric": "Macro-F1 (%)",
            "val": round(float(val_summary["val_macro_f1"]) * 100.0, 2),
            "test": round(test_macro_f1 * 100.0, 2),
            "delta_test_minus_val": round((test_macro_f1 - float(val_summary["val_macro_f1"])) * 100.0, 2),
        },
        {
            "metric": "Shirt F1 — lớp 6 (%)",
            "val": round(float(val_summary["shirt_f1"]) * 100.0, 2),
            "test": round(test_shirt_f1 * 100.0, 2),
            "delta_test_minus_val": round((test_shirt_f1 - float(val_summary["shirt_f1"])) * 100.0, 2),
        },
    ]
    val_vs_test_df = pd.DataFrame(val_vs_test_rows)

    # 5. Top cặp nhầm lẫn và Top ca lỗi High-Loss trên tập Test
    top_confused_pairs_df = compute_top_confused_pairs(cm, class_names=CLASS_NAMES, top_n=15)
    high_loss_errors_df = build_high_loss_errors_df(
        y_true=y_test,
        y_pred=y_pred,
        probs=probs,
        sample_losses=sample_losses,
        coverage_pct=coverage_pct,
        class_names=CLASS_NAMES,
        top_k=top_k_errors,
    )

    summary_payload: dict[str, Any] = {
        "model_name": str(metadata.get("model_name", "unknown")),
        "checkpoint_path": str(metadata["checkpoint_path"]),
        "model_config": metadata.get("model_config", {}),
        "num_parameters": int(metadata["num_parameters"]),
        "best_epoch": int(metadata.get("best_epoch", 0)),
        "l2_lambda": float(metadata.get("l2_lambda", 0.0)),
        "weight_l2_norm": round(float(metadata.get("weight_l2_norm", 0.0)), 6),
        "device": str(device),
        "scaler_params": test_bundle["scaler_params"],
        "test_checks": test_bundle["test_checks"],
        "test_acc": round(test_acc, 6),
        "test_loss": round(test_loss, 6),
        "test_macro_precision": round(float(metrics["macro_precision"]), 6),
        "test_macro_recall": round(float(metrics["macro_recall"]), 6),
        "test_macro_f1": round(test_macro_f1, 6),
        "test_shirt_f1": round(test_shirt_f1, 6),
        "num_correct": num_correct,
        "num_errors": num_errors,
        "error_rate_pct": round(error_rate_pct, 4),
        "mean_correct_loss": round(mean_correct_loss, 6),
        "mean_error_loss": round(mean_error_loss, 6),
        "mean_correct_conf": round(mean_correct_conf, 6),
        "mean_error_conf": round(mean_error_conf, 6),
        "high_conf_errors_ge_90": high_conf_errors_ge_90,
        "high_conf_errors_ge_90_pct": round(high_conf_errors_ge_90_pct, 2),
        "val_reference": {
            "val_acc": round(float(val_summary["val_acc"]), 6),
            "val_loss": round(float(val_summary["val_loss"]), 6),
            "val_macro_f1": round(float(val_summary["val_macro_f1"]), 6),
            "shirt_f1": round(float(val_summary["shirt_f1"]), 6),
        },
        "generalization_gap": {
            "val_minus_test_acc_pct": round((float(val_summary["val_acc"]) - test_acc) * 100.0, 4),
            "test_minus_val_loss": round(test_loss - float(val_summary["val_loss"]), 6),
            "val_minus_test_macro_f1_pct": round(
                (float(val_summary["val_macro_f1"]) - test_macro_f1) * 100.0, 4
            ),
        },
    }

    # 6. Lưu trọn bộ 5 file báo cáo nhẹ (.json/.csv) vào `output/evaluation/`
    saved_files: dict[str, str] = {}
    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        summary_path = out_dir / "test_evaluation_summary.json"
        per_class_path = out_dir / "test_per_class_metrics.csv"
        cm_path = out_dir / "test_confusion_matrix.csv"
        pairs_path = out_dir / "test_top_confused_pairs.csv"
        errors_path = out_dir / "test_high_loss_errors.csv"

        _write_json(summary_payload, summary_path)
        per_class_df.to_csv(per_class_path, index=False, encoding="utf-8")

        cm_labels = [f"{i}: {name}" for i, name in enumerate(CLASS_NAMES)]
        cm_df = pd.DataFrame(cm, index=cm_labels, columns=cm_labels)
        cm_df.index.name = "true_class"
        cm_df.to_csv(cm_path, encoding="utf-8")

        top_confused_pairs_df.to_csv(pairs_path, index=False, encoding="utf-8")
        high_loss_errors_df.to_csv(errors_path, index=False, encoding="utf-8")

        saved_files = {
            "summary_json": str(summary_path),
            "per_class_csv": str(per_class_path),
            "confusion_matrix_csv": str(cm_path),
            "top_confused_pairs_csv": str(pairs_path),
            "high_loss_errors_csv": str(errors_path),
        }

    if verbose:
        print(
            f"\n=== KẾT QUẢ TEST CUỐI CÙNG: {summary_payload['model_name']} "
            f"(N={len(y_test):,}, best_epoch={summary_payload['best_epoch']}) ==="
        )
        print(
            f"  Test Acc      : {test_acc * 100:.2f}% "
            f"(Val={float(val_summary['val_acc']) * 100:.2f}%, "
            f"Δ={((test_acc - float(val_summary['val_acc'])) * 100.0):+.2f}%)"
        )
        print(
            f"  Test Loss (CE): {test_loss:.4f} "
            f"(Val={float(val_summary['val_loss']):.4f}, "
            f"Δ={(test_loss - float(val_summary['val_loss'])):+.4f})"
        )
        print(
            f"  Macro-F1      : {test_macro_f1 * 100:.2f}% "
            f"(Val={float(val_summary['val_macro_f1']) * 100:.2f}%)"
        )
        print(
            f"  Shirt F1 (6)  : {test_shirt_f1 * 100:.2f}% "
            f"(Val={float(val_summary['shirt_f1']) * 100:.2f}%)"
        )
        print(
            f"  Tổng sai      : {num_errors:,}/{len(y_test):,} ({error_rate_pct:.2f}%) | "
            f"Sai rất tự tin (P>=90%): {high_conf_errors_ge_90} ({high_conf_errors_ge_90_pct:.1f}% ca sai)"
        )
        print(
            f"  Mean Conf     : đúng={mean_correct_conf * 100:.2f}% | sai={mean_error_conf * 100:.2f}% | "
            f"Mean Loss: đúng={mean_correct_loss:.4f} | sai={mean_error_loss:.4f}"
        )
        if saved_files:
            print(f"  Đã lưu {len(saved_files)} file báo cáo tại: {save_dir}")

    return {
        "summary": summary_payload,
        "val_vs_test_df": val_vs_test_df,
        "per_class_df": per_class_df,
        "confusion_matrix": cm,
        "top_confused_pairs_df": top_confused_pairs_df,
        "high_loss_errors_df": high_loss_errors_df,
        "x_test_raw": x_test_raw,
        "y_test": y_test,
        "y_pred": y_pred,
        "probs": probs,
        "sample_losses": sample_losses,
        "coverage_pct": coverage_pct,
        "saved_files": saved_files,
    }
