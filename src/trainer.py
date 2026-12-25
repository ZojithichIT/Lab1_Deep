"""Module huấn luyện, đánh giá và xuất báo cáo (Bước 5 & Bước 6) cho PyTorch MLP.

Không import matplotlib/seaborn và không phụ thuộc scikit-learn: toàn bộ metric
(`Accuracy`, `Precision`, `Recall`, `F1`, `Macro-F1`, `Confusion Matrix 10×10`)
được tính trực tiếp bằng NumPy thuần.
"""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại
from __future__ import annotations

import copy  # Sao chép sâu trọng số tốt nhất (`state_dict`) trong RAM
import json  # Xuất báo cáo JSON tóm tắt từng lần huấn luyện
import time  # Đo thời gian chạy từng epoch và tổng thời gian huấn luyện
from pathlib import Path  # Quản lý đường dẫn file lưu checkpoint và báo cáo
from typing import Any  # Kiểu gợi ý cho dictionary kết quả

import numpy as np  # Tính toán metric phân loại bằng mảng vector hóa
import pandas as pd  # Xuất bảng lịch sử epoch, kết quả từng lớp và so sánh mô hình
import torch  # Huấn luyện mô hình PyTorch
import torch.nn as nn  # Hàm loss `CrossEntropyLoss` và base class `nn.Module`
from torch.utils.data import DataLoader, TensorDataset  # Đóng gói mini-batch

# Nhập hằng số cấu hình chung và hàm khóa seed
from src.config import (
    CLASS_NAMES,
    MODELS_DIR,
    OPTIMIZATION_OUTPUT_DIR,
    RANDOM_SEED,
    TRAINING_OUTPUT_DIR,
    set_seed,
)
from src.models import FashionMLP, count_parameters


def get_device() -> torch.device:
    """Trả về thiết bị tính toán khả dụng (`cuda` nếu có GPU NVIDIA, ngược lại là `cpu`)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_dataloaders(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 128,
    seed: int = RANDOM_SEED,
) -> tuple[DataLoader, DataLoader]:
    """
    Tạo cặp `DataLoader` cho Train và Validation với `seed` cố định để đảm bảo tái lập.

    - `train_loader`: bật `shuffle=True` với `torch.Generator` riêng khóa `seed`.
    - `val_loader`: tắt `shuffle=False` để đánh giá thứ tự mẫu cố định.
    """
    x_tr_t = torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32))
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64))
    x_va_t = torch.from_numpy(np.ascontiguousarray(x_val, dtype=np.float32))
    y_va_t = torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.int64))

    train_dataset = TensorDataset(x_tr_t, y_tr_t)
    val_dataset = TensorDataset(x_va_t, y_va_t)

    # Bộ sinh ngẫu nhiên riêng cho việc xáo trộn batch mỗi epoch
    gen = torch.Generator()
    gen.manual_seed(int(seed))

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(batch_size),
        shuffle=True,
        generator=gen,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(batch_size),
        shuffle=False,
    )
    return train_loader, val_loader


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """
    Tính bộ metric phân loại đa lớp bằng NumPy thuần (không cần scikit-learn).

    Trả về: `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`,
    bảng `per_class_df` (đủ `10` lớp) và `confusion_matrix (10 × 10)`.
    """
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"Kích thước y_true và y_pred không hợp lệ: {yt.shape} vs {yp.shape}.")

    num_classes = len(class_names)
    if yt.min() < 0 or yt.max() >= num_classes or yp.min() < 0 or yp.max() >= num_classes:
        raise ValueError(f"Nhãn phải nằm trong [0, {num_classes - 1}].")

    # Xây dựng ma trận nhầm lẫn nhanh bằng bincount (hàng = nhãn thật, cột = nhãn dự đoán)
    cm = np.bincount(
        yt * num_classes + yp,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes).astype(np.int64)

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)      # Tổng mẫu thật của từng lớp
    pred_count = cm.sum(axis=0).astype(np.float64)   # Tổng mẫu được dự đoán vào từng lớp

    # Chia an toàn tránh lỗi chia 0 nếu có lớp không xuất hiện mẫu dự đoán nào
    precision = np.divide(tp, pred_count, out=np.zeros(num_classes, dtype=np.float64), where=pred_count > 0)
    recall = np.divide(tp, support, out=np.zeros(num_classes, dtype=np.float64), where=support > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes, dtype=np.float64),
        where=(precision + recall) > 0,
    )

    total_samples = float(cm.sum())
    accuracy = float(tp.sum() / total_samples) if total_samples > 0 else 0.0

    per_class_df = pd.DataFrame(
        {
            "label": list(range(num_classes)),
            "class_name": list(class_names),
            "support": [int(s) for s in support],
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    )

    return {
        "accuracy": accuracy,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_df": per_class_df,
        "confusion_matrix": cm,
    }


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """Đánh giá mô hình ở chế độ `eval()` và `torch.no_grad()` (không cập nhật trọng số)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            # Nhân theo kích thước batch thực tế để tính đúng trung bình kể cả batch cuối lẻ
            batch_size = int(batch_x.size(0))
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = torch.argmax(logits, dim=1)
            all_true.append(batch_y.cpu().numpy())
            all_pred.append(preds.cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    metrics = compute_classification_metrics(y_true, y_pred, class_names=class_names)
    metrics["loss"] = float(total_loss / total_samples) if total_samples > 0 else 0.0
    metrics["y_true"] = y_true
    metrics["y_pred"] = y_pred
    return metrics


def _compute_l2_penalty(model: nn.Module, l2_lambda: float) -> torch.Tensor:
    """
    Tính phần phạt L2 tường minh: `l2_lambda * sum(w^2)` CHỈ trên trọng số `weight`.

    Bỏ qua toàn bộ tham số `bias` vì phạt `bias` không giúp chống overfitting mà dễ gây lệch ngưỡng.
    """
    device = next(model.parameters()).device
    if l2_lambda <= 0.0:
        return torch.tensor(0.0, device=device)

    sq_sum = torch.tensor(0.0, device=device)
    for name, param in model.named_parameters():
        if param.requires_grad and "bias" not in name:
            sq_sum = sq_sum + param.pow(2).sum()
    return float(l2_lambda) * sq_sum


def compute_weight_l2_norm(model: nn.Module) -> float:
    """Tính chuẩn Euclidean `||W||₂ = sqrt(sum(w^2))` của các trọng số (bỏ qua `bias`)."""
    with torch.no_grad():
        sq_sum = 0.0
        for name, param in model.named_parameters():
            if "bias" not in name:
                sq_sum += float(param.detach().pow(2).sum().item())
    return float(np.sqrt(sq_sum))


def _format_lambda_tag(lam: float) -> str:
    """Đổi số thực `l2_lambda` thành hậu tố tên file gọn sạch (vd: `1e-4`, `5e-4`, `1e-3`)."""
    text = f"{lam:.0e}"
    mantissa, exp = text.split("e")
    return f"{mantissa}e{int(exp)}"


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_name: str,
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    l2_lambda: float = 0.0,
    seed: int = RANDOM_SEED,
    save_dir: Path | str | None = TRAINING_OUTPUT_DIR,
    checkpoint_path: Path | str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Huấn luyện mô hình PyTorch với `CrossEntropyLoss` + `Adam` (hỗ trợ tùy chọn phạt L2 tường minh),
    lưu trọng số tốt nhất theo `val_acc`.

    Lưu ý công bằng thực nghiệm: `l2_penalty` chỉ cộng vào `total_loss` khi `backward()`,
    còn `train_loss` và `val_loss` đều ghi nhận `CrossEntropyLoss` thuần.
    """
    if float(l2_lambda) < 0.0:
        raise ValueError(f"l2_lambda phải >= 0.0, nhưng nhận {l2_lambda}.")

    set_seed(seed)
    device = get_device()
    model = model.to(device)
    param_info = count_parameters(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )

    if checkpoint_path is None and save_dir is not None:
        checkpoint_path = MODELS_DIR / f"{model_name}_best.pt"

    history_rows: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_train_acc = 0.0
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None

    if verbose:
        print(
            f"=== Huấn luyện {model_name} | device={device} | params={param_info['total']:,} | "
            f"epochs={epochs} | lr={lr} | wd={weight_decay} | l2_lambda={l2_lambda} ==="
        )

    total_start = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        epoch_start = time.perf_counter()
        model.train()

        running_loss = 0.0
        running_l2 = 0.0
        running_correct = 0
        running_samples = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            ce_loss = criterion(logits, batch_y)
            l2_penalty = _compute_l2_penalty(model, float(l2_lambda))
            total_loss = ce_loss + l2_penalty
            total_loss.backward()
            optimizer.step()

            batch_size = int(batch_x.size(0))
            running_loss += float(ce_loss.item()) * batch_size
            running_l2 += float(l2_penalty.item()) * batch_size
            running_correct += int((torch.argmax(logits, dim=1) == batch_y).sum().item())
            running_samples += batch_size

        train_loss = float(running_loss / running_samples)
        train_l2_penalty = float(running_l2 / running_samples)
        train_acc = float(running_correct / running_samples)

        # Đánh giá trên tập Validation sau mỗi epoch (CrossEntropyLoss thuần)
        val_eval = evaluate_model(model, val_loader, criterion, device)
        epoch_time = float(time.perf_counter() - epoch_start)

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_l2_penalty": train_l2_penalty,
                "train_acc": train_acc,
                "val_loss": float(val_eval["loss"]),
                "val_acc": float(val_eval["accuracy"]),
                "val_macro_f1": float(val_eval["macro_f1"]),
                "epoch_time_sec": epoch_time,
            }
        )

        # Lưu bản sao sâu trọng số tốt nhất theo Validation Accuracy (ưu tiên loss nhỏ hơn nếu hòa)
        is_better = (val_eval["accuracy"] > best_val_acc) or (
            np.isclose(val_eval["accuracy"], best_val_acc) and val_eval["loss"] < best_val_loss
        )
        if is_better:
            best_val_acc = float(val_eval["accuracy"])
            best_val_loss = float(val_eval["loss"])
            best_train_acc = train_acc
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} acc={train_acc * 100:.2f}% | "
                f"val_loss={val_eval['loss']:.4f} acc={val_eval['accuracy'] * 100:.2f}% "
                f"macro_f1={val_eval['macro_f1'] * 100:.2f}% | {epoch_time:.2f}s"
            )

    total_train_time = float(time.perf_counter() - total_start)
    history_df = pd.DataFrame(history_rows)
    avg_epoch_time = float(history_df["epoch_time_sec"].mean())

    # Nạp lại trọng số tại epoch tốt nhất và đánh giá chi tiết cuối cùng trên Validation
    assert best_state_dict is not None
    model.load_state_dict(best_state_dict)
    final_val = evaluate_model(model, val_loader, criterion, device)
    weight_l2_norm = compute_weight_l2_norm(model)

    # Lấy riêng F1 của lớp 6 (Shirt) — lớp khó nhất đã phát hiện từ EDA
    per_class_df = final_val["per_class_df"]
    shirt_row = per_class_df.loc[per_class_df["label"] == 6, "f1"]
    shirt_f1 = float(shirt_row.iloc[0]) if len(shirt_row) > 0 else float("nan")
    overfit_gap_pct = float((best_train_acc - final_val["accuracy"]) * 100.0)

    # Lưu checkpoint tốt nhất (.pt) vào thư mục `models/`
    saved_files: dict[str, str] = {}
    ckpt_str: str | None = None
    if checkpoint_path is not None:
        ckpt_path = Path(checkpoint_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": model_name,
                "model_config": getattr(model, "config", {}),
                "state_dict": best_state_dict,
                "best_epoch": int(best_epoch),
                "l2_lambda": float(l2_lambda),
                "weight_l2_norm": float(weight_l2_norm),
                "val_acc": float(final_val["accuracy"]),
                "val_loss": float(final_val["loss"]),
                "val_macro_f1": float(final_val["macro_f1"]),
                "seed": int(seed),
            },
            ckpt_path,
        )
        ckpt_str = str(ckpt_path)
        saved_files["checkpoint"] = ckpt_str

    # Lưu các báo cáo nhẹ (.csv, .json) vào `save_dir`
    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        history_path = out_dir / f"{model_name}_history.csv"
        per_class_path = out_dir / f"{model_name}_val_per_class.csv"
        summary_path = out_dir / f"{model_name}_summary.json"

        history_df.to_csv(history_path, index=False, encoding="utf-8")
        per_class_df.to_csv(per_class_path, index=False, encoding="utf-8")

        summary_payload = {
            "model_name": model_name,
            "device": str(device),
            "model_config": getattr(model, "config", {}),
            "num_parameters": int(param_info["total"]),
            "epochs": int(epochs),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "l2_lambda": float(l2_lambda),
            "weight_l2_norm": round(float(weight_l2_norm), 6),
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "train_acc_at_best": round(float(best_train_acc), 6),
            "val_acc": round(float(final_val["accuracy"]), 6),
            "val_loss": round(float(final_val["loss"]), 6),
            "val_macro_f1": round(float(final_val["macro_f1"]), 6),
            "shirt_f1": round(float(shirt_f1), 6),
            "overfit_gap_pct": round(float(overfit_gap_pct), 4),
            "avg_epoch_time_sec": round(float(avg_epoch_time), 4),
            "total_train_time_sec": round(float(total_train_time), 4),
            "checkpoint_path": ckpt_str,
        }
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, ensure_ascii=False)
            f.write("\n")

        saved_files["history_csv"] = str(history_path)
        saved_files["per_class_csv"] = str(per_class_path)
        saved_files["summary_json"] = str(summary_path)

    if verbose:
        print(
            f"  -> Best epoch={best_epoch} | Val Acc={final_val['accuracy'] * 100:.2f}% | "
            f"Val Loss={final_val['loss']:.4f} | Macro-F1={final_val['macro_f1'] * 100:.2f}% | "
            f"Shirt F1={shirt_f1 * 100:.2f}% | Gap={overfit_gap_pct:+.2f}% | "
            f"||W||₂={weight_l2_norm:.2f} | TG={total_train_time:.2f}s"
        )

    return {
        "model_name": model_name,
        "device": str(device),
        "num_parameters": int(param_info["total"]),
        "l2_lambda": float(l2_lambda),
        "weight_l2_norm": float(weight_l2_norm),
        "best_epoch": int(best_epoch),
        "train_acc_at_best": float(best_train_acc),
        "val_acc": float(final_val["accuracy"]),
        "val_loss": float(final_val["loss"]),
        "val_macro_f1": float(final_val["macro_f1"]),
        "shirt_f1": float(shirt_f1),
        "overfit_gap_pct": float(overfit_gap_pct),
        "avg_epoch_time_sec": float(avg_epoch_time),
        "total_train_time_sec": float(total_train_time),
        "history_df": history_df,
        "val_metrics": final_val,
        "checkpoint_path": ckpt_str,
        "saved_files": saved_files,
    }


def build_model_comparison_table(
    results: list[dict[str, Any]],
    save_path: Path | str | None = TRAINING_OUTPUT_DIR / "step5_model_comparison.csv",
) -> pd.DataFrame:
    """Tổng hợp bảng so sánh định lượng giữa các mô hình đã huấn luyện trên tập Validation."""
    rows: list[dict[str, Any]] = []
    for res in results:
        rows.append(
            {
                "model_name": res["model_name"],
                "num_parameters": int(res["num_parameters"]),
                "best_epoch": int(res["best_epoch"]),
                "train_acc_pct": round(res["train_acc_at_best"] * 100.0, 2),
                "val_acc_pct": round(res["val_acc"] * 100.0, 2),
                "overfit_gap_pct": round(res["overfit_gap_pct"], 2),
                "val_loss": round(res["val_loss"], 4),
                "val_macro_f1_pct": round(res["val_macro_f1"] * 100.0, 2),
                "shirt_f1_pct": round(res["shirt_f1"] * 100.0, 2),
                "avg_epoch_time_sec": round(res["avg_epoch_time_sec"], 2),
                "total_train_time_sec": round(res["total_train_time_sec"], 2),
            }
        )
    df = pd.DataFrame(rows)
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"Đã lưu bảng so sánh mô hình: {out_path}")
    return df


def _load_plain_reference_summary(
    summary_path: Path = TRAINING_OUTPUT_DIR / "mlp_v1_plain_summary.json",
    ckpt_path: Path = MODELS_DIR / "mlp_v1_plain_best.pt",
) -> dict[str, Any]:
    """Đọc mốc tham chiếu `mlp_v1_plain` từ Bước 5 và đo thật `weight_l2_norm` từ checkpoint."""
    if not summary_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy báo cáo Bước 5: {summary_path}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint Bước 5: {ckpt_path}")

    with summary_path.open("r", encoding="utf-8") as f:
        ref = json.load(f)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("model_config", ref.get("model_config", {}))
    ref_model = FashionMLP(
        input_dim=int(cfg.get("input_dim", 784)),
        hidden_dims=tuple(cfg.get("hidden_dims", (256, 128))),
        num_classes=int(cfg.get("num_classes", 10)),
        dropout=float(cfg.get("dropout", 0.0)),
        use_batchnorm=bool(cfg.get("use_batchnorm", False)),
    )
    ref_model.load_state_dict(ckpt["state_dict"])
    ref["l2_lambda"] = 0.0
    ref["weight_l2_norm"] = compute_weight_l2_norm(ref_model)
    ref["checkpoint_path"] = str(ckpt_path)
    return ref


def run_l2_optimization_experiments(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    l2_lambdas: tuple[float, ...] = (1e-4, 5e-4, 1e-3),
    epochs: int = 25,
    lr: float = 1e-3,
    batch_size: int = 128,
    hidden_dims: tuple[int, ...] = (256, 128),
    seed: int = RANDOM_SEED,
    save_dir: Path | str = OPTIMIZATION_OUTPUT_DIR,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Chạy chuỗi thí nghiệm Bước 6 (chỉ L2 thuần, không phạt bias) và chọn Best Model trên Validation.

    So sánh trực tiếp với mốc `mlp_v1_plain` (Bước 5, `l2_lambda=0.0`).
    """
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Nạp mốc tham chiếu Bước 5 (λ₂ = 0)
    plain_ref = _load_plain_reference_summary()

    # Huấn luyện lần lượt từng mức λ₂ với cùng seed và cùng thứ tự mini-batch
    l2_results: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = [plain_ref]

    for lam in l2_lambdas:
        tag = _format_lambda_tag(float(lam))
        model_name = f"mlp_l2_{tag}"
        train_loader, val_loader = create_dataloaders(
            x_train,
            y_train,
            x_val,
            y_val,
            batch_size=batch_size,
            seed=seed,
        )
        set_seed(seed)
        model = FashionMLP(
            input_dim=int(x_train.shape[1]),
            hidden_dims=hidden_dims,
            num_classes=len(CLASS_NAMES),
            dropout=0.0,
            use_batchnorm=False,
        )
        res = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            model_name=model_name,
            epochs=epochs,
            lr=lr,
            weight_decay=0.0,
            l2_lambda=float(lam),
            seed=seed,
            save_dir=out_dir,
            verbose=verbose,
        )
        l2_results.append(res)
        candidates.append(
            {
                "model_name": res["model_name"],
                "model_config": model.config,
                "num_parameters": int(res["num_parameters"]),
                "l2_lambda": float(res["l2_lambda"]),
                "weight_l2_norm": float(res["weight_l2_norm"]),
                "best_epoch": int(res["best_epoch"]),
                "train_acc_at_best": float(res["train_acc_at_best"]),
                "val_acc": float(res["val_acc"]),
                "val_loss": float(res["val_loss"]),
                "val_macro_f1": float(res["val_macro_f1"]),
                "shirt_f1": float(res["shirt_f1"]),
                "overfit_gap_pct": float(res["overfit_gap_pct"]),
                "avg_epoch_time_sec": float(res["avg_epoch_time_sec"]),
                "total_train_time_sec": float(res["total_train_time_sec"]),
                "checkpoint_path": res["checkpoint_path"],
            }
        )

    # Xây dựng bảng so sánh đủ 4 mô hình (mlp_v1_plain + 3 mức L2)
    rows: list[dict[str, Any]] = []
    for c in candidates:
        rows.append(
            {
                "model_name": c["model_name"],
                "l2_lambda": float(c["l2_lambda"]),
                "num_parameters": int(c["num_parameters"]),
                "best_epoch": int(c["best_epoch"]),
                "train_acc_pct": round(float(c["train_acc_at_best"]) * 100.0, 2),
                "val_acc_pct": round(float(c["val_acc"]) * 100.0, 2),
                "overfit_gap_pct": round(float(c["overfit_gap_pct"]), 2),
                "val_loss": round(float(c["val_loss"]), 4),
                "val_macro_f1_pct": round(float(c["val_macro_f1"]) * 100.0, 2),
                "shirt_f1_pct": round(float(c["shirt_f1"]) * 100.0, 2),
                "weight_l2_norm": round(float(c["weight_l2_norm"]), 4),
                "avg_epoch_time_sec": round(float(c["avg_epoch_time_sec"]), 2),
                "total_train_time_sec": round(float(c["total_train_time_sec"]), 2),
            }
        )
    comparison_df = pd.DataFrame(rows)
    comp_path = out_dir / "step6_l2_comparison.csv"
    comparison_df.to_csv(comp_path, index=False, encoding="utf-8")

    # Chọn Best Model khách quan trên tập Validation: Val Acc cao nhất, hòa thì chọn Val Loss thấp hơn
    best_cand = max(candidates, key=lambda c: (float(c["val_acc"]), -float(c["val_loss"])))
    best_selection: dict[str, Any] = {
        "model_name": best_cand["model_name"],
        "l2_lambda": float(best_cand["l2_lambda"]),
        "checkpoint_path": best_cand["checkpoint_path"],
        "model_config": best_cand.get("model_config", {}),
        "best_epoch": int(best_cand["best_epoch"]),
        "val_acc": round(float(best_cand["val_acc"]), 6),
        "val_loss": round(float(best_cand["val_loss"]), 6),
        "val_macro_f1": round(float(best_cand["val_macro_f1"]), 6),
        "shirt_f1": round(float(best_cand["shirt_f1"]), 6),
        "overfit_gap_pct": round(float(best_cand["overfit_gap_pct"]), 4),
        "weight_l2_norm": round(float(best_cand["weight_l2_norm"]), 6),
        "selection_criterion": "max(val_acc), tie-break min(val_loss)",
    }
    best_path = out_dir / "best_model_selection.json"
    with best_path.open("w", encoding="utf-8") as f:
        json.dump(best_selection, f, indent=2, ensure_ascii=False)
        f.write("\n")

    if verbose:
        print(f"\nĐã lưu bảng so sánh Bước 6: {comp_path}")
        print(
            f"=== Best Model chốt cho Bước 7 (Test): {best_selection['model_name']} | "
            f"Val Acc={best_selection['val_acc'] * 100:.2f}% | "
            f"Val Loss={best_selection['val_loss']:.4f} | "
            f"Macro-F1={best_selection['val_macro_f1'] * 100:.2f}% | "
            f"||W||₂={best_selection['weight_l2_norm']:.2f} ==="
        )

    return {
        "results": l2_results,
        "comparison_df": comparison_df,
        "best_model": best_selection,
        "plain_reference": plain_ref,
    }
