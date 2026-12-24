"""Module tiền xử lý dữ liệu (Bước 3.1 & Bước 3.2) bằng NumPy thuần cho đầu vào MLP.

Bao gồm:
- Loại bỏ các dòng ảnh trùng lặp chính xác 100% trước khi chia tập (chống rò rỉ dữ liệu).
- Chia Stratified Train/Validation cố định seed và kiểm chứng 0 ảnh trùng chéo.
- Xuất kết quả từng công đoạn (`step3_1_dedup`, `step3_2_split`) bằng `.npz` nén + `.json`/`.csv`.
"""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại (như `float | None`)
from __future__ import annotations

import json  # Lưu/đọc metadata dạng JSON dễ kiểm tra
from pathlib import Path  # Xử lý đường dẫn file gọn, tương thích Windows/Linux/macOS
from typing import Any  # Kiểu gợi ý cho dictionary trả về chứa nhiều kiểu giá trị

import numpy as np  # Xử lý mảng số vector hóa (không phụ thuộc scikit-learn/torch)
import pandas as pd  # Tạo bảng thống kê phân bố 10 lớp sau khi chia tập

# Nhập hằng số cấu hình dùng chung từ `src/config.py`
from src.config import (
    CLASS_NAMES,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
    NUM_FEATURES,
    RANDOM_SEED,
)


def _write_json(data: dict[str, Any], path: Path) -> Path:
    """Hàm nội bộ: tự tạo thư mục cha và ghi dictionary ra file JSON UTF-8 dễ đọc."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


def _count_cross_overlap(images_a: np.ndarray, images_b: np.ndarray) -> int:
    """Hàm nội bộ: đếm số ảnh trùng nhau chính xác 100% giữa hai tập dữ liệu."""
    flat_a = flatten_images(images_a, dtype=np.asarray(images_a).dtype)
    flat_b = flatten_images(images_b, dtype=np.asarray(images_b).dtype)
    if flat_a.dtype != flat_b.dtype:
        raise ValueError(f"Hai tập ảnh phải cùng dtype để kiểm tra trùng chéo: {flat_a.dtype} vs {flat_b.dtype}.")

    row_byte_dtype = np.dtype((np.void, flat_a.shape[1] * flat_a.dtype.itemsize))
    bytes_a = np.ascontiguousarray(flat_a).view(row_byte_dtype).ravel()
    bytes_b = np.ascontiguousarray(flat_b).view(row_byte_dtype).ravel()
    return int(np.intersect1d(bytes_a, bytes_b).size)


def flatten_images(
    images: np.ndarray,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """
    Duỗi phẳng và chuẩn hóa kiểu dữ liệu mảng ảnh về shape `(N, 784)` liên tục trong bộ nhớ.

    Hỗ trợ cả đầu vào dạng phẳng `(N, 784)` lẫn dạng ảnh 2D `(N, 28, 28)` để khớp với
    tầng đầu vào `Linear(784, ...)` của mô hình MLP.
    """
    # Chuyển sang ndarray để kiểm tra shape nhất quán
    arr = np.asarray(images)

    # Kiểm tra mảng không rỗng (cần ít nhất 1 ảnh)
    if arr.ndim < 2 or arr.shape[0] == 0:
        raise ValueError(f"Mảng ảnh rỗng hoặc sai số chiều: shape={arr.shape}.")

    # Kiểm tra đúng định dạng phẳng (N, 784) hoặc dạng lưới ảnh (N, 28, 28)
    if arr.ndim == 2:
        if arr.shape[1] != NUM_FEATURES:
            raise ValueError(
                f"Mảng ảnh 2D phải có đúng {NUM_FEATURES} cột pixel, nhưng nhận shape={arr.shape}."
            )
        reshaped = arr
    elif arr.ndim == 3:
        if arr.shape[1:] != (IMAGE_HEIGHT, IMAGE_WIDTH):
            raise ValueError(
                f"Mảng ảnh 3D phải có kích thước ({IMAGE_HEIGHT}, {IMAGE_WIDTH}), "
                f"nhưng nhận shape={arr.shape}."
            )
        # Duỗi phẳng từng ảnh 28x28 thành vector 784 phần tử theo thứ tự hàng
        reshaped = arr.reshape(arr.shape[0], NUM_FEATURES)
    else:
        raise ValueError(
            f"Mảng ảnh chỉ hỗ trợ 2D (N, {NUM_FEATURES}) hoặc 3D (N, {IMAGE_HEIGHT}, {IMAGE_WIDTH}), "
            f"nhưng nhận ndim={arr.ndim}, shape={arr.shape}."
        )

    # Ép kiểu sang dtype yêu cầu và đảm bảo vùng nhớ liên tục (contiguous)
    flat = np.ascontiguousarray(reshaped, dtype=dtype)

    # Chặn các giá trị NaN hoặc Inf trước khi đưa vào mô hình
    if not np.isfinite(flat).all():
        raise ValueError("Phát hiện giá trị NaN hoặc Inf trong dữ liệu ảnh sau khi duỗi phẳng.")

    return flat


def remove_exact_duplicates(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    save_dir: Path | str | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Loại bỏ các dòng ảnh trùng lặp chính xác 100% từng pixel và kiểm tra xung đột nhãn.

    Giữ lại lần xuất hiện đầu tiên theo đúng thứ tự gốc; thực hiện trước khi chia Train/Val
    để tránh cùng 1 ảnh lọt đồng thời vào cả tập huấn luyện và tập kiểm định.
    Nếu truyền `save_dir`, lưu kèm `train_dedup.npz`, `dedup_summary.json` và
    `removed_duplicates_by_class.csv`.
    """
    images_arr = np.asarray(images)
    labels_arr = np.asarray(labels)

    # Kiểm tra tính nhất quán số lượng mẫu giữa ảnh và nhãn
    if images_arr.shape[0] == 0 or labels_arr.ndim != 1 or images_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError(
            f"Kích thước ảnh và nhãn không khớp hoặc rỗng: images={images_arr.shape}, labels={labels_arr.shape}."
        )

    # Duỗi phẳng tạm (giữ nguyên dtype gốc để so khớp byte chính xác tuyệt đối)
    flat = flatten_images(images_arr, dtype=images_arr.dtype)
    num_samples = int(flat.shape[0])

    # Xem mỗi hàng 784 pixel như một chuỗi byte liền kề duy nhất (np.void) để tìm trùng siêu nhanh
    row_byte_dtype = np.dtype((np.void, flat.shape[1] * flat.dtype.itemsize))
    row_views = np.ascontiguousarray(flat).view(row_byte_dtype).ravel()

    # Tìm các mẫu duy nhất, vị trí xuất hiện đầu tiên, chỉ số nhóm và số lần lặp
    _, first_indices, inverse_indices, counts = np.unique(
        row_views,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )

    # Kiểm tra xem có nhóm ảnh giống hệt nhau nào nhưng lại mang nhãn khác nhau không
    conflict_groups = 0
    dup_group_ids = np.flatnonzero(counts > 1)
    for group_id in dup_group_ids:
        member_labels = labels_arr[inverse_indices == group_id]
        if np.unique(member_labels).size > 1:
            conflict_groups += 1

    if conflict_groups > 0:
        raise ValueError(
            f"Phát hiện {conflict_groups} nhóm ảnh giống hệt nhau nhưng xung đột nhãn. "
            "Cần rà soát thủ công trước khi loại trùng."
        )

    # Sắp xếp lại chỉ số giữ lại để bảo toàn thứ tự gốc trong file dữ liệu
    keep_indices = np.sort(first_indices)
    keep_mask = np.zeros(num_samples, dtype=bool)
    keep_mask[keep_indices] = True
    removed_indices = np.flatnonzero(~keep_mask)

    # Đếm số dòng bị loại theo từng lớp nhãn (0..9)
    removed_per_class: dict[int, int] = {}
    for cls_id in range(len(class_names)):
        removed_per_class[cls_id] = int(np.sum(labels_arr[removed_indices] == cls_id))

    # Lọc trên mảng gốc để giữ nguyên cấu trúc chiều (N, 784) hoặc (N, 28, 28)
    clean_images = images_arr[keep_indices]
    clean_labels = labels_arr[keep_indices]

    removed_indices_list = [int(i) for i in removed_indices]
    summary: dict[str, Any] = {
        "original_count": num_samples,
        "unique_count": int(len(keep_indices)),
        "removed_count": int(len(removed_indices)),
        "label_conflicts": 0,
        "removed_per_class": removed_per_class,
        "removed_per_class_named": {
            f"{cls_id}: {class_names[cls_id]}": cnt
            for cls_id, cnt in removed_per_class.items()
            if cnt > 0
        },
        "removed_indices": removed_indices_list,
    }

    if verbose:
        print("=== Bước 3.1: Loại bỏ dòng trùng lặp chính xác ===")
        print(
            f"Số mẫu: {summary['original_count']:,} → {summary['unique_count']:,} "
            f"(đã loại {summary['removed_count']:,} dòng trùng, {summary['label_conflicts']} xung đột nhãn)"
        )
        if summary["removed_per_class_named"]:
            detail = ", ".join(
                f"{name}={cnt}" for name, cnt in summary["removed_per_class_named"].items()
            )
            print(f"Phân bố dòng bị loại: {detail}")

    # Lưu kết quả Bước 3.1 ra đĩa nếu người dùng chỉ định `save_dir`
    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        npz_path = out_dir / "train_dedup.npz"
        json_path = out_dir / "dedup_summary.json"
        csv_path = out_dir / "removed_duplicates_by_class.csv"

        # Lưu mảng nén kèm chỉ số giữ/loại để truy vết được từng dòng gốc
        np.savez_compressed(
            npz_path,
            images=clean_images,
            labels=clean_labels,
            keep_indices=keep_indices.astype(np.int64),
            removed_indices=removed_indices.astype(np.int64),
        )

        # Xuất bảng CSV số dòng bị loại cho đủ 10 lớp 0..9
        by_class_df = pd.DataFrame(
            [
                {
                    "label": int(cls_id),
                    "class_name": class_names[cls_id],
                    "removed_count": int(removed_per_class[cls_id]),
                }
                for cls_id in range(len(class_names))
            ]
        )
        by_class_df.to_csv(csv_path, index=False, encoding="utf-8")

        # Xuất tóm tắt JSON (ép khóa int của dict sang str cho chuẩn JSON)
        json_payload: dict[str, Any] = {
            "original_count": int(summary["original_count"]),
            "unique_count": int(summary["unique_count"]),
            "removed_count": int(summary["removed_count"]),
            "label_conflicts": int(summary["label_conflicts"]),
            "removed_per_class": {str(k): int(v) for k, v in removed_per_class.items()},
            "removed_per_class_named": dict(summary["removed_per_class_named"]),
            "removed_indices": removed_indices_list,
        }
        _write_json(json_payload, json_path)

        summary["saved_files"] = {
            "npz": str(npz_path),
            "summary_json": str(json_path),
            "by_class_csv": str(csv_path),
        }
        if verbose:
            print(f"Đã lưu đầu ra Bước 3.1 tại: {out_dir}")

    return clean_images, clean_labels, summary


def stratified_train_val_split(
    images: np.ndarray,
    labels: np.ndarray,
    val_ratio: float = 0.2,
    seed: int = RANDOM_SEED,
    class_names: tuple[str, ...] = CLASS_NAMES,
    save_dir: Path | str | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Chia dữ liệu theo phương pháp phân tầng (Stratified Split) giữ nguyên tỷ lệ từng lớp.

    Cố định `seed` để mọi lần chạy lại đều tạo ra cùng một cặp tập Train / Validation.
    Nếu truyền `save_dir`, lưu kèm `train_val_split_raw.npz`, `class_distribution.csv`
    và `split_summary.json`.
    """
    # Kiểm tra hợp lệ tham số tỷ lệ tập Validation
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio phải nằm trong khoảng (0, 1), nhưng nhận {val_ratio}.")

    images_arr = np.asarray(images)
    labels_arr = np.asarray(labels)
    if images_arr.shape[0] == 0 or labels_arr.ndim != 1 or images_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError(
            f"Kích thước ảnh và nhãn không khớp hoặc rỗng: images={images_arr.shape}, labels={labels_arr.shape}."
        )

    # Bộ sinh số ngẫu nhiên độc lập để không làm ảnh hưởng trạng thái random toàn cục
    rng = np.random.default_rng(seed)

    train_index_chunks: list[np.ndarray] = []
    val_index_chunks: list[np.ndarray] = []
    dist_rows: list[dict[str, Any]] = []

    unique_classes = np.unique(labels_arr)
    for cls_id in unique_classes:
        cls_int = int(cls_id)
        cls_indices = np.flatnonzero(labels_arr == cls_id)
        cls_total = int(len(cls_indices))

        # Xáo trộn ngẫu nhiên các chỉ số của riêng lớp hiện tại
        perm = rng.permutation(cls_indices)

        # Tính số mẫu cho Validation (đảm bảo cả Train và Val đều có ít nhất 1 mẫu ở mỗi lớp)
        n_val = int(round(cls_total * val_ratio))
        if n_val < 1 or n_val >= cls_total:
            raise ValueError(
                f"Lớp {cls_int} chỉ có {cls_total} mẫu, không thể chia theo val_ratio={val_ratio}."
            )

        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
        val_index_chunks.append(val_idx)
        train_index_chunks.append(train_idx)

        cls_name = class_names[cls_int] if 0 <= cls_int < len(class_names) else f"Class {cls_int}"
        n_train = int(len(train_idx))
        dist_rows.append(
            {
                "label": cls_int,
                "class_name": cls_name,
                "total_count": cls_total,
                "train_count": n_train,
                "val_count": n_val,
                "train_ratio_pct": round(n_train / cls_total * 100.0, 2),
                "val_ratio_pct": round(n_val / cls_total * 100.0, 2),
            }
        )

    # Gộp tất cả các lớp rồi xáo trộn lại toàn bộ Train và Val để tránh gom cụm theo nhãn
    train_indices = rng.permutation(np.concatenate(train_index_chunks))
    val_indices = rng.permutation(np.concatenate(val_index_chunks))

    x_train = images_arr[train_indices]
    y_train = labels_arr[train_indices]
    x_val = images_arr[val_indices]
    y_val = labels_arr[val_indices]

    # Kiểm chứng tự động số ảnh trùng chéo giữa tập Train và Validation
    cross_overlap_count = _count_cross_overlap(x_train, x_val)

    total_samples = int(images_arr.shape[0])
    train_samples = int(len(train_indices))
    val_samples = int(len(val_indices))
    val_ratio_actual = float(val_samples / total_samples)

    class_distribution_df = pd.DataFrame(dist_rows)
    split_summary: dict[str, Any] = {
        "total_samples": total_samples,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "val_ratio_requested": float(val_ratio),
        "val_ratio_actual": val_ratio_actual,
        "seed": int(seed),
        "num_classes": int(len(unique_classes)),
        "cross_overlap_count": int(cross_overlap_count),
        "class_distribution_df": class_distribution_df,
    }

    if verbose:
        print("=== Bước 3.2: Chia Stratified Train / Validation ===")
        print(
            f"Train: {train_samples:,} mẫu ({train_samples / total_samples * 100:.2f}%) | "
            f"Val: {val_samples:,} mẫu ({val_ratio_actual * 100:.2f}%) | "
            f"seed={seed} | số lớp={len(unique_classes)}/{NUM_CLASSES} | "
            f"trùng chéo={cross_overlap_count}"
        )

    # Lưu kết quả Bước 3.2 ra đĩa nếu người dùng chỉ định `save_dir`
    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        npz_path = out_dir / "train_val_split_raw.npz"
        csv_path = out_dir / "class_distribution.csv"
        json_path = out_dir / "split_summary.json"

        np.savez_compressed(
            npz_path,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
        )
        class_distribution_df.to_csv(csv_path, index=False, encoding="utf-8")

        json_payload = {
            "total_samples": int(total_samples),
            "train_samples": int(train_samples),
            "val_samples": int(val_samples),
            "val_ratio_requested": float(val_ratio),
            "val_ratio_actual": float(val_ratio_actual),
            "seed": int(seed),
            "num_classes": int(len(unique_classes)),
            "cross_overlap_count": int(cross_overlap_count),
        }
        _write_json(json_payload, json_path)

        split_summary["saved_files"] = {
            "npz": str(npz_path),
            "distribution_csv": str(csv_path),
            "summary_json": str(json_path),
        }
        if verbose:
            print(f"Đã lưu đầu ra Bước 3.2 tại: {out_dir}")

    return x_train, y_train, x_val, y_val, split_summary
