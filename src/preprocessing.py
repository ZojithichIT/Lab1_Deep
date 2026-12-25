"""Module tiền xử lý dữ liệu (Bước 3 & Bước 4) bằng NumPy thuần cho đầu vào MLP.

Bao gồm:
- Loại bỏ các dòng ảnh trùng lặp chính xác 100% trước khi chia tập (chống rò rỉ dữ liệu).
- Chia Stratified Train/Validation cố định seed.
- Duỗi phẳng ảnh về (N, 784) float32 và chuẩn hóa Min-Max (`X / 255.0 → [0.0, 1.0]`).
- Xuất và nạp lại kết quả từng công đoạn (`step3_1_dedup`, `step3_2_split`, `step4_scaled`)
  bằng định dạng `.npz` nén + báo cáo `.json`/`.csv`.
"""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại (như `float | None`)
from __future__ import annotations

import json  # Lưu/đọc metadata và tham số PixelScaler dạng JSON dễ kiểm tra
from pathlib import Path  # Xử lý đường dẫn file gọn, tương thích Windows/Linux/macOS
from typing import Any  # Kiểu gợi ý cho dictionary trả về chứa nhiều kiểu giá trị

import numpy as np  # Xử lý mảng số vector hóa (không phụ thuộc scikit-learn/torch)
import pandas as pd  # Tạo bảng thống kê phân bố 10 lớp và bảng so sánh scaling

# Nhập hằng số cấu hình dùng chung từ `src/config.py`
from src.config import (
    CLASS_NAMES,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
    NUM_FEATURES,
    PREPROCESSING_OUTPUT_DIR,
    RANDOM_SEED,
)

# Phương pháp chuẩn hóa pixel được hỗ trợ (dựa trên EDA: chỉ dùng Min-Max X / 255.0)
SUPPORTED_SCALING_METHODS: tuple[str, ...] = ("minmax",)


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


class PixelScaler:
    """
    Bộ chuẩn hóa cường độ pixel Min-Max (`X / 255.0 → [0.0, 1.0]`) đầu vào cho MLP.

    Nguyên tắc chống rò rỉ dữ liệu: bắt buộc gọi `.fit(x_train)` để kiểm chứng dải pixel
    trên riêng tập Train, sau đó chỉ dùng `.transform(...)` cho Validation và Test.
    """

    def __init__(self, method: str = "minmax") -> None:
        if method not in SUPPORTED_SCALING_METHODS:
            raise ValueError(
                f"Phương pháp scaling '{method}' không được hỗ trợ. "
                f"Chỉ chấp nhận: {SUPPORTED_SCALING_METHODS}."
            )
        self.method: str = method
        self.scale_factor_: float | None = None
        self.is_fitted_: bool = False

    def fit(self, images: np.ndarray) -> PixelScaler:
        """Kiểm chứng dải pixel [0, 255] CHỈ từ tập Train và thiết lập hệ số chia 255.0."""
        flat = flatten_images(images, dtype=np.float64)
        min_val = float(flat.min())
        max_val = float(flat.max())
        if min_val < 0.0 or max_val > 255.0:
            raise ValueError(
                f"Min-Max scaling chia 255.0 yêu cầu pixel trong [0, 255], "
                f"nhưng nhận [{min_val:.4f}, {max_val:.4f}]."
            )
        self.scale_factor_ = 255.0
        self.is_fitted_ = True
        return self

    def transform(self, images: np.ndarray) -> np.ndarray:
        """Duỗi phẳng sang `(N, 784)` và chuẩn hóa về `[0.0, 1.0]` kiểu `float32`."""
        if not self.is_fitted_:
            raise RuntimeError(
                "PixelScaler chưa được fit trên tập Train. Hãy gọi .fit(x_train) trước."
            )

        # Tính toán ở float64 trước khi ép về float32 cho PyTorch MLP
        flat = flatten_images(images, dtype=np.float64)
        assert self.scale_factor_ is not None
        scaled = flat / self.scale_factor_

        return np.ascontiguousarray(scaled, dtype=np.float32)

    def fit_transform(self, images: np.ndarray) -> np.ndarray:
        """Kết hợp fit trên tập Train và biến đổi ngay tập Train."""
        return self.fit(images).transform(images)

    def get_params(self) -> dict[str, Any]:
        """Trả về thông số chuẩn hóa để ghi log hoặc kiểm chứng tái lập."""
        return {
            "method": self.method,
            "is_fitted": self.is_fitted_,
            "scale_factor": self.scale_factor_,
        }

    def save(self, json_path: Path | str) -> Path:
        """Lưu tham số chuẩn hóa đã fit ra file JSON để tái sử dụng cho tập Test ở Bước 7."""
        if not self.is_fitted_:
            raise RuntimeError("Không thể lưu PixelScaler khi chưa gọi .fit(x_train).")
        return _write_json(self.get_params(), Path(json_path))

    @classmethod
    def load(cls, json_path: Path | str) -> PixelScaler:
        """Khôi phục đối tượng `PixelScaler` đã fit từ file JSON."""
        path = Path(json_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file tham số scaler: {path}")

        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        if data.get("is_fitted") is not True:
            raise ValueError(f"File tham số scaler không ở trạng thái đã fit: {path}")

        scaler = cls(method=data["method"])
        scaler.scale_factor_ = (
            float(data["scale_factor"]) if data.get("scale_factor") is not None else None
        )
        scaler.is_fitted_ = True
        return scaler


def save_scaled_outputs(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    scaler: PixelScaler,
    save_dir: Path | str,
) -> dict[str, str]:
    """Lưu mảng Train/Val đã duỗi phẳng & chuẩn hóa (`.npz`) kèm tham số `scaler` (`.json`)."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / f"mlp_data_{scaler.method}.npz"
    scaler_path = out_dir / f"scaler_{scaler.method}.json"

    np.savez_compressed(
        npz_path,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
    )
    scaler.save(scaler_path)

    return {
        "npz": str(npz_path),
        "scaler_json": str(scaler_path),
    }


def prepare_mlp_data(
    images: np.ndarray,
    labels: np.ndarray,
    val_ratio: float = 0.2,
    scaling_method: str = "minmax",
    drop_duplicates: bool = True,
    seed: int = RANDOM_SEED,
    save_outputs: bool = False,
    output_dir: Path | str = PREPROCESSING_OUTPUT_DIR,
    save_intermediate: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Pipeline tiền xử lý trọn gói chuẩn chống Data Leakage cho mô hình MLP.

    Thứ tự bắt buộc:
        1. Loại bỏ dòng trùng lặp chính xác trong tập Train (nếu `drop_duplicates=True`).
        2. Chia Stratified Train / Validation theo `val_ratio` và `seed`.
        3. Duỗi phẳng sang `(N, 784)` float32, fit `PixelScaler` CHỈ trên Train, rồi transform Val.
        4. Ép kiểu nhãn sang `int64` để khớp yêu cầu `CrossEntropyLoss` của PyTorch.

    Khi `save_outputs=True`, tự động lưu đầu ra vào `output_dir`:
        - `step3_1_dedup/` (nếu `save_intermediate=True` và `drop_duplicates=True`)
        - `step3_2_split/` (nếu `save_intermediate=True`)
        - `step4_scaled/` (`mlp_data_<method>.npz` và `scaler_<method>.json`)
    """
    base_dir = Path(output_dir)
    dedup_dir = (base_dir / "step3_1_dedup") if (save_outputs and save_intermediate) else None
    split_dir = (base_dir / "step3_2_split") if (save_outputs and save_intermediate) else None
    scaled_dir = (base_dir / "step4_scaled") if save_outputs else None

    # Bước 1: Khử trùng lặp chính xác trước khi chia tập
    if drop_duplicates:
        clean_images, clean_labels, dedup_summary = remove_exact_duplicates(
            images, labels, save_dir=dedup_dir, verbose=verbose
        )
    else:
        clean_images = np.asarray(images)
        clean_labels = np.asarray(labels)
        dedup_summary = {
            "original_count": int(clean_images.shape[0]),
            "unique_count": int(clean_images.shape[0]),
            "removed_count": 0,
            "label_conflicts": 0,
            "removed_per_class": {},
            "removed_per_class_named": {},
            "removed_indices": [],
        }

    # Bước 2: Chia Stratified Train / Validation
    x_train_raw, y_train_raw, x_val_raw, y_val_raw, split_summary = stratified_train_val_split(
        clean_images,
        clean_labels,
        val_ratio=val_ratio,
        seed=seed,
        save_dir=split_dir,
        verbose=verbose,
    )

    # Bước 3: Duỗi phẳng (N, 784) float32 & chuẩn hóa (fit duy nhất trên Train)
    scaler = PixelScaler(method=scaling_method)
    x_train = scaler.fit_transform(x_train_raw)
    x_val = scaler.transform(x_val_raw)

    # Bước 4: Ép kiểu nhãn sang int64 (chuẩn của PyTorch nn.CrossEntropyLoss)
    y_train = np.ascontiguousarray(y_train_raw, dtype=np.int64)
    y_val = np.ascontiguousarray(y_val_raw, dtype=np.int64)

    scaling_params = scaler.get_params()
    saved_files: dict[str, Any] = {}

    if scaled_dir is not None:
        if "saved_files" in dedup_summary:
            saved_files["step3_1_dedup"] = dedup_summary["saved_files"]
        if "saved_files" in split_summary:
            saved_files["step3_2_split"] = split_summary["saved_files"]
        saved_files["step4_scaled"] = save_scaled_outputs(
            x_train, y_train, x_val, y_val, scaler, scaled_dir
        )

    if verbose:
        print(f"=== Bước 4: Duỗi phẳng & Chuẩn hóa đầu vào MLP (method='{scaling_method}') ===")
        print(
            f"  - X_train: shape={x_train.shape}, dtype={x_train.dtype}, "
            f"min={x_train.min():.4f}, max={x_train.max():.4f}, "
            f"mean={x_train.mean():.4f}, std={x_train.std():.4f}"
        )
        print(
            f"  - X_val  : shape={x_val.shape}, dtype={x_val.dtype}, "
            f"min={x_val.min():.4f}, max={x_val.max():.4f}, "
            f"mean={x_val.mean():.4f}, std={x_val.std():.4f}"
        )
        print(
            f"  - y_train: shape={y_train.shape}, dtype={y_train.dtype} | "
            f"y_val: shape={y_val.shape}, dtype={y_val.dtype}"
        )
        if scaled_dir is not None:
            print(f"  - Đã lưu đầu ra Bước 4 tại: {scaled_dir}")
        print("  - Lưu ý: Tập Test giữ nguyên, chỉ gọi scaler.transform(x_test_raw) ở Bước 7.")

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "scaler": scaler,
        "dedup_summary": dedup_summary,
        "split_summary": split_summary,
        "scaling_params": scaling_params,
        "saved_files": saved_files,
    }


def load_prepared_mlp_data(
    method: str = "minmax",
    output_dir: Path | str = PREPROCESSING_OUTPUT_DIR,
) -> dict[str, Any]:
    """
    Nạp lại dữ liệu Train/Val đã chuẩn hóa (`.npz`) và `PixelScaler` (`.json`) từ đĩa.

    Giúp Bước 5 (Training) dùng trực tiếp dữ liệu sạch mà không phải đọc lại file CSV gốc.
    """
    if method not in SUPPORTED_SCALING_METHODS:
        raise ValueError(
            f"Phương pháp scaling '{method}' không được hỗ trợ. "
            f"Chỉ chấp nhận: {SUPPORTED_SCALING_METHODS}."
        )

    scaled_dir = Path(output_dir) / "step4_scaled"
    npz_path = scaled_dir / f"mlp_data_{method}.npz"
    scaler_path = scaled_dir / f"scaler_{method}.json"

    if not npz_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu đã chuẩn hóa: {npz_path}")

    # Dùng context manager `with` để giải phóng file handle ngay trên Windows
    with np.load(npz_path) as data:
        x_train = np.array(data["x_train"], copy=True)
        y_train = np.array(data["y_train"], copy=True)
        x_val = np.array(data["x_val"], copy=True)
        y_val = np.array(data["y_val"], copy=True)

    scaler = PixelScaler.load(scaler_path)
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "scaler": scaler,
        "scaling_params": scaler.get_params(),
    }
