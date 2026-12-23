"""Module thống kê và kiểm tra cấu trúc (EDA stats) cho dữ liệu Fashion-MNIST."""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại (như `Path | str`)
from __future__ import annotations

import csv  # Đọc dòng tiêu đề (header) thô để không bị pandas tự đổi tên cột trùng
from collections import Counter  # Đếm tần suất xuất hiện của từng tên cột
from pathlib import Path  # Xử lý đường dẫn file gọn, tương thích đa hệ điều hành
from typing import Any  # Kiểu gợi ý cho dictionary chứa nhiều kiểu giá trị

import numpy as np  # Tính toán mảng số vector hóa (thống kê pixel, trùng lặp, cosine similarity)
import pandas as pd  # Đọc một vài dòng mẫu để kiểm tra kiểu dữ liệu từng cột

# Nhập các hằng số dùng chung từ `src/config.py`
from src.config import (
    CLASS_NAMES,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
    NUM_FEATURES,
    TRAIN_CSV_PATH,
)

# Danh sách 785 cột chuẩn theo đúng thứ tự: `label`, sau đó là `pixel1`..`pixel784`
EXPECTED_COLUMNS: tuple[str, ...] = (
    "label",
    *(f"pixel{i}" for i in range(1, NUM_FEATURES + 1)),
)


def _format_column_preview(columns: list[str], max_items: int = 10) -> str:
    """Hàm nội bộ: hiển thị gọn tối đa `max_items` tên cột đầu tiên để dễ đọc khi báo lỗi."""
    if len(columns) <= max_items:
        return str(columns)
    preview = ", ".join(repr(col) for col in columns[:max_items])
    return f"[{preview}, ... (+{len(columns) - max_items} cột khác)]"


def _format_edge_columns(columns: list[str], head: int = 5, tail: int = 4) -> str:
    """Hàm nội bộ: hiển thị gọn các cột đầu và cột cuối thay vì in toàn bộ 785 cột."""
    if len(columns) <= head + tail:
        return str(columns)
    head_text = ", ".join(repr(col) for col in columns[:head])
    tail_text = ", ".join(repr(col) for col in columns[-tail:])
    return f"[{head_text}, ..., {tail_text}]"


def check_csv_schema(
    csv_path: Path | str = TRAIN_CSV_PATH,
    sample_rows: int = 5,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Kiểm tra nhanh cấu trúc (schema) của file CSV Fashion-MNIST theo 5 tiêu chí.

    Hàm chỉ đọc dòng header thô và `sample_rows` dòng dữ liệu đầu tiên để tiết kiệm thời gian
    và bộ nhớ (không nạp toàn bộ file CSV vào RAM). Việc kiểm tra chất lượng toàn bộ tập dữ liệu
    (NaN, dải giá trị, trùng lặp dòng...) sẽ do các hàm EDA khác đảm nhiệm.

    Tham số:
        csv_path: Đường dẫn tới file CSV cần kiểm tra (mặc định là tập train).
        sample_rows: Số dòng dữ liệu đầu tiên cần đọc thử để kiểm tra kiểu số nguyên (phải > 0).
        verbose: Nếu True, in báo cáo tóm tắt PASS/FAIL cho từng tiêu chí ra màn hình.

    Trả về:
        Dictionary chứa trạng thái tổng hợp (`is_valid`), kết quả từng tiêu chí (`checks`)
        và danh sách chi tiết các cột bị lỗi (nếu có).
    """
    # Bước 1: Kiểm tra tính hợp lệ của tham số và sự tồn tại của file trên ổ cứng
    if sample_rows <= 0:
        raise ValueError("sample_rows phải lớn hơn 0.")

    file_path = Path(csv_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {file_path}")

    # Bước 2: Đọc dòng header thô bằng `csv.reader` (dùng `utf-8-sig` để tự bỏ BOM nếu có)
    # Lý do không dùng cột từ pandas: pandas tự đổi tên cột trùng thành `pixel1.1`, làm sót lỗi
    with file_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.reader(csv_file)
        raw_columns: list[str] = next(reader, [])

    # Tìm các tên cột bị lặp lại trên header bằng Counter
    column_counts = Counter(raw_columns)
    duplicate_columns = [col for col, count in column_counts.items() if count > 1]

    # Bước 3: Đọc `sample_rows` dòng mẫu (không ép sẵn dtype=uint8 để phát hiện đúng cột sai kiểu)
    try:
        sample_df = pd.read_csv(file_path, nrows=sample_rows, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        # Trường hợp file rỗng 0 byte: đặt bảng rỗng để báo FAIL có kiểm soát thay vì crash
        sample_df = pd.DataFrame()

    # Bước 4: Kiểm tra lần lượt 5 tiêu chí schema
    file_non_empty = len(raw_columns) > 0 and not sample_df.empty
    exact_column_count = len(raw_columns) == len(EXPECTED_COLUMNS)
    no_duplicate_columns = len(raw_columns) > 0 and len(duplicate_columns) == 0
    exact_column_names_and_order = raw_columns == list(EXPECTED_COLUMNS)

    # Nếu không có dòng dữ liệu mẫu thì đánh dấu FAIL nhưng để trống danh sách cột lỗi kiểu
    # để tránh liệt kê nhầm toàn bộ 785 cột khi nguyên nhân thực tế là file thiếu dữ liệu
    if sample_df.empty:
        non_integer_columns: list[str] = []
        sample_integer_dtypes = False
    else:
        non_integer_columns = [
            col
            for col in sample_df.columns
            if not pd.api.types.is_integer_dtype(sample_df[col].dtype)
        ]
        sample_integer_dtypes = len(non_integer_columns) == 0

    # Bước 5: Tìm danh sách cột thiếu và cột thừa (loại trùng nhưng vẫn giữ thứ tự gốc)
    expected_set = set(EXPECTED_COLUMNS)
    raw_set = set(raw_columns)
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in raw_set]
    unexpected_columns = list(
        dict.fromkeys(col for col in raw_columns if col not in expected_set)
    )

    # Gom trạng thái 5 tiêu chí vào dictionary và tính kết luận tổng
    checks: dict[str, bool] = {
        "file_non_empty": file_non_empty,
        "exact_column_count": exact_column_count,
        "no_duplicate_columns": no_duplicate_columns,
        "exact_column_names_and_order": exact_column_names_and_order,
        "sample_integer_dtypes": sample_integer_dtypes,
    }
    is_valid = all(checks.values())

    # Lưu lại kiểu dữ liệu mẫu của từng cột để phục vụ bảng/biểu đồ trực quan hóa
    column_dtypes: dict[str, str] = (
        {}
        if sample_df.empty
        else {col: str(dtype) for col, dtype in sample_df.dtypes.items()}
    )

    report: dict[str, Any] = {
        "file_path": str(file_path),
        "is_valid": is_valid,
        "num_columns": len(raw_columns),
        "expected_num_columns": len(EXPECTED_COLUMNS),
        "sample_rows_checked": int(len(sample_df)),
        "checks": checks,
        "missing_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "duplicate_columns": duplicate_columns,
        "non_integer_columns": non_integer_columns,
        "columns": raw_columns,
        "column_dtypes": column_dtypes,
        "sample_df": sample_df,
    }

    # Bước 6: In báo cáo tóm tắt dễ đọc nếu người gọi bật `verbose=True`
    if verbose:
        print(f"=== CSV Schema Check: {file_path.name} ===")
        print(f"Số cột            : {report['num_columns']} / {report['expected_num_columns']}")
        print(f"Các cột (đầu/cuối): {_format_edge_columns(raw_columns)}")
        print(f"Số dòng mẫu kiểm  : {report['sample_rows_checked']}")
        print("Chi tiết 5 tiêu chí:")
        for check_name, passed in checks.items():
            status_text = "PASS" if passed else "FAIL"
            print(f"  - [{status_text}] {check_name}")
        print(f"Schema hợp lệ     : {is_valid}")

        # In thêm chi tiết lỗi (có giới hạn số lượng cột hiển thị để log gọn)
        if missing_columns:
            print(f"  * Cột bị thiếu      : {_format_column_preview(missing_columns)}")
        if unexpected_columns:
            print(f"  * Cột ngoài chuẩn   : {_format_column_preview(unexpected_columns)}")
        if duplicate_columns:
            print(f"  * Cột trùng tên     : {_format_column_preview(duplicate_columns)}")
        if non_integer_columns:
            print(f"  * Cột sai kiểu int  : {_format_column_preview(non_integer_columns)}")

    return report


def build_schema_summary_table(schema_report: dict[str, Any]) -> pd.DataFrame:
    """
    Chuyển kết quả `check_csv_schema()` thành bảng DataFrame tóm tắt 5 tiêu chí.

    Bảng trả về gồm 5 dòng × 4 cột (`Tiêu chí`, `Mô tả`, `Trạng thái`, `Chi tiết`),
    giúp hiển thị rõ ràng trong notebook mà không làm rối logic kiểm tra schema.
    """
    checks = schema_report["checks"]
    sample_rows = schema_report["sample_rows_checked"]
    num_columns = schema_report["num_columns"]
    expected_num_columns = schema_report["expected_num_columns"]
    missing_columns = schema_report["missing_columns"]
    unexpected_columns = schema_report["unexpected_columns"]
    duplicate_columns = schema_report["duplicate_columns"]
    non_integer_columns = schema_report["non_integer_columns"]

    # Xây dựng nội dung cột `Chi tiết` cho tiêu chí kiểm tra tên và thứ tự cột
    if checks["exact_column_names_and_order"]:
        names_detail = "Đúng tên và thứ tự chuẩn"
    else:
        parts: list[str] = []
        if missing_columns:
            parts.append(f"Thiếu: {_format_column_preview(missing_columns)}")
        if unexpected_columns:
            parts.append(f"Thừa: {_format_column_preview(unexpected_columns)}")
        if not parts:
            parts.append("Sai thứ tự cột trên header")
        names_detail = " | ".join(parts)

    # Xây dựng nội dung cột `Chi tiết` cho tiêu chí kiểm tra kiểu số nguyên ở dòng mẫu
    if checks["sample_integer_dtypes"]:
        dtype_detail = "Tất cả là số nguyên"
    elif sample_rows == 0:
        dtype_detail = "Không có dòng mẫu"
    else:
        dtype_detail = _format_column_preview(non_integer_columns)

    # Tổng hợp 5 dòng mô tả tương ứng với 5 tiêu chí đã kiểm tra
    rows = [
        {
            "Tiêu chí": "file_non_empty",
            "Mô tả": "File tồn tại và có dòng dữ liệu mẫu",
            "Trạng thái": "PASS" if checks["file_non_empty"] else "FAIL",
            "Chi tiết": f"Đã đọc {sample_rows} dòng mẫu",
        },
        {
            "Tiêu chí": "exact_column_count",
            "Mô tả": "Đúng tổng số cột chuẩn (1 label + 784 pixel)",
            "Trạng thái": "PASS" if checks["exact_column_count"] else "FAIL",
            "Chi tiết": f"{num_columns} / {expected_num_columns} cột",
        },
        {
            "Tiêu chí": "no_duplicate_columns",
            "Mô tả": "Không có tên cột bị trùng trên header",
            "Trạng thái": "PASS" if checks["no_duplicate_columns"] else "FAIL",
            "Chi tiết": (
                "Không có cột trùng"
                if not duplicate_columns
                else _format_column_preview(duplicate_columns)
            ),
        },
        {
            "Tiêu chí": "exact_column_names_and_order",
            "Mô tả": "Khớp đúng tên và thứ tự label, pixel1..pixel784",
            "Trạng thái": "PASS" if checks["exact_column_names_and_order"] else "FAIL",
            "Chi tiết": names_detail,
        },
        {
            "Tiêu chí": "sample_integer_dtypes",
            "Mô tả": "Tất cả cột ở dòng mẫu đều có kiểu số nguyên",
            "Trạng thái": "PASS" if checks["sample_integer_dtypes"] else "FAIL",
            "Chi tiết": dtype_detail,
        },
    ]

    return pd.DataFrame(rows)


def _ensure_flat_images(images: np.ndarray) -> np.ndarray:
    """
    Hàm nội bộ: chuẩn hóa mảng ảnh về dạng phẳng 2D `(N, 784)`.

    Chấp nhận cả `(N, 784)` lẫn `(N, 28, 28)` để các hàm EDA dùng linh hoạt.
    """
    arr = np.asarray(images)
    if arr.ndim == 2 and arr.shape[1] == NUM_FEATURES:
        return arr
    if arr.ndim == 3 and arr.shape[1:] == (IMAGE_HEIGHT, IMAGE_WIDTH):
        return arr.reshape(arr.shape[0], NUM_FEATURES)
    raise ValueError(
        f"images cần có shape (N, {NUM_FEATURES}) hoặc "
        f"(N, {IMAGE_HEIGHT}, {IMAGE_WIDTH}), nhưng đang nhận {arr.shape}."
    )


def _validate_images_and_labels(
    images: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Hàm nội bộ: kiểm tra khớp số lượng mẫu (> 0) giữa mảng ảnh và mảng nhãn 1D."""
    flat_images = _ensure_flat_images(images)
    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 1:
        raise ValueError(f"labels cần là mảng 1D (N,), nhưng đang nhận shape {labels_arr.shape}.")
    if len(flat_images) == 0:
        raise ValueError("Dữ liệu rỗng (0 mẫu), không thể chạy thống kê EDA.")
    if len(flat_images) != len(labels_arr):
        raise ValueError(
            f"Số lượng ảnh ({len(flat_images)}) không khớp với số lượng nhãn ({len(labels_arr)})."
        )
    return flat_images, labels_arr


def _percentile_from_uint8_hist(hist: np.ndarray, q: float) -> float:
    """
    Hàm nội bộ: tính phân vị `q` (0..100) từ histogram 256 mức của mảng `uint8`.

    Dùng nội suy tuyến tính giống `np.percentile(..., method="linear")` nhưng không cần
    nhân bản toàn bộ mảng ảnh 47 triệu phần tử sang `float64`.
    """
    total = int(hist.sum())
    if total == 0:
        return float("nan")
    pos = (q / 100.0) * (total - 1)
    lo_idx = int(np.floor(pos))
    hi_idx = int(np.ceil(pos))
    cdf = np.cumsum(hist)
    # `searchsorted(..., side="right")` tìm đúng giá trị mức xám tại vị trí xếp hạng `lo_idx`/`hi_idx`
    lo_val = float(np.searchsorted(cdf, lo_idx, side="right"))
    hi_val = float(np.searchsorted(cdf, hi_idx, side="right"))
    frac = pos - lo_idx
    return lo_val + frac * (hi_val - lo_val)


def _safe_class_name(label_val: Any, class_names: tuple[str, ...]) -> str:
    """Hàm nội bộ: lấy tên lớp an toàn (kể cả khi nhãn lỗi nằm ngoài `0..len-1` hoặc là NaN)."""
    if isinstance(label_val, (float, np.floating)) and np.isnan(label_val):
        return "NaN"
    if isinstance(label_val, (int, np.integer)) or (
        isinstance(label_val, (float, np.floating)) and float(label_val).is_integer()
    ):
        idx = int(label_val)
        if 0 <= idx < len(class_names):
            return class_names[idx]
    return f"Unknown({label_val})"


def check_data_quality(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Kiểm tra chất lượng toàn bộ tập dữ liệu ảnh và nhãn (NaN, dải giá trị, bất thường, trùng lặp).

    Phát hiện trùng lặp chính xác 100% bằng cách coi từng dòng 784 pixel liên tiếp như một
    khóa byte `np.void` (không dùng hash nên không có nguy cơ đụng độ). Phân biệt rõ:
        - `exact_duplicate_rows_count`: số dòng lặp dư thừa (trùng cả ảnh lẫn nhãn).
        - `label_conflict_images_count`: số ảnh duy nhất bị gán từ 2 nhãn khác nhau trở lên.
    """
    # Bước 1: Chuẩn hóa hình dạng và kiểm tra khớp số lượng mẫu
    flat_images, labels_arr = _validate_images_and_labels(images, labels)
    num_samples = int(len(flat_images))

    # Bước 2: Đếm giá trị thiếu (NaN) ở cả mảng ảnh và mảng nhãn
    if np.issubdtype(flat_images.dtype, np.floating):
        nan_images_count = int(np.isnan(flat_images).sum())
        pixel_min = float(np.nanmin(flat_images)) if nan_images_count < flat_images.size else float("nan")
        pixel_max = float(np.nanmax(flat_images)) if nan_images_count < flat_images.size else float("nan")
    else:
        nan_images_count = 0
        pixel_min = float(flat_images.min())
        pixel_max = float(flat_images.max())

    if np.issubdtype(labels_arr.dtype, np.floating):
        nan_labels_count = int(np.isnan(labels_arr).sum())
        label_min = float(np.nanmin(labels_arr)) if nan_labels_count < labels_arr.size else float("nan")
        label_max = float(np.nanmax(labels_arr)) if nan_labels_count < labels_arr.size else float("nan")
    else:
        nan_labels_count = 0
        label_min = float(labels_arr.min())
        label_max = float(labels_arr.max())

    # Bước 3: Kiểm tra dải giá trị hợp lệ (pixel trong [0, 255], nhãn nguyên trong [0, num_classes - 1])
    pixel_in_valid_range = (
        nan_images_count == 0 and pixel_min >= 0.0 and pixel_max <= 255.0
    )
    max_valid_label = len(class_names) - 1
    if nan_labels_count > 0:
        label_in_valid_range = False
    elif np.issubdtype(labels_arr.dtype, np.integer):
        label_in_valid_range = label_min >= 0.0 and label_max <= float(max_valid_label)
    elif np.issubdtype(labels_arr.dtype, np.floating):
        all_whole = bool(np.all(np.floor(labels_arr) == labels_arr))
        label_in_valid_range = (
            all_whole and label_min >= 0.0 and label_max <= float(max_valid_label)
        )
    else:
        label_in_valid_range = False

    # Bước 4: Phát hiện ảnh bất thường (toàn đen / toàn trắng / độ sáng trung bình cực trị)
    all_black_images_count = int(np.all(flat_images == 0, axis=1).sum())
    all_white_images_count = int(np.all(flat_images == 255, axis=1).sum())
    image_means = (
        np.nanmean(flat_images, axis=1, dtype=np.float64)
        if np.issubdtype(flat_images.dtype, np.floating)
        else flat_images.mean(axis=1, dtype=np.float64)
    )
    min_image_mean_pixel = float(np.nanmin(image_means))
    max_image_mean_pixel = float(np.nanmax(image_means))

    # Bước 5: Tìm ảnh trùng lặp chính xác và tách riêng xung đột nhãn
    # Chuyển về mảng liên tiếp trong bộ nhớ (C-contiguous) để xem mỗi hàng như 1 chuỗi byte duy nhất
    contiguous_images = np.ascontiguousarray(flat_images)
    row_byte_size = contiguous_images.shape[1] * contiguous_images.dtype.itemsize
    row_view = contiguous_images.view(np.dtype((np.void, row_byte_size))).ravel()

    _, inverse_idx, img_counts = np.unique(
        row_view, return_inverse=True, return_counts=True
    )
    unique_images_count = int(len(img_counts))

    # Gom chỉ số các ảnh giống hệt nhau bằng mergesort và chỉ duyệt các nhóm có >= 2 mẫu
    exact_duplicate_rows_count = 0
    label_conflict_images_count = 0
    dup_by_class: Counter[Any] = Counter()

    order = np.argsort(inverse_idx, kind="mergesort")
    group_ends = np.cumsum(img_counts)
    group_starts = np.empty_like(group_ends)
    group_starts[0] = 0
    group_starts[1:] = group_ends[:-1]

    multi_group_ids = np.flatnonzero(img_counts > 1)
    for gid in multi_group_ids:
        member_indices = order[group_starts[gid] : group_ends[gid]]
        group_labels = labels_arr[member_indices]

        # Chuẩn hóa khóa nhãn khi đếm để tránh 2 giá trị NaN bị xem là khác nhau nếu dữ liệu lỗi
        normalized_labels = [
            "__NaN__" if (isinstance(v, (float, np.floating)) and np.isnan(v)) else v.item()
            if isinstance(v, np.generic)
            else v
            for v in group_labels
        ]
        lbl_counts = Counter(normalized_labels)

        if len(lbl_counts) > 1:
            label_conflict_images_count += 1

        # Với mỗi nhãn xuất hiện `cnt` lần trên cùng 1 bức ảnh, có `cnt - 1` dòng lặp dư thừa
        for lbl_key, cnt in lbl_counts.items():
            if cnt > 1:
                extra_rows = cnt - 1
                exact_duplicate_rows_count += extra_rows
                dup_by_class[lbl_key] += extra_rows

    # Xây dựng bảng phân bố số dòng trùng dư thừa theo từng lớp
    dup_rows_list: list[dict[str, Any]] = []
    for lbl_key, dup_cnt in dup_by_class.items():
        if lbl_key == "__NaN__":
            display_label: Any = np.nan
            cls_name = "NaN"
        else:
            display_label = lbl_key
            cls_name = _safe_class_name(lbl_key, class_names)
        dup_rows_list.append(
            {
                "label": display_label,
                "class_name": cls_name,
                "duplicate_rows": int(dup_cnt),
            }
        )

    if dup_rows_list:
        dup_df = pd.DataFrame(dup_rows_list)
        dup_df = dup_df.sort_values(
            by=["duplicate_rows", "label"],
            ascending=[False, True],
            na_position="last",
        ).reset_index(drop=True)
    else:
        dup_df = pd.DataFrame(columns=["label", "class_name", "duplicate_rows"])

    report: dict[str, Any] = {
        "num_samples": num_samples,
        "num_features": int(flat_images.shape[1]),
        "nan_images_count": nan_images_count,
        "nan_labels_count": nan_labels_count,
        "pixel_min": pixel_min,
        "pixel_max": pixel_max,
        "pixel_in_valid_range": pixel_in_valid_range,
        "label_min": label_min,
        "label_max": label_max,
        "label_in_valid_range": label_in_valid_range,
        "all_black_images_count": all_black_images_count,
        "all_white_images_count": all_white_images_count,
        "min_image_mean_pixel": min_image_mean_pixel,
        "max_image_mean_pixel": max_image_mean_pixel,
        "unique_images_count": unique_images_count,
        "exact_duplicate_rows_count": exact_duplicate_rows_count,
        "label_conflict_images_count": label_conflict_images_count,
        "duplicate_distribution_by_class": dup_df,
    }

    # In báo cáo tóm tắt dễ đọc nếu `verbose=True`
    if verbose:
        print("=== Data Quality Summary ===")
        print(f"Tổng số mẫu             : {num_samples:,} (số đặc trưng: {flat_images.shape[1]})")
        print(f"NaN (images / labels)   : {nan_images_count} / {nan_labels_count}")
        print(f"Dải pixel               : [{pixel_min}, {pixel_max}] (hợp lệ={pixel_in_valid_range})")
        print(f"Dải label               : [{label_min}, {label_max}] (hợp lệ={label_in_valid_range})")
        print(f"Ảnh toàn đen / trắng    : {all_black_images_count} / {all_white_images_count}")
        print(
            f"Mean pixel theo ảnh     : min={min_image_mean_pixel:.2f} | max={max_image_mean_pixel:.2f}"
        )
        print(f"Số ảnh duy nhất         : {unique_images_count:,}")
        print(f"Dòng trùng dư thừa      : {exact_duplicate_rows_count}")
        print(f"Ảnh xung đột nhãn       : {label_conflict_images_count}")

    return report


def compute_class_summary(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> pd.DataFrame:
    """
    Tính bảng thống kê tổng quan cho từng lớp sản phẩm (số mẫu, tỷ lệ %, mean, std, độ phủ vật thể).

    Độ phủ vật thể (`coverage_pct`) được định nghĩa là tỷ lệ điểm ảnh có giá trị `> 0`.
    """
    flat_images, labels_arr = _validate_images_and_labels(images, labels)
    total_samples = len(flat_images)
    is_float = np.issubdtype(flat_images.dtype, np.floating)

    rows: list[dict[str, Any]] = []
    for cls_id, cls_name in enumerate(class_names):
        cls_mask = labels_arr == cls_id
        sample_count = int(cls_mask.sum())
        ratio_pct = 100.0 * sample_count / total_samples

        if sample_count == 0:
            mean_pixel = float("nan")
            std_pixel = float("nan")
            coverage_pct = float("nan")
        else:
            cls_pixels = flat_images[cls_mask]
            if is_float:
                mean_pixel = float(np.nanmean(cls_pixels, dtype=np.float64))
                std_pixel = float(np.nanstd(cls_pixels, dtype=np.float64))
                valid_mask = ~np.isnan(cls_pixels)
                coverage_pct = (
                    100.0 * float((cls_pixels[valid_mask] > 0).mean())
                    if valid_mask.any()
                    else float("nan")
                )
            else:
                mean_pixel = float(cls_pixels.mean(dtype=np.float64))
                # Dùng ddof=0 (population std mặc định của NumPy) để thống nhất toàn bộ EDA
                std_pixel = float(cls_pixels.std(dtype=np.float64))
                coverage_pct = 100.0 * float((cls_pixels > 0).mean())

        rows.append(
            {
                "label": cls_id,
                "class_name": cls_name,
                "sample_count": sample_count,
                "ratio_pct": round(ratio_pct, 2),
                "mean_pixel": round(mean_pixel, 2),
                "std_pixel": round(std_pixel, 2),
                "coverage_pct": round(coverage_pct, 2),
            }
        )

    return pd.DataFrame(rows)


def compute_pixel_statistics(
    images: np.ndarray,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Tính thống kê giá trị pixel toàn cục và độ lệch chuẩn theo từng vị trí cột (`per-pixel std`).

    Với mảng `uint8`, hàm dùng histogram 256 mức (`np.bincount`) để tính chính xác
    mean, std, Q25, median, Q75 mà không cần nhân bản mảng 47 triệu phần tử sang `float64`.
    """
    flat_images = _ensure_flat_images(images)
    if len(flat_images) == 0:
        raise ValueError("Dữ liệu rỗng (0 mẫu), không thể tính thống kê pixel.")

    # Bước 1: Thống kê pixel toàn cục
    if flat_images.dtype == np.uint8:
        hist = np.bincount(flat_images.ravel(), minlength=256).astype(np.int64)
        total_pixels = int(hist.sum())
        levels = np.arange(256, dtype=np.float64)

        global_mean = float((hist * levels).sum() / total_pixels)
        global_var = float((hist * ((levels - global_mean) ** 2)).sum() / total_pixels)
        global_std = float(np.sqrt(global_var))
        non_zero_levels = np.flatnonzero(hist > 0)
        global_min = float(non_zero_levels[0])
        global_max = float(non_zero_levels[-1])
        q25 = _percentile_from_uint8_hist(hist, 25.0)
        median = _percentile_from_uint8_hist(hist, 50.0)
        q75 = _percentile_from_uint8_hist(hist, 75.0)
        zero_ratio_pct = 100.0 * float(hist[0]) / total_pixels
        saturated_ratio_pct = 100.0 * float(hist[255]) / total_pixels
    else:
        flat_vals = flat_images.ravel()
        global_mean = float(np.nanmean(flat_vals, dtype=np.float64))
        global_std = float(np.nanstd(flat_vals, dtype=np.float64))
        global_min = float(np.nanmin(flat_vals))
        global_max = float(np.nanmax(flat_vals))
        q25, median, q75 = (
            float(v) for v in np.nanpercentile(flat_vals, [25.0, 50.0, 75.0])
        )
        valid_mask = ~np.isnan(flat_vals)
        valid_total = int(valid_mask.sum())
        zero_ratio_pct = (
            100.0 * float((flat_vals[valid_mask] == 0).sum()) / valid_total
            if valid_total > 0
            else float("nan")
        )
        saturated_ratio_pct = (
            100.0 * float((flat_vals[valid_mask] == 255).sum()) / valid_total
            if valid_total > 0
            else float("nan")
        )

    global_stats: dict[str, float] = {
        "mean": global_mean,
        "std": global_std,
        "min": global_min,
        "q25": q25,
        "median": median,
        "q75": q75,
        "max": global_max,
        "zero_ratio_pct": zero_ratio_pct,
        "saturated_ratio_pct": saturated_ratio_pct,
    }

    # Bước 2: Biến thiên theo từng vị trí cột pixel (cơ sở quyết định cách scaling ở Bước 4)
    per_pixel_std = (
        np.nanstd(flat_images, axis=0, dtype=np.float64)
        if np.issubdtype(flat_images.dtype, np.floating)
        else flat_images.std(axis=0, dtype=np.float64)
    )
    per_pixel_std_2d = per_pixel_std.reshape(IMAGE_HEIGHT, IMAGE_WIDTH)

    zero_std_count = int((per_pixel_std == 0.0).sum())
    std_lt_1_count = int((per_pixel_std < 1.0).sum())
    std_lt_5_count = int((per_pixel_std < 5.0).sum())
    std_lt_10_count = int((per_pixel_std < 10.0).sum())

    # Liệt kê chi tiết các pixel có độ lệch chuẩn thấp (< 1.0) kèm tọa độ (row, col)
    low_var_indices = np.flatnonzero(per_pixel_std < 1.0)
    low_var_rows = [
        {
            "pixel_name": f"pixel{int(idx) + 1}",
            "row": int(idx) // IMAGE_WIDTH,
            "col": int(idx) % IMAGE_WIDTH,
            "std": round(float(per_pixel_std[idx]), 4),
        }
        for idx in low_var_indices
    ]
    if low_var_rows:
        low_variance_pixels_df = (
            pd.DataFrame(low_var_rows)
            .sort_values(by="std", ascending=True)
            .reset_index(drop=True)
        )
    else:
        low_variance_pixels_df = pd.DataFrame(
            columns=["pixel_name", "row", "col", "std"]
        )

    result: dict[str, Any] = {
        "global_stats": global_stats,
        "per_pixel_std": per_pixel_std,
        "per_pixel_std_2d": per_pixel_std_2d,
        "zero_std_count": zero_std_count,
        "std_lt_1_count": std_lt_1_count,
        "std_lt_5_count": std_lt_5_count,
        "std_lt_10_count": std_lt_10_count,
        "low_variance_pixels_df": low_variance_pixels_df,
    }

    if verbose:
        print("=== Pixel Statistics Summary ===")
        print(
            f"Global pixel : mean={global_mean:.2f} | std={global_std:.2f} | "
            f"min={global_min:.0f} | Q25={q25:.1f} | median={median:.1f} | "
            f"Q75={q75:.1f} | max={global_max:.0f}"
        )
        print(
            f"Sparsity     : nền đen (==0) = {zero_ratio_pct:.2f}% | "
            f"bão hòa (==255) = {saturated_ratio_pct:.2f}%"
        )
        print(
            f"Per-pixel std: ==0: {zero_std_count} | <1: {std_lt_1_count} | "
            f"<5: {std_lt_5_count} | <10: {std_lt_10_count}"
        )

    return result


def compute_class_mean_std_images(
    images: np.ndarray,
    labels: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tính ảnh trung bình (`mean_images`) và ảnh độ lệch chuẩn (`std_images`) cho từng lớp.

    Trả về 2 mảng float64 cùng kích thước `(num_classes, 28, 28)`. Lớp không có mẫu nhận giá trị `NaN`.
    """
    flat_images, labels_arr = _validate_images_and_labels(images, labels)
    if num_classes <= 0:
        raise ValueError("num_classes phải lớn hơn 0.")

    mean_images = np.full(
        (num_classes, IMAGE_HEIGHT, IMAGE_WIDTH), np.nan, dtype=np.float64
    )
    std_images = np.full(
        (num_classes, IMAGE_HEIGHT, IMAGE_WIDTH), np.nan, dtype=np.float64
    )
    is_float = np.issubdtype(flat_images.dtype, np.floating)

    for cls_id in range(num_classes):
        cls_pixels = flat_images[labels_arr == cls_id]
        if len(cls_pixels) == 0:
            continue
        cls_mean = (
            np.nanmean(cls_pixels, axis=0, dtype=np.float64)
            if is_float
            else cls_pixels.mean(axis=0, dtype=np.float64)
        )
        cls_std = (
            np.nanstd(cls_pixels, axis=0, dtype=np.float64)
            if is_float
            else cls_pixels.std(axis=0, dtype=np.float64)
        )
        mean_images[cls_id] = cls_mean.reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
        std_images[cls_id] = cls_std.reshape(IMAGE_HEIGHT, IMAGE_WIDTH)

    return mean_images, std_images


def compute_interclass_cosine_similarity(
    mean_images: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    top_k: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Tính ma trận Cosine Similarity giữa ảnh trung bình của các lớp và xếp hạng `top_k` cặp giống nhau nhất.

    Trả về:
        - `sim_matrix_df`: Bảng đối xứng `C × C` (index và columns dạng `"id: tên_lớp"`).
        - `top_pairs_df`: Bảng xếp hạng các cặp lớp `(i < j)` giảm dần theo độ tương đồng.
    """
    if top_k <= 0:
        raise ValueError("top_k phải lớn hơn 0.")

    flat_means = _ensure_flat_images(mean_images).astype(np.float64, copy=False)
    num_classes = len(class_names)
    if flat_means.shape[0] != num_classes:
        raise ValueError(
            f"Số lượng ảnh trung bình ({flat_means.shape[0]}) không khớp với "
            f"số lượng class_names ({num_classes})."
        )

    # Thay thế NaN bằng 0 (nếu có lớp rỗng) trước khi tính norm L2 và tích vô hướng
    clean_means = np.nan_to_num(flat_means, nan=0.0)
    norms = np.linalg.norm(clean_means, axis=1, keepdims=True)
    # Chia an toàn: nếu norm == 0 thì giữ vector toàn 0 để tránh cảnh báo chia cho 0 / NaN
    normalized = np.divide(
        clean_means,
        norms,
        out=np.zeros_like(clean_means),
        where=norms > 0.0,
    )

    sim_matrix = normalized @ normalized.T
    # Cắt sai số dấu phẩy động (ví dụ 1.0000000000000002 -> 1.0)
    sim_matrix = np.clip(sim_matrix, -1.0, 1.0)

    display_names = [f"{i}: {name}" for i, name in enumerate(class_names)]
    sim_matrix_df = pd.DataFrame(
        sim_matrix, index=display_names, columns=display_names
    )

    # Lấy phần tam giác trên (i < j) để không lặp cặp và không tính cặp tự so sánh (i == j)
    pairs: list[dict[str, Any]] = []
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            pairs.append(
                {
                    "label_a": i,
                    "class_a": class_names[i],
                    "label_b": j,
                    "class_b": class_names[j],
                    "cosine_similarity": float(sim_matrix[i, j]),
                }
            )

    top_pairs_df = (
        pd.DataFrame(pairs)
        .sort_values(by="cosine_similarity", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )

    return sim_matrix_df, top_pairs_df


def find_exact_duplicate_pairs(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    max_pairs: int | None = 5,
) -> pd.DataFrame:
    """
    Tìm các cặp chỉ số ảnh trùng hệt từng pixel và cùng nhãn để đối chiếu trực quan.

    Khi `max_pairs=None`, trả về toàn bộ các cặp trùng gom liên tiếp theo từng lớp.
    Khi `max_pairs` là số nguyên dương, ưu tiên chọn đa dạng lớp theo vòng xoay (round-robin),
    bắt đầu từ các lớp có nhiều dòng trùng dư thừa nhất.
    """
    if max_pairs is not None and max_pairs <= 0:
        raise ValueError("max_pairs phải lớn hơn 0 hoặc None.")

    flat_images, labels_arr = _validate_images_and_labels(images, labels)

    # Dùng byte-view `np.void` để phát hiện chính xác 100% các hàng giống hệt nhau
    contiguous_images = np.ascontiguousarray(flat_images)
    row_byte_size = contiguous_images.shape[1] * contiguous_images.dtype.itemsize
    row_view = contiguous_images.view(np.dtype((np.void, row_byte_size))).ravel()

    _, inverse_idx, img_counts = np.unique(
        row_view, return_inverse=True, return_counts=True
    )

    # Gom các cặp (idx_a, idx_b) theo từng nhãn và đếm tổng số dòng trùng dư thừa mỗi lớp
    pairs_by_class: dict[Any, list[dict[str, Any]]] = {}
    dup_counts_by_class: Counter[Any] = Counter()

    order = np.argsort(inverse_idx, kind="mergesort")
    group_ends = np.cumsum(img_counts)
    group_starts = np.empty_like(group_ends)
    group_starts[0] = 0
    group_starts[1:] = group_ends[:-1]

    for gid in np.flatnonzero(img_counts > 1):
        member_indices = order[group_starts[gid] : group_ends[gid]]
        by_label: dict[Any, list[int]] = {}
        for sample_idx in member_indices:
            raw_lbl = labels_arr[sample_idx]
            lbl_key = raw_lbl.item() if isinstance(raw_lbl, np.generic) else raw_lbl
            by_label.setdefault(lbl_key, []).append(int(sample_idx))

        for lbl_key, idx_list in by_label.items():
            if len(idx_list) >= 2:
                idx_a = idx_list[0]
                dup_counts_by_class[lbl_key] += len(idx_list) - 1
                # Duyệt tất cả bản sao còn lại trong nhóm (với Fashion-MNIST mỗi nhóm có đúng 2 mẫu)
                for idx_b in idx_list[1:]:
                    max_abs_diff = float(
                        np.max(
                            np.abs(
                                flat_images[idx_a].astype(np.float64)
                                - flat_images[idx_b].astype(np.float64)
                            )
                        )
                    )
                    pairs_by_class.setdefault(lbl_key, []).append(
                        {
                            "label": lbl_key,
                            "class_name": _safe_class_name(lbl_key, class_names),
                            "idx_a": idx_a,
                            "idx_b": idx_b,
                            "max_abs_diff": max_abs_diff,
                        }
                    )

    columns = ["label", "class_name", "idx_a", "idx_b", "max_abs_diff"]
    if not pairs_by_class:
        return pd.DataFrame(columns=columns)

    # Sắp xếp thứ tự lớp giảm dần theo tổng số dòng trùng (sau đó tăng dần theo nhãn)
    ordered_classes = sorted(
        pairs_by_class.keys(),
        key=lambda k: (-dup_counts_by_class[k], str(k)),
    )

    if max_pairs is None:
        # Trả về toàn bộ các cặp, gom liên tiếp theo từng lớp
        selected = [
            pair
            for cls_key in ordered_classes
            for pair in pairs_by_class[cls_key]
        ]
        return pd.DataFrame(selected, columns=columns)

    # Chọn tối đa `max_pairs` cặp theo round-robin để hiển thị đa dạng nhiều lớp
    selected = []
    round_idx = 0
    while len(selected) < max_pairs:
        added_in_round = False
        for cls_key in ordered_classes:
            cls_pairs = pairs_by_class[cls_key]
            if round_idx < len(cls_pairs):
                selected.append(cls_pairs[round_idx])
                added_in_round = True
                if len(selected) >= max_pairs:
                    break
        if not added_in_round:
            break
        round_idx += 1

    return pd.DataFrame(selected, columns=columns)


def analyze_coverage_outliers(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    top_k: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Thống kê toàn bộ điểm ngoại lai theo độ phủ vật thể (`% pixel > 0`) bằng quy tắc `1.5 × IQR`
    và trích xuất tối đa `top_k` ngoại lai thấp nhất / cao nhất của từng lớp.

    Trả về:
        - `summary_df`: Bảng 10 lớp gồm Q25, Q75, IQR, biên dưới/trên, số lượng & tỷ lệ ngoại lai.
        - `extreme_outliers_df`: Các mẫu nằm xa biên nhất ở cả 2 phía (`low` và `high`).
    """
    if top_k <= 0:
        raise ValueError("top_k phải lớn hơn 0.")

    flat_images, labels_arr = _validate_images_and_labels(images, labels)
    coverages = (flat_images > 0).mean(axis=1) * 100.0
    img_means = flat_images.mean(axis=1, dtype=np.float64)

    summary_rows: list[dict[str, Any]] = []
    extreme_rows: list[dict[str, Any]] = []

    for cls_id, cls_name in enumerate(class_names):
        cls_indices = np.flatnonzero(labels_arr == cls_id)
        if len(cls_indices) == 0:
            summary_rows.append(
                {
                    "label": cls_id,
                    "class_name": cls_name,
                    "q25": float("nan"),
                    "q75": float("nan"),
                    "iqr": float("nan"),
                    "lower_bound": float("nan"),
                    "upper_bound": float("nan"),
                    "low_outliers": 0,
                    "high_outliers": 0,
                    "total_outliers": 0,
                    "outlier_pct": 0.0,
                    "min_cov": float("nan"),
                    "max_cov": float("nan"),
                }
            )
            continue

        cls_cov = coverages[cls_indices]
        q25, q75 = (float(v) for v in np.percentile(cls_cov, [25.0, 75.0]))
        iqr = q75 - q25
        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr

        low_idx_all = cls_indices[cls_cov < lower_bound]
        high_idx_all = cls_indices[cls_cov > upper_bound]
        total_outliers = int(len(low_idx_all) + len(high_idx_all))

        summary_rows.append(
            {
                "label": cls_id,
                "class_name": cls_name,
                "q25": round(q25, 2),
                "q75": round(q75, 2),
                "iqr": round(iqr, 2),
                "lower_bound": round(lower_bound, 2),
                "upper_bound": round(upper_bound, 2),
                "low_outliers": int(len(low_idx_all)),
                "high_outliers": int(len(high_idx_all)),
                "total_outliers": total_outliers,
                "outlier_pct": round(100.0 * total_outliers / len(cls_indices), 2),
                "min_cov": round(float(cls_cov.min()), 2),
                "max_cov": round(float(cls_cov.max()), 2),
            }
        )

        # Sắp xếp ngoại lai thấp tăng dần theo độ phủ (hòa thì tăng dần theo idx)
        low_sorted = sorted(
            (int(i) for i in low_idx_all),
            key=lambda i: (float(coverages[i]), i),
        )[:top_k]
        for rank, sample_idx in enumerate(low_sorted, start=1):
            extreme_rows.append(
                {
                    "label": cls_id,
                    "class_name": cls_name,
                    "side": "low",
                    "rank": rank,
                    "idx": sample_idx,
                    "coverage_pct": float(coverages[sample_idx]),
                    "mean_pixel": float(img_means[sample_idx]),
                }
            )

        # Sắp xếp ngoại lai cao giảm dần theo độ phủ (hòa thì tăng dần theo idx)
        high_sorted = sorted(
            (int(i) for i in high_idx_all),
            key=lambda i: (-float(coverages[i]), i),
        )[:top_k]
        for rank, sample_idx in enumerate(high_sorted, start=1):
            extreme_rows.append(
                {
                    "label": cls_id,
                    "class_name": cls_name,
                    "side": "high",
                    "rank": rank,
                    "idx": sample_idx,
                    "coverage_pct": float(coverages[sample_idx]),
                    "mean_pixel": float(img_means[sample_idx]),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    extreme_columns = [
        "label",
        "class_name",
        "side",
        "rank",
        "idx",
        "coverage_pct",
        "mean_pixel",
    ]
    extreme_outliers_df = (
        pd.DataFrame(extreme_rows, columns=extreme_columns)
        if extreme_rows
        else pd.DataFrame(columns=extreme_columns)
    )
    return summary_df, extreme_outliers_df


def compute_pca_projection(
    images: np.ndarray,
    n_components: int = 2,
    scale_255: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Tính PCA bằng NumPy thuần (`np.linalg.eigh` trên ma trận hiệp phương sai 784×784).

    Dùng riêng cho mục đích quan sát/chẩn đoán ở Bước 2.4 (read-only), KHÔNG dùng kết quả này
    để huấn luyện mô hình nhằm tránh rò rỉ dữ liệu (PCA thật sẽ fit riêng trên Train ở Bước 5).
    """
    flat_images = _ensure_flat_images(images)
    num_samples, num_features = flat_images.shape
    if num_samples < 2:
        raise ValueError("Cần ít nhất 2 mẫu để tính PCA.")
    if n_components < 1 or n_components > num_features:
        raise ValueError(f"n_components phải nằm trong [1, {num_features}], nhưng nhận {n_components}.")

    # Bước 1: Chuyển sang float64 (tùy chọn chia 255.0) và trừ giá trị trung bình từng cột
    x = flat_images.astype(np.float64, copy=True)
    if scale_255:
        x /= 255.0
    col_mean = x.mean(axis=0, keepdims=True)
    x_centered = x - col_mean

    # Bước 2: Tính ma trận hiệp phương sai đối xứng (784 × 784) và phân rã trị riêng
    cov_matrix = (x_centered.T @ x_centered) / float(num_samples - 1)
    eigvals, eigvecs = np.linalg.eigh(cov_matrix)

    # Sắp xếp giảm dần theo trị riêng và cắt các sai số âm nhỏ sát 0 (nếu có)
    eigvals = np.maximum(eigvals[::-1], 0.0)
    eigvecs = eigvecs[:, ::-1]

    # Chuẩn hóa dấu vector riêng để trục PC không bị lật ngẫu nhiên giữa các lần chạy
    max_abs_rows = np.argmax(np.abs(eigvecs), axis=0)
    signs = np.sign(eigvecs[max_abs_rows, np.arange(num_features)])
    signs[signs == 0] = 1.0
    eigvecs = eigvecs * signs

    # Bước 3: Tính tỷ lệ phương sai giải thích và phương sai tích lũy
    total_var = float(eigvals.sum())
    if total_var > 0.0:
        explained_variance_ratio = eigvals / total_var
    else:
        explained_variance_ratio = np.zeros(num_features, dtype=np.float64)
    cumulative_variance_ratio = np.cumsum(explained_variance_ratio)

    # Chiếu dữ liệu xuống `n_components` trục chính đầu tiên
    projection = x_centered @ eigvecs[:, :n_components]

    # Tìm số chiều tối thiểu giữ được các mốc 80%, 90%, 95%, 99% phương sai
    n_components_for_variance: dict[int, int] = {}
    for pct in (80, 90, 95, 99):
        target = pct / 100.0
        hit_indices = np.flatnonzero(cumulative_variance_ratio >= target - 1e-12)
        n_components_for_variance[pct] = (
            int(hit_indices[0]) + 1 if len(hit_indices) > 0 else num_features
        )

    pc_variances_pct = [
        float(explained_variance_ratio[i] * 100.0) for i in range(n_components)
    ]

    result: dict[str, Any] = {
        "n_components": int(n_components),
        "projection": projection,
        "explained_variance_ratio": explained_variance_ratio,
        "cumulative_variance_ratio": cumulative_variance_ratio,
        "n_components_for_variance": n_components_for_variance,
        "pc_variances_pct": pc_variances_pct,
    }

    if verbose:
        print("=== PCA Analysis Summary (Read-only EDA) ===")
        pc_text = " | ".join(
            f"PC{i + 1}: {var_pct:.2f}%" for i, var_pct in enumerate(pc_variances_pct)
        )
        print(f"Phương sai giữ lại ({n_components}D): {pc_text} (tổng={sum(pc_variances_pct):.2f}%)")
        print(
            "Số chiều theo mốc phương sai: "
            + " | ".join(f"{pct}% → k={k}" for pct, k in n_components_for_variance.items())
        )

    return result
