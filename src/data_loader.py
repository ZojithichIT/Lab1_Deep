"""Module nạp dữ liệu Fashion-MNIST từ file CSV và xác nhận nạp thành công."""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại (như `Path | str`)
from __future__ import annotations

from pathlib import Path  # Xử lý đường dẫn file gọn, tương thích đa hệ điều hành

import numpy as np  # Lưu và thao tác mảng dữ liệu ảnh/nhãn
import pandas as pd  # Đọc file CSV vào bảng dữ liệu

# Nhập các hằng số cấu hình chung từ `src/config.py`
from src.config import IMAGE_HEIGHT, IMAGE_WIDTH, NUM_FEATURES, TRAIN_CSV_PATH


def load_fashion_mnist_csv(
    csv_path: Path | str = TRAIN_CSV_PATH,
    dtype: np.dtype | type = np.uint8,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Nạp dữ liệu Fashion-MNIST từ file CSV và xác nhận đã nạp thành công.

    Tham số:
        csv_path: Đường dẫn tới file CSV (mặc định là tập train).
        dtype: Kiểu dữ liệu cho mảng pixel (mặc định `np.uint8` để tiết kiệm ~8 lần RAM so với `int64`).
        verbose: Nếu True, in thông báo ngắn xác nhận nạp thành công (kích thước, kiểu dữ liệu, RAM).

    Trả về:
        (images, labels):
            - images: Mảng 2D hình dạng `(N, 784)` chứa giá trị pixel từng ảnh.
            - labels: Mảng 1D hình dạng `(N,)` chứa nhãn lớp `0..9` tương ứng.
    """
    # Chuyển đường dẫn sang đối tượng Path để kiểm tra tồn tại dễ dàng
    file_path = Path(csv_path)

    # Bước 1: Kiểm tra file có thực sự tồn tại trên ổ cứng không
    if not file_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {file_path}")

    # Bước 2: Đọc file CSV với kiểu dữ liệu chỉ định (mặc định uint8 -> chỉ tốn ~45 MB cho tập train)
    df = pd.read_csv(file_path, dtype=dtype)

    # Bước 3: Xác nhận cơ bản dữ liệu đã nạp thành công (không rỗng và có đúng cột `label` + 784 pixel)
    if df.empty:
        raise ValueError(f"File CSV không có dòng dữ liệu nào: {file_path}")
    if "label" not in df.columns:
        raise ValueError(f"Không tìm thấy cột 'label' trong file: {file_path}")

    # Tách riêng cột nhãn (`label`) và phần các cột điểm ảnh (`pixel1..pixel784`)
    labels = df["label"].to_numpy()
    images = df.drop(columns=["label"]).to_numpy()

    # Kiểm tra số cột điểm ảnh vừa tách có đúng bằng 784 (28 x 28) không
    if images.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"Số cột pixel nạp được là {images.shape[1]}, khác với chuẩn {NUM_FEATURES} ({IMAGE_HEIGHT}x{IMAGE_WIDTH})."
        )

    # In thông báo gọn xác nhận đã nạp thành công
    if verbose:
        total_mb = (images.nbytes + labels.nbytes) / (1024 ** 2)
        print(f"Nạp dữ liệu thành công: {file_path.name}")
        print(f"  - images : shape={images.shape}, dtype={images.dtype}")
        print(f"  - labels : shape={labels.shape}, dtype={labels.dtype}")
        print(f"  - RAM    : {total_mb:.2f} MB")

    return images, labels


def reshape_to_images(flat_images: np.ndarray) -> np.ndarray:
    """
    Chuyển mảng điểm ảnh dạng phẳng `(N, 784)` thành mảng ảnh 2D `(N, 28, 28)`.

    Hàm tiện ích dùng chung khi cần hiển thị ảnh hoặc phân tích theo vị trí hàng/cột.
    """
    # Kiểm tra đầu vào phải là mảng 2 chiều và có đúng 784 cột
    if flat_images.ndim != 2 or flat_images.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"Đầu vào cần có shape (N, {NUM_FEATURES}), nhưng đang nhận {flat_images.shape}."
        )

    # Xếp lại từng hàng 784 pixel thành lưới 28 x 28 theo thứ tự từ trái sang phải, trên xuống dưới
    return flat_images.reshape(-1, IMAGE_HEIGHT, IMAGE_WIDTH)
