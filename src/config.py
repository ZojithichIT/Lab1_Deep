"""Cấu hình chung, hằng số bài toán, seed tái lập và kiểm tra môi trường cho Lab 1."""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại (như `str | None`) ổn định hơn
from __future__ import annotations

import importlib.metadata  # Lấy số phiên bản (version) của các thư viện đã cài
import importlib.util  # Kiểm tra thư viện đã cài hay chưa trước khi import
import random  # Thư viện sinh số ngẫu nhiên mặc định của Python
from pathlib import Path  # Xử lý đường dẫn file/thư mục gọn, tự tương thích Windows/Linux/macOS
from typing import Any  # Kiểu gợi ý cho phép giá trị thuộc kiểu dữ liệu bất kỳ trong dict

import numpy as np  # Thư viện tính toán mảng số (dùng cho dữ liệu ảnh/pixel)

# --- 1. Hạt giống ngẫu nhiên (Reproducibility) ---
# Cố định seed giúp mỗi lần chạy lại đều ra cùng kết quả chia dữ liệu và khởi tạo trọng số
RANDOM_SEED: int = 42

# --- 2. Đường dẫn dữ liệu (Paths) ---
# `__file__` là file config.py hiện tại; `.resolve()` lấy đường dẫn đầy đủ;
# `.parent` lần 1 ra thư mục `src/`, `.parent` lần 2 ra thư mục `lab1/`
LAB_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = LAB_DIR / "data"  # Thư mục `lab1/data/` chứa toàn bộ file dữ liệu
TRAIN_CSV_PATH: Path = DATA_DIR / "fashion-mnist_train.csv"  # Đường dẫn file tập train (60,000 ảnh)
TEST_CSV_PATH: Path = DATA_DIR / "fashion-mnist_test.csv"  # Đường dẫn file tập test (10,000 ảnh)
OUTPUT_DIR: Path = LAB_DIR / "output"  # Thư mục lưu kết quả đầu ra (biểu đồ, mô hình...)
EDA_OUTPUT_DIR: Path = OUTPUT_DIR / "eda"  # Thư mục con lưu biểu đồ của bước EDA
PREPROCESSING_OUTPUT_DIR: Path = OUTPUT_DIR / "preprocessing"  # Thư mục con lưu dữ liệu & báo cáo bước tiền xử lý
TRAINING_OUTPUT_DIR: Path = OUTPUT_DIR / "training"  # Thư mục con lưu lịch sử, bảng và biểu đồ bước huấn luyện
OPTIMIZATION_OUTPUT_DIR: Path = OUTPUT_DIR / "optimization"  # Thư mục con lưu kết quả tối ưu hóa bước 6 (L2)
EVALUATION_OUTPUT_DIR: Path = OUTPUT_DIR / "evaluation"  # Thư mục con lưu kết quả đánh giá Test & phân tích lỗi bước 7
MODELS_DIR: Path = LAB_DIR / "models"  # Thư mục lưu checkpoint trọng số mô hình (.pt)
LOGS_DIR: Path = LAB_DIR / "logs"  # Thư mục lưu nhật ký huấn luyện (nếu cần)
DOCS_DIR: Path = LAB_DIR / "docs"  # Thư mục lưu tài liệu dự án

# --- 3. Thông số bộ dữ liệu Fashion-MNIST ---
IMAGE_HEIGHT: int = 28  # Chiều cao mỗi ảnh (28 pixel)
IMAGE_WIDTH: int = 28  # Chiều rộng mỗi ảnh (28 pixel)
NUM_FEATURES: int = IMAGE_HEIGHT * IMAGE_WIDTH  # Tổng số đặc trưng đầu vào cho MLP (28 x 28 = 784 pixel)
NUM_CLASSES: int = 10  # Số lượng loại sản phẩm thời trang cần phân loại (nhãn 0..9)
# Dùng tuple (bộ bất biến) để cố định tên 10 lớp theo đúng chỉ số nhãn 0 -> 9
CLASS_NAMES: tuple[str, ...] = (
    "T-shirt/top",  # 0: Áo thun
    "Trouser",      # 1: Quần dài
    "Pullover",     # 2: Áo len chui đầu
    "Dress",        # 3: Váy
    "Coat",         # 4: Áo khoác
    "Sandal",       # 5: Dép sandal
    "Shirt",        # 6: Áo sơ mi
    "Sneaker",      # 7: Giày thể thao
    "Bag",          # 8: Túi xách
    "Ankle boot",   # 9: Giày bốt cổ ngắn
)

# --- 4. Các chỉ số đánh giá đã chốt trước khi xây dựng mô hình ---
PRIMARY_METRIC: str = "accuracy"  # Chỉ số chính (phù hợp vì 10 lớp cân bằng)
SECONDARY_METRICS: tuple[str, ...] = (
    "cross_entropy_loss",          # Hàm mất mát (theo dõi hội tụ & phát hiện overfitting)
    "macro_f1",                    # Trung bình F1-score của 10 lớp
    "per_class_precision_recall",  # Độ chính xác & độ phủ chi tiết từng lớp (nhất là lớp Shirt)
    "confusion_matrix",            # Ma trận nhầm lẫn 10x10 xem lớp nào hay nhầm lớp nào
    "num_parameters",              # Tổng số tham số của mô hình (đo độ phức tạp)
    "train_time_per_epoch",        # Thời gian huấn luyện mỗi epoch (đo chi phí chạy)
)

# Danh sách các thư viện quan trọng cần kiểm tra trạng thái cài đặt trong môi trường
TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "torch",
)


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Cố định hạt giống ngẫu nhiên cho Python, NumPy và PyTorch (nếu đã cài)."""
    random.seed(seed)     # Khóa ngẫu nhiên cho thư viện `random` của Python
    np.random.seed(seed)  # Khóa ngẫu nhiên cho `NumPy` (khi xáo trộn, chia train/val...)

    # Chỉ import `torch` khi PyTorch đã thực sự được cài, tránh báo lỗi ở các bước đầu
    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)  # Khóa ngẫu nhiên trên CPU của PyTorch
        if torch.cuda.is_available():  # Nếu máy có GPU NVIDIA (CUDA) hỗ trợ
            torch.cuda.manual_seed_all(seed)  # Khóa ngẫu nhiên trên toàn bộ GPU


def _get_package_version(package_name: str) -> str | None:
    """Hàm nội bộ (dấu `_` ở đầu): trả về chuỗi phiên bản thư viện nếu đã cài, ngược lại trả về None."""
    # Kiểm tra thư viện có tồn tại trong môi trường Python hiện tại không
    if importlib.util.find_spec(package_name) is None:
        return None
    try:
        # Đọc số phiên bản từ metadata cài đặt của gói (pip/venv)
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        # Phòng trường hợp thư viện import được nhưng không có thông tin metadata phiên bản
        return "installed (unknown version)"


def check_environment(verbose: bool = True) -> dict[str, Any]:
    """Kiểm tra file dữ liệu tồn tại và trạng thái thư viện; trả về dict kết quả (không crash nếu thiếu thư viện tùy chọn)."""
    # Dict comprehension: duyệt từng tên gói trong TRACKED_PACKAGES -> tạo cặp {tên_gói: phiên_bản}
    packages = {pkg: _get_package_version(pkg) for pkg in TRACKED_PACKAGES}

    # Gom toàn bộ kết quả kiểm tra vào 1 dictionary để dễ tái sử dụng hoặc assert kiểm thử
    status: dict[str, Any] = {
        "lab_dir": str(LAB_DIR),
        "train_csv_path": str(TRAIN_CSV_PATH),
        "test_csv_path": str(TEST_CSV_PATH),
        "train_csv_exists": TRAIN_CSV_PATH.is_file(),  # True nếu file train CSV tồn tại đúng chỗ
        "test_csv_exists": TEST_CSV_PATH.is_file(),    # True nếu file test CSV tồn tại đúng chỗ
        "random_seed": RANDOM_SEED,
        "packages": packages,
    }

    # Nếu `verbose=True`, in báo cáo tóm tắt dễ đọc ra màn hình
    if verbose:
        print("=== Environment & Data Path Check ===")
        print(f"Lab directory  : {status['lab_dir']}")
        print(f"Train CSV      : {status['train_csv_path']} (exists={status['train_csv_exists']})")
        print(f"Test CSV       : {status['test_csv_path']} (exists={status['test_csv_exists']})")
        print(f"Random seed    : {status['random_seed']}")
        print("Packages:")
        for pkg, ver in packages.items():
            # Nếu `ver` có giá trị thì hiện phiên bản, ngược lại ghi rõ NOT INSTALLED
            state = ver if ver is not None else "NOT INSTALLED"
            # `{pkg:<12}`: căn lề trái tên thư viện trong khung rộng 12 ký tự cho thẳng hàng
            print(f"  - {pkg:<12}: {state}")

    return status
