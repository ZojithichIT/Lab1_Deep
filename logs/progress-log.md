# Báo cáo Tiến độ & Kết quả Kỹ thuật — Lab 1 (Fashion-MNIST + MLP)

**Cập nhật lần cuối:** `2026-12-23`  
**Workspace:** `d:\DL\lab1`

---

## 1. Tổng quan tiến độ theo lộ trình 8 bước

| Bước | Nội dung | Module tương ứng | Trạng thái |
| :---: | :--- | :--- | :---: |
| **1** | Problem Statement, Evaluation Metrics & Configuration | `src/config.py` | **Hoàn tất (`100%`)** |
| **2** | Overview EDA (trên `fashion-mnist_train.csv`) | `src/data_loader.py`, `src/eda_stats.py`, *(plots ở 2.3–2.4)* | **Đang thực hiện (`2.1` xong; `2.2`–`2.4` chờ)** |
| **3** | Data Cleaning & Stratified Train/Val Split | `src/preprocessing.py` *(dự kiến)* | Chưa thực hiện |
| **4** | Preprocessing (Scaling / Normalization) | `src/preprocessing.py` *(dự kiến)* | Chưa thực hiện |
| **5** | Feature Engineering (nhánh so sánh) | `src/feature_engineering.py` *(dự kiến)* | Chưa thực hiện |
| **6** | Training (Baseline Softmax → MLP PyTorch) | `src/models.py`, `src/trainer.py` *(dự kiến)* | Chưa thực hiện |
| **7** | Optimization (Tuning trên Validation) | `src/trainer.py` *(dự kiến)* | Chưa thực hiện |
| **8** | Final Evaluation & Error Analysis (mở Test 1 lần) | `src/evaluation.py` *(dự kiến)* | Chưa thực hiện |

---

## 2. Môi trường & Cấu trúc thư mục hiện tại

### 2.1. Phiên bản thư viện đã kiểm chứng trong `d:\DL\.venv`
- `Python`: `3.11.9`
- `numpy`: `2.4.6`
- `pandas`: `3.1.2`
- `matplotlib`: `3.11.2`
- `seaborn`: `0.13.2`
- `torch`: `2.16.0` *(chưa có trong lần kiểm tra đầu, ghi nhận đã cài ở lần kiểm chứng Bước 1 kèm comment lúc `2026-12-22 23:03`)*

### 2.2. Cấu trúc thư mục `d:\DL\lab1\`
```text
d:\DL\lab1\
├── data\
│   ├── fashion-mnist_train.csv
│   ├── fashion-mnist_test.csv
│   ├── train-images-idx3-ubyte
│   ├── train-labels-idx1-ubyte
│   ├── t10k-images-idx3-ubyte
│   └── t10k-labels-idx1-ubyte
├── docs\
│   ├── conversation-history.md
│   └── progress-log.md
├── logs\
├── notebooks\
│   ├── check.ipynb
│   └── fashion_mnist_mlp.ipynb
├── output\
├── src\
│   ├── __init__.py
│   ├── config.py
│   └── data_loader.py
└── Bài toán Fashion.docx
```

---

## 3. Danh sách công việc & File đã tạo / chỉnh sửa

| File | Hành động | Nội dung chính | Kết quả kiểm chứng |
| :--- | :--- | :--- | :--- |
| `d:\DL\.agents\SIGNATURE.md` | Cập nhật | Ký cam kết tuân thủ `19` rules và `3` workflows bằng tiếng Việt cho `d:\DL` (ngày `2026-12-20`) | Đọc lại toàn bộ `24` dòng; xác nhận `.agents/rules/` vẫn `19` file, `.agents/workflows/` vẫn `3` file |
| `d:\DL\lab1\src\__init__.py` | Tạo mới | Khai báo package `src` cho Lab 1 | Import sạch từ `d:\DL\lab1` và `d:\DL\lab1\notebooks` |
| `d:\DL\lab1\src\config.py` | Tạo mới + cập nhật | Hằng số (`RANDOM_SEED = 42`, đường dẫn `data/output/logs/docs`, `28 × 28 = 784`, `10` lớp `CLASS_NAMES`, `PRIMARY_METRIC`, `SECONDARY_METRICS`), hàm `set_seed()`, `check_environment()`; đầy đủ comment tiếng Việt | Assert `train_csv_exists=True`, `test_csv_exists=True`, `NUM_FEATURES=784`, `len(CLASS_NAMES)=10`, chạy qua nhánh `torch` không lỗi |
| `d:\DL\lab1\src\data_loader.py` | Tạo mới | Gồm `load_fashion_mnist_csv()` (kiểm tra file tồn tại, đọc `uint8`, xác nhận bảng không rỗng, có cột `label` và đúng `784` cột pixel) và `reshape_to_images()` (`(N, 784) → (N, 28, 28)`); đầy đủ comment tiếng Việt | `images: (60000, 784) uint8`, `labels: (60000,) uint8`, `RAM: 44.92 MB`, `images 2D: (60000, 28, 28)`; test file không tồn tại ném đúng `FileNotFoundError` |
| `d:\DL\lab1\notebooks\fashion_mnist_mlp.ipynb` | Tạo mới + cập nhật | Notebook điều phối `5` cell (`3` markdown + `2` code): mục lục `8` bước, định nghĩa bài toán & metrics, cell kiểm tra môi trường (đã sửa dò `lab_dir` cho `lab1/notebooks/`), cell Bước 2.1 gọi `src.data_loader` | `nbformat=4`; thực thi tuần tự Cell 3 và Cell 5 trực tiếp từ `d:\DL\lab1\notebooks\` không lỗi |

**Các file không bị chỉnh sửa / xóa:** `notebooks/check.ipynb`, toàn bộ file trong `data/`, `Bài toán Fashion.docx`, `.agents/rules/*`, `.agents/workflows/*`.

---

## 4. Kết quả khảo sát dữ liệu đã kiểm chứng (Read-only Data Findings)

### 4.1. So sánh bộ `*-idx*-ubyte` và bộ `.csv` trong `lab1/data/`

| Chỉ tiêu | Bộ `*-idx*-ubyte` | Bộ `.csv` |
| :--- | :---: | :---: |
| Missing values (`NaN`) | `0` | `0` |
| Số ảnh duy nhất trong Train (`60,000`) | `60,000` (`0` trùng) | `59,957` (`43` dòng trùng dư thừa, `0` xung đột nhãn) |
| Số ảnh duy nhất trong Test (`10,000`) | `10,000` (`0` trùng) | `9,999` (`1` dòng trùng) |
| Ảnh trùng nhau giữa Train và Test | `0` | `10` |
| Giao nhau tập Test giữa `ubyte` và `csv` | Chỉ **`1,291 / 10,000`** mẫu | *(tổng 70,000 mẫu giao nhau `64,343` mẫu)* |

→ **Kết luận kỹ thuật:** Tuyệt đối không trộn chéo `train` của bộ này với `test` của bộ kia. Đã chốt dùng duy nhất cặp `.csv` cho Lab 1; ở Bước 3 sẽ cần xử lý `43` dòng trùng trong train trước khi chia Train/Val.

### 4.2. Thống kê tổng quan `fashion-mnist_train.csv` (`60,000 × 785`)

- **Toàn vẹn cơ bản:** `0` giá trị `NaN`, nhãn trong `[0, 9]`, pixel trong `[0, 255]`, RAM ở `uint8` là **`44.92 MB`** (giảm ~8 lần so với `359.3 MB` ở `int64`).
- **Ảnh bất thường:** `0` ảnh toàn đen (`min image mean pixel = 4.94`, `max = 191.82`).
- **Phân bố `43` dòng trùng dư thừa theo lớp:** `Pullover (2): 12`, `Shirt (6): 11`, `Coat (4): 5`, `Trouser (1): 4`, `Sneaker (7): 4`, `Dress (3): 3`, `T-shirt/top (0): 2`, `Ankle boot (9): 2`.
- **Thống kê pixel toàn cục:**
  - `mean = 72.96`, `std = 89.97`, `Q25 = 0.0`, `median = 0.0`, `Q75 = 163.0`.
  - Tỷ lệ nền đen (`== 0`): **`50.18%`**; tỷ lệ trắng bão hòa (`== 255`): `0.81%`.
- **Biến thiên theo từng vị trí pixel (`per-pixel std`):**
  - `0` pixel có `std == 0`.
  - **`4` pixel góc có `std < 1.0`:** `pixel1` `(0, 0): 0.095`, `pixel2` `(0, 1): 0.271`, `pixel29` `(1, 0): 0.549`, `pixel757` `(27, 0): 0.968`.
  - `20` pixel có `std < 5.0`; `41` pixel có `std < 10.0`.
  - → Khuyến nghị Preprocessing dùng **`X / 255.0`** hoặc **Global Z-score**, tránh **per-pixel Z-score**.

### 4.3. Thống kê theo từng lớp (`10` lớp cân bằng tuyệt đối)

| Label | Lớp sản phẩm | Số mẫu | Mean pixel | Std pixel | Độ phủ vật thể (`pixel > 0`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | T-shirt/top | 6,000 | 82.88 | 89.20 | 59.49% |
| `1` | Trouser | 6,000 | 56.75 | 87.46 | 34.93% |
| `2` | Pullover | 6,000 | 95.72 | 91.16 | 64.85% |
| `3` | Dress | 6,000 | 66.20 | 90.33 | 42.93% |
| `4` | Coat | 6,000 | 98.16 | 95.87 | 60.20% |
| `5` | Sandal | 6,000 | 34.87 | 67.11 | 32.10% |
| `6` | Shirt | 6,000 | 85.12 | 86.69 | 62.93% |
| `7` | Sneaker | 6,000 | 42.84 | 75.28 | 33.75% |
| `8` | Bag | 6,000 | 90.04 | 93.12 | 58.47% |
| `9` | Ankle boot | 6,000 | 77.01 | 94.56 | 48.55% |

### 4.4. Top cặp lớp giống nhau nhất (Cosine Similarity giữa ảnh trung bình)

| Độ tương đồng | Cặp lớp |
| :---: | :--- |
| **`0.9875`** | `4 (Coat)` ↔ `6 (Shirt)` |
| **`0.9846`** | `2 (Pullover)` ↔ `4 (Coat)` |
| **`0.9832`** | `2 (Pullover)` ↔ `6 (Shirt)` |
| **`0.9489`** | `0 (T-shirt/top)` ↔ `6 (Shirt)` |
| `0.9276` | `5 (Sandal)` ↔ `9 (Ankle boot)` |
| `0.9255` | `1 (Trouser)` ↔ `3 (Dress)` |
| `0.9245` | `0 (T-shirt/top)` ↔ `3 (Dress)` |
| `0.9122` | `5 (Sandal)` ↔ `7 (Sneaker)` |

---

## 5. Đầu việc đang mở & Bước tiếp theo (Open Items & Next Steps)

1. **Quyết định đang chờ chốt (cho hàm kiểm tra schema):**
   - **Phương án 1:** Tạo `d:\DL\lab1\src\eda_stats.py` và viết hàm `check_csv_schema(csv_path, verbose=True)` (đọc `nrows=5` để kiểm tra đủ 5 tiêu chí schema, tách biệt hoàn toàn với `data_loader.py`).
   - **Phương án 2:** Tách đoạn kiểm tra cột hiện có trong `src/data_loader.py` thành hàm `validate_fashion_mnist_schema(df)`.
2. **Các bước kế tiếp theo thứ tự:**
   - **Bước 2.2:** Hoàn thiện `src/eda_stats.py` (chất lượng dữ liệu, thống kê pixel toàn cục, bảng `10` lớp, `Mean/Std Image`, `Cosine Similarity`).
   - **Bước 2.3:** Biểu đồ EDA cơ bản (lưới ảnh mẫu & cực đoan, phân bố lớp + boxplot độ phủ, histogram pixel).
   - **Bước 2.4:** Biểu đồ EDA chuyên sâu (`Mean Image`, `Std Heatmap`, `Cosine Similarity Heatmap`, `PCA 2D` + phương sai tích lũy) và tổng kết EDA.
   - **Bước 3–4 (`src/preprocessing.py`):** Lọc `43` dòng trùng trong train, Stratified Split `Train/Val`, Scaling (`X / 255.0` hoặc Global Z-score).
   - **Bước 5 (`src/feature_engineering.py`):** Nhánh so sánh đặc trưng (ví dụ PCA fit trên `Train`).
   - **Bước 6–7 (`src/models.py`, `src/trainer.py`):** Baseline Softmax Regression → MLP PyTorch → Tuning trên Validation.
   - **Bước 8 (`src/evaluation.py`):** Đánh giá cuối cùng **1 lần duy nhất** trên tập Test và phân tích lỗi.
3. **Lưu ý tài liệu chưa đọc:** File `d:\DL\lab1\Bài toán Fashion.docx` hiện chưa được đọc đối chiếu với kế hoạch (cần kiểm tra nếu file chứa yêu cầu bắt buộc từ giảng viên/đề bài).
