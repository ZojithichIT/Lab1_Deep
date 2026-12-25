# Lab 1 - Deep Learning (`Lab1_Deep`)

## 1. Tổng quan (Overview)
- **Môn học:** Deep Learning
- **Đề bài:** **Practice 1 — PyTorch FashionMNIST Classification** (xem chi tiết tại [lab1_specification.md](./lab1_specification.md) và ảnh slide gốc [practice1_slide.jpg](./practice1_slide.jpg))
- **Loại bài toán:** Multi-class Image Classification (10 lớp)
- **Pipeline dự án:**
  - **Bước 1–4 (EDA & Preprocessing):** Đọc dữ liệu từ CSV (`fashion-mnist_train.csv`, `fashion-mnist_test.csv`), kiểm tra schema/EDA, khử trùng lặp chính xác, chia Stratified Train/Validation và chuẩn hóa Min-Max (`[0, 1]`) bằng NumPy/Pandas.
  - **Bước 5+ (Training & Evaluation):** Nạp dữ liệu đã chuẩn hóa (`mlp_data_minmax.npz`), chuyển sang **PyTorch `Tensor` → `Dataset` → `DataLoader`**, tự xây dựng kiến trúc `nn.Module`, vòng lặp huấn luyện (`forward → loss → backward → optimize`), đánh giá Accuracy, trực quan hóa loss và hiển thị ảnh `Predicted vs Actual`.
- **Bộ dữ liệu (Dataset):** FashionMNIST từ Kaggle ([zalando-research/fashionmnist](https://www.kaggle.com/datasets/zalando-research/fashionmnist)) — ảnh grayscale `28 × 28` (`784` pixel), 10 lớp trang phục, 60,000 mẫu train và 10,000 mẫu test.
- **Thước đo đánh giá:** `Accuracy` (chỉ số chính), kết hợp `CrossEntropyLoss`, `Macro-F1`, `Confusion Matrix` và `Loss curves`.

---

## 2. Cấu trúc thư mục (Project Structure)

```text
Lab1_Deep/
├── data/                                # Dữ liệu cục bộ (không commit file CSV nặng lên Git)
│   ├── fashion-mnist_train.csv          # Tập train dạng CSV (tải từ Kaggle qua download_data.py)
│   └── fashion-mnist_test.csv           # Tập test dạng CSV (tải từ Kaggle qua download_data.py)
├── docs/                                # Tài liệu đề bài, hướng dẫn và lịch sử trao đổi
│   ├── README.md                        # Tài liệu tổng quan Lab 1
│   ├── lab1_specification.md            # Bản ghi chi tiết đề bài Practice 1
│   ├── practice1_slide.jpg              # Ảnh chụp slide đề bài gốc
│   └── conversation-history.md          # Ghi chú trao đổi dự án
├── logs/                                # Nhật ký tiến độ và log huấn luyện
│   └── progress-log.md
├── models/                              # Checkpoints và trọng số mô hình (.pth / .pt)
├── notebooks/                           # Notebooks thử nghiệm & trực quan hóa
├── output/                              # Kết quả EDA, Preprocessing và đánh giá mô hình
│   ├── eda/                             # Biểu đồ thống kê & phân tích dữ liệu (EDA)
│   └── preprocessing/                   # Báo cáo dedup, split, scaler & dữ liệu .npz
├── src/                                 # Mã nguồn Python tái sử dụng
│   ├── config.py                        # Hằng số, đường dẫn, seed và metric cấu hình
│   ├── download_data.py                 # Script tải CSV Fashion-MNIST từ Kaggle (kagglehub)
│   ├── data_loader.py                   # Nạp và kiểm tra CSV Fashion-MNIST
│   ├── eda_stats.py                     # Thống kê EDA (schema, trùng lặp, cosine similarity)
│   ├── eda_plots.py                     # Trực quan hóa EDA
│   ├── preprocessing.py                 # Dedup, Stratified Split, PixelScaler (Min-Max)
│   └── preprocessing_plots.py           # Biểu đồ kiểm chứng tiền xử lý
└── requirements.txt                     # Danh sách thư viện Python cần thiết
```

---

## 3. Cài đặt & Chuẩn bị dữ liệu (Setup & Quickstart)

Khuyến nghị sử dụng môi trường ảo (`venv` hoặc `conda`) với Python >= 3.10:

```bash
# 1. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Tải dữ liệu CSV từ Kaggle (chỉ copy 2 file fashion-mnist_train.csv & fashion-mnist_test.csv vào data/)
python -m src.download_data
```

> Lưu ý: Nguồn dữ liệu chính thức là [Kaggle FashionMNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist). Dùng thêm `--force` nếu muốn tải lại và ghi đè các file CSV hiện có.

---

## 4. Kết quả thực nghiệm (Experiments)

| Experiment / Model | Architecture & Hyperparameters | Val Accuracy | Test Accuracy | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `[TODO: Baseline MLP]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| `[TODO: Experiment 2]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

---

## 5. Quy ước & Tái lập (Conventions & Reproducibility)
- **Random Seed:** Cố định `RANDOM_SEED = 42` trong `src/config.py` cho Python, NumPy và PyTorch.
- **Chống Data Leakage:** Mọi thống kê chuẩn hóa (`PixelScaler`) chỉ `fit` trên tập Train sau khi đã tách Stratified Train/Val; tập Test giữ nguyên độc lập đến bước đánh giá cuối.
- **Quản lý Git:** Không commit dữ liệu nặng (`data/*`), weights (`models/*`), hoặc mảng nhị phân (`output/preprocessing/**/*.npz`, `*.npy`).
