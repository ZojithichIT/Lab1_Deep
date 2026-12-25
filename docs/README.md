<div align="center">

# Lab 1: Phân Loại Ảnh Thời Trang Fashion-MNIST (PyTorch)
### Fashion-MNIST (Kaggle CSV) · EDA, Khử Trùng Lặp, Stratified Split, Chuẩn Hóa Min-Max & Huấn Luyện Mạng Nơ-ron PyTorch

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?style=for-the-badge&logo=pytorch" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Topic-Image%20Classification-brightgreen?style=for-the-badge" alt="Image Classification" />
  <img src="https://img.shields.io/badge/Dataset-Fashion--MNIST-orange?style=for-the-badge" alt="Fashion-MNIST" />
  <img src="https://img.shields.io/badge/Library-NumPy%20%7C%20Pandas%20%7C%20KaggleHub-purple?style=for-the-badge" alt="Libraries" />
</p>

| Thuộc tính | Chi tiết |
| :--- | :--- |
| **Đề bài tham chiếu** | [`lab1_specification.md`](lab1_specification.md) & [`practice1_slide.jpg`](practice1_slide.jpg) (*Practice 1 — PyTorch FashionMNIST Classification*) |
| **Dữ liệu chính (Dataset)** | **Kaggle Fashion-MNIST** ([`zalando-research/fashionmnist`](https://www.kaggle.com/datasets/zalando-research/fashionmnist)) — ảnh grayscale `28 × 28` (`784` pixel), `10` lớp trang phục, `60,000` train + `10,000` test |
| **Loại bài toán** | Multi-class Image Classification (`10` lớp: `0..9`) |
| **Pipeline Tiền xử lý** | Kiểm tra schema/EDA $\rightarrow$ Khử trùng lặp chính xác $\rightarrow$ Stratified Split `80/20` $\rightarrow$ Chuẩn hóa `PixelScaler` (Min-Max `/ 255.0` về `[0, 1]`) |
| **Pipeline Huấn luyện** | Chuyển sang PyTorch `Tensor` $\rightarrow$ `Dataset` $\rightarrow$ `DataLoader`, tự xây dựng `nn.Module`, training loop (`forward → loss → backward → optimize`) |
| **Kỹ thuật thẩm định** | Stratified Train/Validation Split (`seed = 42`, `0` giao nhau) + Tập Test độc lập (`10,000` mẫu) |
| **Độ đo đánh giá** | `Accuracy` (chỉ số chính), kết hợp `CrossEntropyLoss`, `Macro-F1`, `Confusion Matrix` và `Loss curves` |

</div>

---

## 1. Giới Thiệu Dự Án & Tổng Quan Pipeline

Dự án triển khai bài thực hành **Practice 1 — PyTorch FashionMNIST Classification** theo 2 giai đoạn rõ ràng nhằm đảm bảo dữ liệu sạch, không rò rỉ dữ liệu (data leakage) và tuân thủ nguyên tắc tự xây dựng mô hình trên PyTorch:

* **Bước 1–4 (EDA & Preprocessing):** Đọc dữ liệu từ Kaggle CSV (`fashion-mnist_train.csv`, `fashion-mnist_test.csv`), kiểm tra schema/EDA, khử trùng lặp chính xác, chia Stratified Train/Validation và chuẩn hóa Min-Max (`[0, 1]`) bằng NumPy/Pandas.
* **Bước 5+ (Training & Evaluation):** Nạp dữ liệu đã chuẩn hóa (`mlp_data_minmax.npz`), chuyển sang **PyTorch `Tensor` $\rightarrow$ `Dataset` $\rightarrow$ `DataLoader`**, tự xây dựng kiến trúc `nn.Module`, vòng lặp huấn luyện (`forward → loss → backward → optimize`), đánh giá Accuracy, trực quan hóa loss và hiển thị ảnh `Predicted vs Actual`.

**Kết quả nổi bật của giai đoạn EDA & Preprocessing (đã kiểm chứng):**
* **Khử trùng lặp (`Step 3.1`):** Từ `60,000` mẫu train gốc đã loại bỏ `43` mẫu trùng lặp chính xác (`0` xung đột nhãn), còn **`59,957`** mẫu duy nhất.
* **Chia tập Stratified (`Step 3.2`):** Tách **`47,965`** mẫu Train (`~80%`) và **`11,992`** mẫu Validation (`~20%`) với `seed = 42`, đảm bảo `0` giao nhau giữa 2 tập và giữ nguyên tỷ lệ `10` lớp; giữ nguyên `10,000` mẫu Test độc lập.
* **Chuẩn hóa (`Step 4`):** Áp dụng `PixelScaler` (Min-Max `/ 255.0`) đưa toàn bộ giá trị pixel về `[0, 1]` (chỉ fit trên Train).

---

## 2. Cấu Trúc Thư Mục (Project Structure)

```text
Lab1_Deep/
├── .gitignore                           # Bỏ qua data/*, models/*, *.npz, *.npy, __pycache__
├── requirements.txt                     # Danh sách thư viện Python (torch, numpy, pandas, kagglehub, ...)
├── data/                                # Dữ liệu cục bộ (không commit file CSV nặng lên Git)
│   ├── fashion-mnist_train.csv          # Tập train dạng CSV (tải từ Kaggle qua download_data.py)
│   └── fashion-mnist_test.csv           # Tập test dạng CSV (tải từ Kaggle qua download_data.py)
├── docs/                                # Tài liệu đề bài, hướng dẫn và lịch sử trao đổi
│   ├── README.md                        # Trang chủ tài liệu & tổng quan dự án Lab 1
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
└── src/                                 # Mã nguồn Python tái sử dụng
    ├── config.py                        # Hằng số, đường dẫn, seed và metric cấu hình
    ├── download_data.py                 # Script tải CSV Fashion-MNIST từ Kaggle (kagglehub)
    ├── data_loader.py                   # Nạp và kiểm tra CSV Fashion-MNIST
    ├── eda_stats.py                     # Thống kê EDA (schema, trùng lặp, cosine similarity)
    ├── eda_plots.py                     # Trực quan hóa EDA
    ├── preprocessing.py                 # Dedup, Stratified Split, PixelScaler (Min-Max)
    └── preprocessing_plots.py           # Biểu đồ kiểm chứng tiền xử lý
```

---

## 3. Danh Mục Tài Liệu & Báo Cáo Kỹ Thuật

* 📘 **[Đặc tả đề bài Practice 1 (`lab1_specification.md`)](lab1_specification.md)** & **[Slide gốc (`practice1_slide.jpg`)](practice1_slide.jpg)**  
  Nội dung gốc yêu cầu bài thực hành (Learn, Implement, Tasks, Deliver, Use) và bảng ánh xạ đầu ra.
* 🗂️ **[Lịch sử trao đổi & quyết định kỹ thuật (`conversation-history.md`)](conversation-history.md)**  
  Ghi nhận các quyết định chốt nguồn dữ liệu CSV Kaggle, xử lý chống data leakage và phân công pipeline.
* 📝 **[Nhật ký tiến độ (`logs/progress-log.md`)](../logs/progress-log.md)**  
  Chi tiết quá trình thực hiện từ bước kiểm tra dữ liệu ban đầu đến hoàn thiện tiền xử lý.
* 📊 **Báo cáo kiểm chứng Preprocessing (`output/preprocessing/`):**  
  * [`dedup_summary.json`](../output/preprocessing/step3_1_dedup/dedup_summary.json) — Thống kê `43` mẫu trùng lặp đã loại bỏ theo từng lớp.
  * [`split_summary.json`](../output/preprocessing/step3_2_split/split_summary.json) — Thống kê chia tập Train (`47,965`) / Validation (`11,992`).
  * [`scaler_minmax.json`](../output/preprocessing/step4_scaled/scaler_minmax.json) — Tham số chuẩn hóa Min-Max (`scale_factor = 255.0`).

---

## 4. Hướng Dẫn Cài Đặt & Chuẩn Bị Dữ Liệu (Setup & Quickstart)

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

## 5. Kết Quả Thực Nghiệm (Experiments)

| Experiment / Model | Architecture & Hyperparameters | Val Accuracy | Test Accuracy | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `[TODO: Baseline MLP]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| `[TODO: Experiment 2]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

---

## 6. Quy Ước & Tái Lập (Conventions & Reproducibility)
- **Random Seed:** Cố định `RANDOM_SEED = 42` trong `src/config.py` cho Python, NumPy và PyTorch.
- **Chống Data Leakage:** Mọi thống kê chuẩn hóa (`PixelScaler`) chỉ `fit` trên tập Train sau khi đã tách Stratified Train/Val; tập Test giữ nguyên độc lập đến bước đánh giá cuối.
- **Quản lý Git:** Không commit dữ liệu nặng (`data/*`), weights (`models/*`), hoặc mảng nhị phân (`output/preprocessing/**/*.npz`, `*.npy`).
