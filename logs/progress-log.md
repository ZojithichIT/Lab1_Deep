# Báo cáo Tiến độ & Kết quả Kỹ thuật — Lab 1 (Fashion-MNIST + MLP)

**Cập nhật lần cuối:** `2026-12-25`  
**Workspace:** `d:\DL\lab1`  
**Nhánh Git hiện tại:** `feat/lab1-mlp-training-l2` *(tách từ `feat/lab1-csv-eda` tại `bccdfe0`, đã đồng bộ Bước 5–6)*

---

## 1. Tổng quan tiến độ theo lộ trình 7 bước *(đã bỏ PCA)*

> Theo quyết định người dùng (`2026-12-24`), toàn bộ nhánh **PCA** (cả Feature Engineering lẫn phần quan sát EDA) đã được loại bỏ để giữ trọn `784` pixel gốc cho đầu vào MLP.

| Bước | Nội dung | Module tương ứng | Trạng thái |
| :---: | :--- | :--- | :---: |
| **1** | Problem Statement, Evaluation Metrics & Configuration | `src/config.py` | **Hoàn tất (`100%`)** |
| **2** | Overview EDA (trên `fashion-mnist_train.csv`, bố cục `2.1 → 2.7`) | `src/data_loader.py`, `src/eda_stats.py`, `src/eda_plots.py` | **Hoàn tất (`100%`, `18` hình EDA)** |
| **3** | Data Cleaning & Stratified Train/Val Split (`80% / 20%`) | `src/preprocessing.py` | **Hoàn tất (`100%`)** |
| **4** | Preprocessing (Flatten `(N, 784) float32` & Scaling cho MLP) | `src/preprocessing.py` | **Hoàn tất (`100%`)** |
| **5** | Training (Baseline Softmax → MLP PyTorch) | `src/models.py`, `src/trainer.py`, `src/training_plots.py` | **Hoàn tất (`100%`)** |
| **6** | Optimization (L2 Regularization trên tập Validation) | `src/trainer.py`, `src/training_plots.py` | **Hoàn tất (`100%`)** |
| **7** | Final Evaluation & Error Analysis (chỉ mở Test 1 lần) | `src/evaluation.py`, `src/evaluation_plots.py` | **Hoàn tất (`100%`)** |

---

## 2. Môi trường & Cấu trúc thư mục hiện tại

### 2.1. Phiên bản thư viện đã kiểm chứng trong `d:\DL\.venv`
- `Python`: `3.11.9`
- `numpy`: `2.4.6`
- `pandas`: `3.1.2`
- `matplotlib`: `3.11.2`
- `seaborn`: `0.13.2`
- `torch`: `2.16.0`
- *(Không cài `scikit-learn`; toàn bộ tiền xử lý ở Bước 3–4 viết bằng NumPy thuần.)*

### 2.2. Cấu trúc thư mục `d:\DL\lab1\`
```text
d:\DL\lab1\
├── .gitignore
├── data\
│   ├── .gitkeep
│   ├── fashion-mnist_train.csv
│   ├── fashion-mnist_test.csv
│   ├── train-images-idx3-ubyte
│   ├── train-labels-idx1-ubyte
│   ├── t10k-images-idx3-ubyte
│   └── t10k-labels-idx1-ubyte
├── docs\
│   └── conversation-history.md
├── logs\
│   └── progress-log.md
├── models\
│   ├── .gitkeep
│   ├── baseline_softmax_best.pt     (ignored bởi .gitignore)
│   ├── mlp_l2_1e-3_best.pt          (ignored bởi .gitignore)
│   ├── mlp_l2_1e-4_best.pt          (ignored bởi .gitignore)
│   ├── mlp_l2_5e-4_best.pt          (ignored bởi .gitignore)
│   └── mlp_v1_plain_best.pt         (ignored bởi .gitignore)
├── notebooks\
│   └── fashion_mnist_mlp_v2.ipynb
├── output\
│   ├── eda\                         (18 file PNG; đã xóa pca_analysis.png)
│   ├── evaluation\                  (8 file: 5 .csv/.json + 3 .png)
│   │   └── plots\                   (3 file PNG Lollipop/Dumbbell, Pred vs Actual, High-Loss)
│   ├── optimization\                (13 file: 11 .csv/.json + 2 .png)
│   │   └── plots\                   (2 file PNG so sánh L2 & đường cong Val)
│   ├── preprocessing\               (10 file: 3 .npz + 5 .json/.csv + 2 .png)
│   │   ├── plots\                   (2 file PNG kiểm chứng trực quan)
│   │   ├── step3_1_dedup\
│   │   ├── step3_2_split\
│   │   └── step4_scaled\
│   └── training\                    (9 file: 7 .csv/.json + 2 .png)
│       └── plots\                   (2 file PNG đường cong & chẩn đoán)
└── src\
    ├── __init__.py
    ├── config.py
    ├── data_loader.py
    ├── eda_plots.py
    ├── eda_stats.py
    ├── evaluation.py
    ├── evaluation_plots.py
    ├── models.py
    ├── preprocessing.py
    ├── preprocessing_plots.py
    ├── trainer.py
    └── training_plots.py
```

---

## 3. Danh sách công việc & File đã tạo / chỉnh sửa

| File | Hành động | Nội dung chính | Kết quả kiểm chứng |
| :--- | :--- | :--- | :--- |
| `d:\DL\.agents\SIGNATURE.md` | Cập nhật | Ký cam kết tuân thủ bộ rules và workflows bằng tiếng Việt cho `d:\DL` (ngày `2026-12-20`) | Đọc lại toàn bộ `24` dòng |
| `d:\DL\lab1\src\__init__.py` | Tạo mới | Khai báo package `src` cho Lab 1 | Import sạch từ `d:\DL\lab1` và `d:\DL\lab1\notebooks` |
| `d:\DL\lab1\src\config.py` | Tạo mới + cập nhật (`2026-12-25`) | Hằng số (`RANDOM_SEED = 42`, paths `data/output/logs/docs`, `PREPROCESSING_OUTPUT_DIR`, `TRAINING_OUTPUT_DIR`, `OPTIMIZATION_OUTPUT_DIR`, `EVALUATION_OUTPUT_DIR`, `MODELS_DIR`, `28 × 28 = 784`, `10` lớp `CLASS_NAMES`, `PRIMARY_METRIC`, `SECONDARY_METRICS`), `set_seed()`, `check_environment()` | Đã kiểm chứng tồn tại CSV và versions `torch`/`numpy`/`pandas`/`matplotlib`/`seaborn` |
| `d:\DL\lab1\src\data_loader.py` | Tạo mới | `load_fashion_mnist_csv()` (đọc `uint8`, xác nhận nạp thành công) và `reshape_to_images()` (`(N, 784) → (N, 28, 28)`) | `images: (60000, 784) uint8`, `labels: (60000,) uint8`, `RAM: 44.92 MB` |
| `d:\DL\lab1\src\eda_stats.py` | Tạo mới + chỉnh sửa (`2026-12-24`) | Module thống kê thuần (không import `matplotlib`/`seaborn`): schema 5 tiêu chí, chất lượng, trùng lặp, phân bố 10 lớp, ngoại lai `1.5×IQR`, pixel stats, mean/std images, cosine similarity `10×10`. **Đã xóa `compute_pca_projection()`.** | `Select-String` xác nhận `0` tham chiếu PCA; chạy qua toàn bộ cell EDA trong notebook |
| `d:\DL\lab1\src\eda_plots.py` | Tạo mới + chỉnh sửa (`2026-12-24`) | Toàn bộ biểu đồ EDA (`18` PNGs lưu tại `output/eda/`). **Đã xóa `plot_pca_analysis()`.** | `Select-String` xác nhận `0` tham chiếu PCA; `output/eda/` còn đúng `18` file PNG |
| `d:\DL\lab1\output\eda\pca_analysis.png` | Xóa (`2026-12-24`) | Gỡ file biểu đồ PCA theo quyết định bỏ toàn bộ PCA | `Test-Path` trả về `False` |
| `d:\DL\lab1\src\preprocessing.py` | Tạo mới + tinh gọn (`2026-12-24`) | Module tiền xử lý NumPy thuần cho Bước 3–4 (chỉ dùng **Min-Max `X / 255.0`**): `flatten_images()`, `remove_exact_duplicates()`, `stratified_train_val_split()`, `PixelScaler` (`minmax`, `save`/`load`), `save_scaled_outputs()`, `prepare_mlp_data()`, `load_prepared_mlp_data()` | Unit test (chặn `global_zscore`) + xuất/nạp khớp tuyệt đối `100%` (`8` file, `87.59 MB`) + tương thích PyTorch PASS (`float32` / `int64`, `0` trùng chéo) |
| `d:\DL\lab1\src\preprocessing_plots.py` | Tạo mới (`2026-12-24`) | Module vẽ kiểm chứng sau tiền xử lý (tách khỏi `preprocessing.py`): `plot_scaling_and_split_verification()` và `plot_scaled_sample_verification()` | Sinh đủ `2` PNG (`scaling_and_split_verification.png` `303.1 KB`, `scaled_sample_verification.png` `125.6 KB`), đã duyệt trực quan sạch bố cục |
| `d:\DL\lab1\src\models.py` | Tạo mới (`2026-12-24`) | `SoftmaxRegression` (`7,850` tham số), `FashionMLP` (`235,146` tham số thuần, hỗ trợ tùy chọn `dropout`/`use_batchnorm` cho Bước 6), `count_parameters()` | Unit test shape & số tham số PASS |
| `d:\DL\lab1\src\trainer.py` | Tạo mới + mở rộng (`2026-12-24`) | `get_device()`, `create_dataloaders()`, `compute_classification_metrics()` (NumPy thuần), `evaluate_model()`, `_compute_l2_penalty()` (không phạt `bias`), `compute_weight_l2_norm()`, `train_model(..., l2_lambda=0.0)`, `build_model_comparison_table()`, `run_l2_optimization_experiments()` | Unit test metric/tái lập/L2 bỏ bias PASS; hoàn tất Bước 5 (`2` mô hình) + Bước 6 (`3` mô hình L2) |
| `d:\DL\lab1\src\training_plots.py` | Tạo mới + mở rộng (`2026-12-24`) | `plot_training_curves()`, `plot_baseline_vs_mlp_diagnostics()`, `plot_step6_l2_comparison()`, `plot_step6_l2_learning_curves()` | Xuất `4` PNG (`2` Bước 5 + `2` Bước 6), đã duyệt trực quan sạch bố cục |
| `d:\DL\lab1\src\evaluation.py` | Tạo mới (`2026-12-25`) | Đánh giá cuối cùng trên tập Test (không matplotlib): `load_trained_model()`, `prepare_test_data()` (nạp lại `scaler_minmax.json`, không deduplicate Test), `compute_top_confused_pairs()`, `build_high_loss_errors_df()`, `evaluate_on_test()` | Unit test synthetic PASS; mở Test `1` lần (`10,000` mẫu, `support = 1,000`/lớp), xuất `5` file báo cáo `.json`/`.csv` |
| `d:\DL\lab1\src\evaluation_plots.py` | Tạo mới + cập nhật (`2026-12-25`) | `plot_test_confusion_and_f1()` (Lollipop Top 10 cặp nhầm lẫn + Dumbbell `Val → Test F1`), `plot_predicted_vs_actual_gallery()`, `plot_high_loss_errors_gallery()` | Xuất `3` PNG (`output/evaluation/plots/`), đã duyệt trực quan không cắt/đè chữ |
| `d:\DL\lab1\notebooks\fashion_mnist_mlp_v2.ipynb` | Tạo mới + chỉnh sửa (`2026-12-25`) | Notebook v2 `36` cells: lộ trình `7` bước (`7/7` hoàn tất), đã bổ sung `3` cells Bước 7 (đánh giá Test & High-Loss gallery) | Compile cú pháp `ast.parse` và kiểm tra cấu trúc JSON `36` cells sạch |
| `d:\DL\lab1\.gitignore`, `data/.gitkeep`, `models/.gitkeep` | Tạo mới + cập nhật (`2026-12-24`) | Bỏ qua CSV/ubyte/models/pycache và `output/preprocessing/**/*.{npz,npy}` (vẫn theo dõi `.json`/`.csv`); đã đẩy nhánh `feat/lab1-csv-eda` (`41189b4`) | `git status -s -u` xác nhận `0` file `.npz` hiện lên và đủ `5` báo cáo `.json`/`.csv` được nhận diện |

---

## 4. Kết quả khảo sát EDA & Tiền xử lý đã kiểm chứng

### 4.1. So sánh bộ `*-idx*-ubyte` và bộ `.csv` trong `lab1/data/`
- Chỉ sử dụng duy nhất cặp `.csv` (`fashion-mnist_train.csv` và `fashion-mnist_test.csv`) để tránh rò rỉ/trộn split (tập Test của hai bộ chỉ giao nhau `1,291 / 10,000` mẫu).

### 4.2. Tổng hợp kết quả EDA trên `fashion-mnist_train.csv` (`60,000 × 785`)
- **Schema & chất lượng:** Đạt `5/5` tiêu chí schema; `0` `NaN`, nhãn `[0, 9]`, pixel `[0, 255]`, `0` ảnh toàn đen/trắng, RAM ở `uint8` là `44.92 MB`.
- **Trùng lặp:** `43` cặp (`86` dòng, `0` xung đột nhãn): `Pullover (2): 12`, `Shirt (6): 11`, `Coat (4): 5`, `Trouser (1): 4`, `Sneaker (7): 4`, `Dress (3): 3`, `T-shirt/top (0): 2`, `Ankle boot (9): 2`.
- **Cân bằng lớp:** Đúng `6,000` mẫu (`10.0%`) mỗi lớp trên `60,000` mẫu gốc.
- **Ngoại lai độ phủ (`1.5×IQR`):** Tổng **`1,502`** ảnh (`2.50%`): `Trouser: 530`, `T-shirt/top: 335`, `Coat: 180`, `Shirt: 137`, `Sneaker: 109`, `Pullover: 77`, `Dress: 59`, `Bag: 49`, `Sandal: 18`, `Ankle boot: 8`. Quyết định: **không** xóa hàng loạt; kiểm tra nhãn nhiễu bằng High-Loss ở Bước 7.
- **Phân phối pixel toàn cục:** `mean = 72.96`, `std = 89.97`, `Q25 = 0.0`, `median = 0.0`, `Q75 = 163.0`, nền đen (`== 0`) = **`50.18%`**, bão hòa (`== 255`) = **`0.81%`**.
- **Per-pixel Std:** `0` pixel có `std == 0`, **`4` pixel góc có `std < 1.0`** (`pixel1: 0.0947`, `pixel2: 0.2710`, `pixel29: 0.5490`, `pixel757: 0.9685`), `20` pixel `< 5.0`, `41` pixel `< 10.0` → tránh Per-pixel Z-score.
- **Cosine Similarity `10×10` (Top cặp giống nhất):** `Coat ↔ Shirt = 0.9875`, `Pullover ↔ Coat = 0.9846`, `Pullover ↔ Shirt = 0.9832`, `T-shirt/top ↔ Shirt = 0.9489`; cặp xa nhất: `Trouser ↔ Sneaker = 0.4405`.

### 4.3. Kết quả Bước 3 & Bước 4 (`src/preprocessing.py`)
- **Bước 3.1 — Khử trùng lặp chính xác:** `60,000 → 59,957` mẫu (đã loại **`43`** dòng trùng, `0` xung đột nhãn).
- **Bước 3.2 — Stratified Split (`val_ratio = 0.2`, `seed = 42`):**
  - `Train`: **`47,965`** mẫu (`80.00%`) | `Val`: **`11,992`** mẫu (`20.00%`) | **`0` ảnh trùng chéo** giữa `Train` và `Val`.
  - Phân bố chi tiết `10` lớp:

| Label | Lớp sản phẩm | Tổng sau lọc | Train | Val | Tỷ lệ Train | Tỷ lệ Val |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | T-shirt/top | 5,998 | 4,798 | 1,200 | 79.99% | 20.01% |
| `1` | Trouser | 5,996 | 4,797 | 1,199 | 80.00% | 20.00% |
| `2` | Pullover | 5,988 | 4,790 | 1,198 | 79.99% | 20.01% |
| `3` | Dress | 5,997 | 4,798 | 1,199 | 80.01% | 19.99% |
| `4` | Coat | 5,995 | 4,796 | 1,199 | 80.00% | 20.00% |
| `5` | Sandal | 6,000 | 4,800 | 1,200 | 80.00% | 20.00% |
| `6` | Shirt | 5,989 | 4,791 | 1,198 | 80.00% | 20.00% |
| `7` | Sneaker | 5,996 | 4,797 | 1,199 | 80.00% | 20.00% |
| `8` | Bag | 6,000 | 4,800 | 1,200 | 80.00% | 20.00% |
| `9` | Ankle boot | 5,998 | 4,798 | 1,200 | 79.99% | 20.01% |

- **Bước 4 — Duỗi phẳng & Chuẩn hóa Min-Max (`X / 255.0 → [0.0, 1.0]`):**
  - Đã bỏ hẳn nhánh `global_zscore` theo **Phương án B** (`2026-12-24`) để giữ nền đen bằng `0.0` và đơn giản hóa pipeline.
  - Đầu vào chuẩn cho PyTorch: `X` có `shape = (N, 784)`, `dtype = float32`; nhãn `y` có `shape = (N,)`, `dtype = int64`.
  - Kiểm chứng tương thích `torch.nn.Linear(784, 10)` và `torch.nn.CrossEntropyLoss()`: `logits = (16, 10)`, `loss = 2.3173` (finite).

| Method | Split | Shape | Dtype | Min | Max | Mean | Std |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `minmax` | Train | `(47965, 784)` | `float32` | `0.0000` | `1.0000` | `0.2860` | `0.3526` |
| `minmax` | Val | `(11992, 784)` | `float32` | `0.0000` | `1.0000` | `0.2863` | `0.3536` |

*(Tập Test giữ nguyên, chỉ gọi `PixelScaler.load(...).transform(x_test_raw)` ở Bước 7.)*

- **Danh sách `10` file đầu ra tại `d:\DL\lab1\output\preprocessing\` (`8` file dữ liệu/báo cáo `87.59 MB` + `2` hình PNG kiểm chứng `428.7 KB`):**

| File | Dung lượng | Theo dõi Git |
| :--- | :---: | :---: |
| `step3_1_dedup/train_dedup.npz` | `25.30 MB` | Ignored (`.gitignore`) |
| `step3_1_dedup/dedup_summary.json` | `1.01 KB` | Tracked |
| `step3_1_dedup/removed_duplicates_by_class.csv` | `0.16 KB` | Tracked |
| `step3_2_split/train_val_split_raw.npz` | `25.21 MB` | Ignored (`.gitignore`) |
| `step3_2_split/class_distribution.csv` | `0.44 KB` | Tracked |
| `step3_2_split/split_summary.json` | `0.22 KB` | Tracked |
| `step4_scaled/mlp_data_minmax.npz` | `37.09 MB` | Ignored (`.gitignore`) |
| `step4_scaled/scaler_minmax.json` | `0.07 KB` | Tracked |
| `plots/scaling_and_split_verification.png` | `303.1 KB` | Tracked |
| `plots/scaled_sample_verification.png` | `125.6 KB` | Tracked |

---

### 4.4. Kết quả Bước 5 — Baseline Softmax vs MLP v1 (`output/training/`, tập Validation `11,992` mẫu)

- **Thiết lập công bằng:** `CPU (torch 2.16.0+cpu)`, `CrossEntropyLoss`, `Adam (lr = 1e-3, wd = 0.0)`, `batch_size = 128`, `epochs = 20`, `RANDOM_SEED = 42`. Tập Test vẫn khóa tuyệt đối cho tới Bước 7.

| Mô hình | #Params | Best Epoch | Train Acc | Val Acc | Gap (Train−Val) | Val Loss | Macro-F1 | Shirt F1 | TG/epoch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_softmax` | `7,850` | `20` | `86.59%` | `85.61%` | `+0.99%` | `0.4152` | `85.61%` | `63.40%` | `0.63s` |
| `mlp_v1_plain` | `235,146` | `16` | `92.49%` | **`89.79%`** | `+2.70%` | **`0.3139`** | **`89.77%`** | **`73.07%`** | `1.12s` |

- **Nhận xét kỹ thuật từ kết quả Bước 5:**
  - MLP v1 tăng **`+4.18%` Val Accuracy**, **`+4.16%` Macro-F1**, giảm `Val Loss` từ `0.4152 → 0.3139`.
  - Mức tăng mạnh nhất rơi đúng vào **cụm áo** như dự đoán từ EDA: **`6: Shirt` `+9.67%`** (`63.40% → 73.07%`), **`2: Pullover` `+9.14%`** (`74.11% → 83.25%`), **`4: Coat` `+6.71%`** (`75.84% → 82.55%`).
  - **Dấu hiệu overfitting rõ ở `mlp_v1_plain`:** tới epoch `20`, `Train Acc = 93.59%` nhưng `Val Acc = 89.35%` (gap **`+4.24%`**) và `Val Loss` chững quanh `0.31–0.33` trong khi `Train Loss` lao xuống `0.1715` → **cơ sở trực tiếp để Bước 6 thêm Regularization (`BatchNorm1d`, `Dropout`, `Weight Decay`, scheduler/tuning)**.
  - **Cặp nhầm lẫn lớn nhất của `mlp_v1_plain` (Confusion Matrix):** `Shirt → T-shirt/top` (`164`, `13.7%`), `Coat → Pullover` (`124`, `10.3%`), `T-shirt/top → Shirt` (`101`, `8.4%`), `Shirt → Pullover` (`101`, `8.4%`).

---

### 4.5. Kết quả Bước 6 — L2 Regularization thuần (`output/optimization/`, Validation `11,992` mẫu)

- **Thiết lập có kiểm soát:** `FashionMLP(784 → 256 → 128 → 10, ReLU)`, `Adam (lr = 1e-3)`, `batch_size = 128`, `epochs = 25`, `RANDOM_SEED = 42`. Phạt tường minh $\lambda_2 \sum_{w \in W} w^2$ **chỉ trên `weight` (không phạt `bias`)**; `val_loss` ghi nhận **Cross-Entropy thuần**.

| Mô hình | `λ₂` | Best Epoch | Train Acc | Val Acc | Gap (Train−Val) | Val Loss | Macro-F1 | Shirt F1 | `||W||₂` | TG/epoch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mlp_v1_plain` | `0.0` | `16` | `92.49%` | **`89.79%`** | `+2.70%` | `0.3139` | **`89.77%`** | `73.07%` | `46.89` | `1.40s` |
| `mlp_l2_1e-4` | `1e-4` | `21` | `92.16%` | `89.58%` | `+2.58%` | **`0.2964`** | `89.58%` | **`73.96%`** | `23.38` | `5.15s` |
| `mlp_l2_5e-4` | `5e-4` | `23` | `90.13%` | `88.95%` | `+1.18%` | `0.3081` | `88.89%` | `71.94%` | `13.62` | `6.69s` |
| `mlp_l2_1e-3` | `1e-3` | `24` | `88.92%` | `88.27%` | **`+0.65%`** | `0.3347` | `88.17%` | `70.70%` | `10.73` | `5.93s` |

- **Phân tích kỹ thuật:**
  - `||W||₂` giảm đơn điệu đúng lý thuyết (`46.89 → 23.38 → 13.62 → 10.73`), `Overfit Gap` thu hẹp đơn điệu (`+2.70% → +2.58% → +1.18% → +0.65%`).
  - **`mlp_l2_1e-4`** đạt **`Val Loss` thấp nhất (`0.2964`, `-0.0175`)** và **`Shirt F1` cao nhất (`73.96%`, `+0.89%`)** — hiệu chỉnh xác suất tốt hơn `mlp_v1_plain`.
  - **`mlp_l2_5e-4` và `mlp_l2_1e-3`** rơi vào **underfitting** (cả Train và Val cùng tụt rõ).
  - Theo tiêu chí đã khóa `max(val_acc), tie-break min(val_loss)` ghi trong `output/optimization/best_model_selection.json`, **`mlp_v1_plain` (`89.79%`)** được chọn mặc định (hơn `mlp_l2_1e-4` đúng `0.22%` Accuracy). Có thể cân nhắc cùng người dùng chọn `mlp_v1_plain` hay `mlp_l2_1e-4` (tốt hơn về `Val Loss` và `Shirt F1`) trước khi mở Test ở Bước 7.

---

### 4.6. Kết quả Bước 7 — Final Evaluation & High-Loss Error Analysis (`output/evaluation/`, Test `10,000` mẫu)

- **Mô hình cuối đã chốt:** `mlp_v1_plain` (`FashionMLP(784 → 256 → 128 → 10, ReLU)`, `235,146` tham số, `best_epoch = 16`, `||W||₂ = 46.89`), mở `fashion-mnist_test.csv` **đúng `1` lần** (không khử trùng lặp), chuẩn hóa bằng `PixelScaler.load("output/preprocessing/step4_scaled/scaler_minmax.json")`.

| Chỉ số | Validation (`11,992` mẫu) | Test (`10,000` mẫu) | Chênh lệch (`Test − Val`) |
| :--- | :---: | :---: | :---: |
| **Accuracy (%)** | `89.79%` | **`89.96%`** | `+0.17%` |
| **Cross-Entropy Loss** | `0.3139` | **`0.3056`** | `-0.0083` |
| **Macro-F1 (%)** | `89.77%` | **`89.93%`** | `+0.16%` |
| **Shirt F1 — lớp 6 (%)** | `73.07%` | `71.94%` | `-1.13%` |

- **Phân tích lỗi & hành vi tự tin (calibration):**
  - Tổng số ca đoán sai: **`1,004 / 10,000` (`10.04%`)**; trong đó **`206` ca (`20.5%` tổng số lỗi)** mô hình đoán sai với độ tự tin **`P ≥ 90%`** (xác nhận cảnh báo từ `||W||₂ = 46.89` ở Bước 6).
  - Độ tự tin trung bình: nhóm đúng **`94.77%`** (`mean loss = 0.0632`) vs nhóm sai **`71.87%`** (`mean loss = 2.4772`).
  - **Top cặp nhầm lẫn lớn nhất trên Test:** `Shirt → T-shirt/top` (`163`, `16.3%`), `Coat → Pullover` (`92`, `9.2%`), `T-shirt/top → Shirt` (`87`, `8.7%`), `Shirt → Pullover` (`67`, `6.7%`), `Pullover → Shirt` (`65`, `6.5%`), `Shirt → Coat` (`61`, `6.1%`), `Pullover → Coat` (`55`, `5.5%`).
  - **Phát hiện trực quan từ Top 20 High-Loss gallery:** nhiều ca loss cao nhất là mẫu ngoại lai hình dáng / nghi ngờ lỗi nhãn gốc (vd: `#1 idx=4451` và `#4 idx=6541` áo hai dây giống quai `Bag`, `#3 idx=5232` giống `T-shirt/top` nhưng nhãn `Dress`, `#11 idx=4901` ảnh ghép cả áo lẫn quần nhãn `Trouser`, `#5 idx=4640` túi nhỏ ngang `Cov = 23%` đoán `Sneaker`).

---

## 5. Đầu việc đang mở & Bước tiếp theo (Open Items & Next Steps)

1. **Hoàn tất trọn vẹn `7/7` bước Lab 1 (Fashion-MNIST + MLP).**
2. **Đầu việc phụ (khi người dùng yêu cầu):** Commit & push Bước 7 (`src/config.py`, `src/evaluation.py`, `src/evaluation_plots.py`, `output/evaluation/`, `logs/progress-log.md`) lên nhánh `feat/lab1-mlp-training-l2` (hoặc tạo PR gộp vào `main`).
3. **Hướng mở rộng nếu làm tiếp:** Thử nghiệm **CNN** (tận dụng cấu trúc không gian 2D để vượt trần ~`90%` của MLP) hoặc so sánh `AdamW` + LR scheduler + `L2` nhỏ hơn (`3e-5`, `5e-5`).
