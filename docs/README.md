<div align="center">

# Lab 1: Phân Loại Ảnh Thời Trang Fashion-MNIST (MLP + PyTorch)
### Fashion-MNIST CSV · EDA, Dedup, Stratified Split, Min-Max Scaling, Baseline vs MLP, L2 Regularization & Final Test Evaluation

<p>
  <img src="https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.16-ee4c2c?style=for-the-badge&logo=pytorch" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Topic-Image%20Classification-brightgreen?style=for-the-badge" alt="Image Classification" />
  <img src="https://img.shields.io/badge/Dataset-Fashion--MNIST-orange?style=for-the-badge" alt="Fashion-MNIST" />
  <img src="https://img.shields.io/badge/Library-NumPy%20%7C%20Pandas%20%7C%20Matplotlib%20%7C%20Seaborn-purple?style=for-the-badge" alt="Libraries" />
</p>

| Thuộc tính | Chi tiết |
| :--- | :--- |
| **Dữ liệu chính (Dataset)** | **Kaggle Fashion-MNIST** ([`zalando-research/fashionmnist`](https://www.kaggle.com/datasets/zalando-research/fashionmnist)) — ảnh grayscale `28 × 28` (`784` pixel), `10` lớp trang phục, `60,000` train + `10,000` test *(chỉ dùng bộ `.csv`, không trộn `ubyte`)* |
| **Loại bài toán** | Multi-class Image Classification (`10` lớp: `0..9`, cân bằng tuyệt đối) |
| **Pipeline Tiền xử lý** | Kiểm tra schema/EDA → Khử trùng lặp chính xác → Stratified Split `80/20` → Chuẩn hóa `PixelScaler` (Min-Max `/ 255.0` về `[0, 1]`, **giữ nguyên `784` pixel, bỏ PCA**) |
| **Pipeline Huấn luyện & Tối ưu** | PyTorch `Tensor → Dataset → DataLoader`, `SoftmaxRegression` (Baseline) vs `FashionMLP (784 → 256 → 128 → 10, ReLU)`, khảo sát L2 thuần trên `weight` ($\lambda_2 \in \{10^{-4}, 5\times10^{-4}, 10^{-3}\}$) |
| **Kỹ thuật thẩm định** | Stratified Train/Validation Split (`seed = 42`, `0` trùng chéo) + Tập Test độc lập (`10,000` mẫu, mở đúng `1` lần duy nhất ở Bước 7) |
| **Độ đo đánh giá** | `Accuracy` (chỉ số chính), kết hợp `Cross-Entropy Loss`, `Macro-F1`, `Precision/Recall/F1` từng lớp (`6: Shirt` khó nhất), `Confusion Matrix` và `High-Loss Error Analysis` |
| **Mô hình chốt & Kết quả Test** | **`mlp_v1_plain`** (`235,146` tham số, `best_epoch = 16`) — **`Test Acc = 89.96%`**, **`Test Loss = 0.3056`**, **`Macro-F1 = 89.93%`**, `Shirt F1 = 71.94%` |

</div>

---

## 1. Giới Thiệu Dự Án & Tổng Quan Pipeline

Dự án hoàn thiện trọn vẹn **`7/7` bước** của bài thực hành **Fashion-MNIST Classification** bằng **MLP (NumPy + PyTorch)** với kỷ luật chống rò rỉ dữ liệu (data leakage) nghiêm ngặt:

* **Bước 1–2 (Cấu hình & EDA):** Định nghĩa bài toán, khóa metrics và seed (`42`); khảo sát toàn diện `fashion-mnist_train.csv` (`60,000 × 785`): `5/5` tiêu chí schema đạt, `0` giá trị `NaN`, phát hiện `4` pixel góc có `std < 1.0` (tránh `Per-pixel Z-score`), cụm `4` lớp áo giống nhau cao (`Coat ↔ Shirt Cosine = 0.9875`), và giữ lại `1,502` ảnh ngoại lai độ phủ (`1.5×IQR`) để đối chiếu bằng **High-Loss** ở Bước 7.
* **Bước 3–4 (Làm sạch, Chia tập & Chuẩn hóa):** Khử `43` dòng trùng lặp chính xác (`60,000 → 59,957`, `0` xung đột nhãn); chia Stratified Train/Val **`47,965` / `11,992`** (`80% / 20%`, `0` ảnh trùng chéo); duỗi phẳng `(N, 784) float32` và chuẩn hóa **Min-Max `/ 255.0 → [0.0, 1.0]`** (chỉ `fit` trên Train). Đã bỏ nhánh **PCA** theo quyết định kỹ thuật để giữ trọn `784` pixel gốc cho MLP.
* **Bước 5–6 (Huấn luyện & Tối ưu L2 trên Validation):** Đối chiếu mốc tuyến tính `SoftmaxRegression` (`7,850` tham số) với `FashionMLP` thuần (`235,146` tham số); sau đó quét `3` mức **L2 Regularization thuần** ($\lambda_2 \in \{10^{-4}, 5\times10^{-4}, 10^{-3}\}$, không phạt `bias`, `val_loss` ghi nhận Cross-Entropy thuần).
* **Bước 7 (Đánh giá cuối cùng & Phân tích lỗi High-Loss):** Chốt **`mlp_v1_plain`** theo tiêu chí đã khóa `max(val_acc), tie-break min(val_loss)`, mở `fashion-mnist_test.csv` (`10,000` mẫu, không deduplicate Test) **đúng `1` lần**, nạp lại đúng `scaler_minmax.json` từ Bước 4, trực quan hóa **Lollipop (Top 10 cặp nhầm lẫn) + Dumbbell (`Val → Test F1`)**, lưới `Predicted vs Actual` và Top `20` ca lỗi **High-Loss**.

---

## 2. Cấu Trúc Thư Mục (Project Structure)

```text
lab1/
├── .gitignore                               # Bỏ qua data/*, models/*, *.npz, *.npy, __pycache__
├── data/                                    # Dữ liệu cục bộ (không commit file CSV nặng lên Git)
│   ├── fashion-mnist_train.csv              # Tập train (60,000 ảnh, 785 cột)
│   └── fashion-mnist_test.csv               # Tập test (10,000 ảnh, 785 cột)
├── docs/
│   ├── README.md                            # Tài liệu tổng quan & báo cáo kết quả bản final
│   └── conversation-history.md              # Lịch sử trao đổi & nhật ký quyết định kỹ thuật
├── logs/
│   └── progress-log.md                      # Nhật ký tiến độ chi tiết 7/7 bước
├── models/                                  # Checkpoint trọng số tốt nhất (.pt, ignored trên Git)
│   ├── baseline_softmax_best.pt
│   ├── mlp_v1_plain_best.pt
│   ├── mlp_l2_1e-4_best.pt
│   ├── mlp_l2_5e-4_best.pt
│   └── mlp_l2_1e-3_best.pt
├── notebooks/
│   └── fashion_mnist_mlp_v2.ipynb           # Notebook final (36 cells, 23/23 code cells đã chạy)
├── output/
│   ├── eda/                                 # 18 biểu đồ PNG của bước EDA
│   ├── preprocessing/                       # Báo cáo dedup, split, scaler & 2 PNG kiểm chứng
│   │   ├── step3_1_dedup/
│   │   ├── step3_2_split/
│   │   ├── step4_scaled/
│   │   └── plots/
│   ├── training/                            # Lịch sử, tổng hợp, so sánh & 2 PNG Bước 5
│   │   └── plots/
│   ├── optimization/                        # Kết quả quét 3 mức L2, best selection & 2 PNG Bước 6
│   │   └── plots/
│   └── evaluation/                          # 5 báo cáo Test & 3 PNG Bước 7 (Lollipop/Dumbbell, Gallery, High-Loss)
│       └── plots/
└── src/                                     # 11 module Python tách rõ logic & trực quan hóa
    ├── __init__.py
    ├── config.py                            # Hằng số, đường dẫn, RANDOM_SEED = 42, check_environment()
    ├── data_loader.py                       # Nạp CSV uint8 & reshape ảnh 28×28
    ├── eda_stats.py                         # Thống kê EDA thuần (schema 5 tiêu chí, cosine similarity)
    ├── eda_plots.py                         # Sinh 18 biểu đồ trực quan hóa EDA
    ├── preprocessing.py                     # Dedup, Stratified Split, PixelScaler (Min-Max save/load)
    ├── preprocessing_plots.py               # 2 biểu đồ kiểm chứng sau chuẩn hóa
    ├── models.py                            # SoftmaxRegression & FashionMLP
    ├── trainer.py                           # DataLoader, loop train, L2 bỏ bias, metric NumPy thuần
    ├── training_plots.py                    # Biểu đồ Bước 5 & Bước 6
    ├── evaluation.py                        # Nạp checkpoint, đánh giá Test 1 lần & High-Loss Analysis
    └── evaluation_plots.py                  # 3 biểu đồ Bước 7 (Lollipop/Dumbbell, Pred vs Actual, High-Loss)
```

---

## 3. Danh Mục Tài Liệu & Báo Cáo Kỹ Thuật

* **Notebook final (đã chạy đủ `23/23` code cells kèm output):**
  * [`notebooks/fashion_mnist_mlp_v2.ipynb`](../notebooks/fashion_mnist_mlp_v2.ipynb)
* **Tài liệu & nhật ký:**
  * [`docs/conversation-history.md`](conversation-history.md) — Lịch sử trao đổi và `17` quyết định kỹ thuật đã chốt.
  * [`logs/progress-log.md`](../logs/progress-log.md) — Báo cáo tiến độ và kiểm chứng từng bước (`7/7` hoàn tất).
* **Báo cáo kiểm chứng Tiền xử lý (`output/preprocessing/`):**
  * [`dedup_summary.json`](../output/preprocessing/step3_1_dedup/dedup_summary.json) — Thống kê `43` dòng trùng lặp đã loại (`0` xung đột nhãn).
  * [`split_summary.json`](../output/preprocessing/step3_2_split/split_summary.json) — Thống kê Stratified Split `47,965` Train / `11,992` Val.
  * [`scaler_minmax.json`](../output/preprocessing/step4_scaled/scaler_minmax.json) — Tham số `PixelScaler` (`scale_factor = 255.0`).
* **Báo cáo Huấn luyện, Tối ưu & Đánh giá Test:**
  * [`step5_model_comparison.csv`](../output/training/step5_model_comparison.csv) — So sánh `baseline_softmax` vs `mlp_v1_plain`.
  * [`step6_l2_comparison.csv`](../output/optimization/step6_l2_comparison.csv) — So sánh `mlp_v1_plain` vs `3` mức L2 thuần.
  * [`best_model_selection.json`](../output/optimization/best_model_selection.json) — Quyết định chọn mô hình cuối theo tiêu chí đã khóa.
  * [`test_evaluation_summary.json`](../output/evaluation/test_evaluation_summary.json) — Tổng hợp chỉ số Test, calibration & generalization gap.
  * [`test_per_class_metrics.csv`](../output/evaluation/test_per_class_metrics.csv) — Precision / Recall / F1 từng lớp (`Test` vs `Val`).
  * [`test_confusion_matrix.csv`](../output/evaluation/test_confusion_matrix.csv) — Ma trận nhầm lẫn đầy đủ `10×10` trên Test.
  * [`test_high_loss_errors.csv`](../output/evaluation/test_high_loss_errors.csv) — Top `50` ca đoán sai có Cross-Entropy Loss cao nhất.

---

## 4. Hướng Dẫn Cài Đặt & Chạy Lại (Setup & Quickstart)

Yêu cầu Python `>= 3.10` (môi trường đã kiểm chứng: Python `3.11.9`, PyTorch `2.16.0+cpu`, NumPy `2.4.6`, Pandas `3.1.2`, Matplotlib `3.11.2`, Seaborn `0.13.2`). Không cần cài `scikit-learn`.

```powershell
# 1. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt các thư viện cần thiết
pip install torch numpy pandas matplotlib seaborn jupyter

# 3. Đặt 2 file CSV từ Kaggle (zalando-research/fashionmnist) vào thư mục data/
#    - data/fashion-mnist_train.csv
#    - data/fashion-mnist_test.csv

# 4. Mở và xem hoặc chạy lại toàn bộ notebook
jupyter notebook notebooks/fashion_mnist_mlp_v2.ipynb
```

> Lưu ý: Không trộn dữ liệu `*-idx*-ubyte` với `.csv` vì hai bộ không dùng cùng split (tập test chỉ giao nhau `1,291 / 10,000` mẫu).

---

## 5. Kết Quả Thực Nghiệm (Experiments)

### 5.1. So sánh `5` mô hình trên tập Validation (`11,992` mẫu)

Thiết lập chung: `Min-Max [0, 1]`, `CrossEntropyLoss`, `Adam (lr = 1e-3)`, `batch_size = 128`, `RANDOM_SEED = 42`, CPU. *(Bước 5 chạy `20` epochs; Bước 6 chạy `25` epochs với phạt L2 tường minh $\lambda_2 \sum_{w \in W} w^2$, không phạt `bias`.)*

| Mô hình | #Params | `λ₂` | Best Ep | Train Acc | Val Acc | Gap (Train−Val) | Val Loss (CE) | Macro-F1 | Shirt F1 | `\|\|W\|\|₂` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_softmax` | `7,850` | `0.0` | `20` | `86.59%` | `85.61%` | `+0.99%` | `0.4152` | `85.61%` | `63.40%` | `22.91` |
| **`mlp_v1_plain`** *(chốt)* | `235,146` | `0.0` | `16` | `92.49%` | **`89.79%`** | `+2.70%` | `0.3139` | **`89.77%`** | `73.07%` | `46.89` |
| `mlp_l2_1e-4` | `235,146` | `1e-4` | `21` | `92.16%` | `89.58%` | `+2.58%` | **`0.2964`** | `89.58%` | **`73.96%`** | `23.38` |
| `mlp_l2_5e-4` | `235,146` | `5e-4` | `23` | `90.13%` | `88.95%` | `+1.18%` | `0.3081` | `88.89%` | `71.94%` | `13.62` |
| `mlp_l2_1e-3` | `235,146` | `1e-3` | `24` | `88.92%` | `88.27%` | **`+0.65%`** | `0.3347` | `88.17%` | `70.70%` | `10.73` |

### 5.2. Đánh giá cuối cùng trên tập Test (`10,000` mẫu — `mlp_v1_plain`)

| Chỉ số | Validation (`11,992` mẫu) | Test (`10,000` mẫu) | `Δ (Test − Val)` |
| :--- | :---: | :---: | :---: |
| **Accuracy (%)** | `89.79%` | **`89.96%`** | `+0.17%` |
| **Cross-Entropy Loss** | `0.3139` | **`0.3056`** | `-0.0083` |
| **Macro-F1 (%)** | `89.77%` | **`89.93%`** | `+0.16%` |
| **Shirt F1 — lớp 6 (%)** | `73.07%` | `71.94%` | `-1.13%` |

- **Tổng số ca đoán sai trên Test:** `1,004 / 10,000` (`10.04%`), trong đó **`206` ca (`20.5%` tổng số lỗi)** sai với độ tự tin **`P ≥ 90%`** (`mean conf`: đúng `94.77%` vs sai `71.87%`; `mean loss`: đúng `0.0632` vs sai `2.4772`).
- **Top `5` cặp nhầm lẫn lớn nhất trên Test:** `Shirt → T-shirt/top` (`163`, `16.3%`), `Coat → Pullover` (`92`, `9.2%`), `T-shirt/top → Shirt` (`87`, `8.7%`), `Shirt → Pullover` (`67`, `6.7%`), `Pullover → Shirt` (`65`, `6.5%`).

### 5.3. Biểu đồ trực quan tiêu biểu

**Bước 5 — Đường cong học: Baseline Softmax vs MLP v1**
![Step 5 Learning Curves](../output/training/plots/step5_learning_curves.png)

**Bước 6 — So sánh tác động của L2 Regularization thuần**
![Step 6 L2 Comparison](../output/optimization/plots/step6_l2_comparison.png)

**Bước 7 — Top 10 cặp nhầm lẫn (Lollipop) & Dumbbell F1 (`Val → Test`)**
![Step 7 Test Error Lollipop and F1 Dumbbell](../output/evaluation/plots/step7_test_confusion_and_f1.png)

**Bước 7 — Lưới ảnh `Predicted vs Actual` (`10` đúng + `10` sai)**
![Step 7 Predicted vs Actual Gallery](../output/evaluation/plots/step7_predicted_vs_actual_gallery.png)

**Bước 7 — Top `20` ca lỗi High-Loss trên tập Test**
![Step 7 High-Loss Errors Gallery](../output/evaluation/plots/step7_high_loss_errors_gallery.png)

### 5.4. Nhận xét kỹ thuật trọng tâm

- **Hiệu quả của tầng ẩn phi tuyến:** `mlp_v1_plain` vượt trội `baseline_softmax` (`+4.18%` Val Acc, giảm mạnh loss `0.4152 → 0.3139`), cải thiện rõ nhất đúng vào cụm áo (`Shirt +9.67%`, `Pullover +9.14%`, `Coat +6.71%`).
- **Đánh đổi giữa `mlp_v1_plain` và `mlp_l2_1e-4`:** `mlp_l2_1e-4` giảm chuẩn trọng số gần một nửa (`46.89 → 23.38`), cho **`Val Loss` thấp nhất (`0.2964`)** và **`Shirt F1` cao nhất (`73.96%`)**, trong khi `mlp_v1_plain` thắng nhẹ `0.21%` Val Acc (`26/11,992` ảnh — nhỏ hơn sai số chuẩn `~0.28%`). Hai mức `5e-4` và `1e-3` phạt quá nặng gây **underfitting**. Dự án giữ kỷ luật chọn `mlp_v1_plain` theo đúng tiêu chí đã khóa trước khi mở Test (`max(val_acc)`).
- **Khép vòng phân tích lỗi High-Loss trên Test:** `||W||₂ = 46.89` khiến `20.5%` ca sai có độ tự tin `P ≥ 90%`. Quan sát trực tiếp Top `20` ca loss cao nhất cho thấy nhiều ảnh là ngoại lai hình dáng hoặc nghi ngờ lỗi nhãn gốc — điển hình: `#1 idx=4451` và `#4 idx=6541` (áo hai dây trắng giống quai `Bag`, đoán `Bag` `P = 100%`), `#3 idx=5232` (dạng áo thun nhưng nhãn `Dress`), `#11 idx=4901` (ảnh ghép cả áo lẫn quần nhưng nhãn `Trouser`).

---

## 6. Quy Ước, Tái Lập & Hướng Phát Triển (Conventions, Reproducibility & Next Steps)

- **Random Seed:** Cố định `RANDOM_SEED = 42` trong [`src/config.py`](../src/config.py) cho Python, NumPy và PyTorch.
- **Chống Data Leakage:** Mọi thống kê và chuẩn hóa (`PixelScaler`) chỉ `fit` trên tập Train sau khi đã tách Stratified Train/Val; tập Test (`10,000` mẫu) giữ nguyên độc lập và mở đúng `1` lần duy nhất.
- **Độc lập thư viện:** Tiền xử lý và tính metrics viết thuần bằng NumPy/Pandas (không phụ thuộc `scikit-learn`); toàn bộ code có chú thích tiếng Việt và tách riêng module logic khỏi module vẽ biểu đồ.
- **Quản lý Git:** `.gitignore` chặn dữ liệu thô (`data/*`), trọng số (`models/*`), và mảng nhị phân (`output/preprocessing/**/*.{npz,npy}`). Bản final trên nhánh `feat/lab1-final` đính kèm sẵn notebook đã chạy đủ output [`notebooks/fashion_mnist_mlp_v2.ipynb`](../notebooks/fashion_mnist_mlp_v2.ipynb) (`5.74 MB`).
- **Hạn chế & hướng phát triển:** Kiến trúc MLP duỗi phẳng `784` pixel bỏ mất cấu trúc không gian 2D nên chạm trần quanh `~90%` (tập trung lỗi ở `Shirt / T-shirt/top / Pullover / Coat`). Hướng mở rộng tiếp theo: chuyển sang **CNN** (tận dụng tích chập 2D) hoặc thử **`AdamW` + Learning Rate Scheduler** kết hợp dải L2 nhỏ hơn (`3e-5`, `5e-5`) và `Dropout`/`BatchNorm`.
