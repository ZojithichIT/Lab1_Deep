# BÁO CÁO TỔNG HỢP LAB 1: PHÂN LOẠI ẢNH FASHION-MNIST (MLP + PYTORCH)

<div align="center">

**Bộ dữ liệu:** Kaggle Fashion-MNIST (`60,000` train + `10,000` test · ảnh grayscale `28 × 28`, `10` lớp)  
**Notebook thực thi:** [`notebooks/fashion_mnist_mlp_v2.ipynb`](../notebooks/fashion_mnist_mlp_v2.ipynb) | **Bảng log chuẩn:** [`logs/model_comparison_summary.txt`](../logs/model_comparison_summary.txt)

</div>

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Báo cáo tổng hợp toàn bộ quy trình `7/7` bước và kết quả thực nghiệm của **Lab 1 — Phân loại ảnh thời trang Fashion-MNIST** với 2 nhóm mô hình (`SoftmaxRegression` tuyến tính vs `FashionMLP` kết hợp khảo sát L2 thuần):

* **Mô hình chốt (`Best Model` theo tiêu chí khóa trước `max(val_acc)`):** **`mlp_v1_plain`** (`784 → 256 → 128 → 10`, `ReLU`, `235,146` tham số, `best_epoch = 18`).
* **Kết quả trên Validation (`11,992` mẫu):** **`Val Acc = 89.91%`**, **`Val Loss = 0.3086`**, **`Macro-F1 = 89.91%`**, **`Shirt F1 = 74.22%`** (vượt mốc tuyến tính `baseline_softmax` `+4.30%` Accuracy và `+10.82%` Shirt F1).
* **Kết quả trên tập Test độc lập (`10,000` mẫu, mở đúng 1 lần):** **`Test Acc = 89.68%`** ($\Delta = -0.23\%$), **`Test Loss = 0.3079`**, **`Macro-F1 = 89.67%`**, **`Shirt F1 = 72.82%`** — khẳng định khả năng tổng quát hóa tốt, không bị overfit vào Validation.

---

## 2. Dữ Liệu & Tiền Xử Lý (Bước 1 – Bước 4)

* **EDA & Chất lượng:** `60,000` mẫu train, `0` giá trị `NaN`, cân bằng `6,000` mẫu/lớp, phát hiện `4` pixel góc có `std < 1.0` và cụm `4` lớp áo giống nhau cao (`Coat ↔ Shirt Cosine ≈ 0.99`).
* **Khử trùng lặp & Chia tập:** Loại `43` dòng trùng chính xác (`0` xung đột nhãn) → `59,957` ảnh duy nhất; chia Stratified Train/Val `80/20` (`47,965` / `11,992`, `0` trùng chéo, `seed = 42`).
* **Chuẩn hóa:** Min-Max `/ 255.0 → [0.0, 1.0]` (`float32`, chỉ `fit` trên Train), giữ nguyên `784` pixel và bỏ nhánh PCA.

![Kiểm chứng phân phối Trước/Sau Min-Max và Stratified Split](../output/preprocessing/plots/scaling_and_split_verification.png)

*(Xem chi tiết tại: [`01_data_understanding_and_eda.md`](01_data_understanding_and_eda.md) & [`02_preprocessing_and_scaling.md`](02_preprocessing_and_scaling.md))*

---

## 3. Bảng Xếp Hạng `5` Mô Hình & Kết Quả Test (Bước 5 – Bước 7)

| Hạng | Mô hình | Kiến trúc / `λ₂` | Best Ep | Train Acc | Val Acc | Val Loss | Macro-F1 | Shirt F1 | `\|\|W\|\|₂` |
|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **`mlp_v1_plain`** *(chốt)* | `MLP`, `λ₂ = 0` | `18/20` | `93.12%` | **`89.91%`** | **`0.3086`** | **`89.91%`** | **`74.22%`** | `49.64` |
| **#2** | `mlp_l2_1e-4` | `MLP`, `λ₂ = 1e-4` | `24/25` | `92.66%` | `89.66%` | `0.3100` | `89.57%` | `72.54%` | `23.68` |
| **#3** | `mlp_l2_5e-4` | `MLP`, `λ₂ = 5e-4` | `24/25` | `90.28%` | `88.98%` | `0.3147` | `88.85%` | `71.71%` | `13.59` |
| **#4** | `mlp_l2_1e-3` | `MLP`, `λ₂ = 1e-3` | `23/25` | `88.83%` | `88.56%` | `0.3267` | `88.49%` | `69.95%` | `10.78` |
| **#5** | `baseline_softmax` | `Linear`, `λ₂ = 0` | `20/20` | `86.59%` | `85.61%` | `0.4152` | `85.61%` | `63.40%` | `22.91` |

* **Đánh giá cuối cùng trên Test (`10,000` mẫu — `mlp_v1_plain`):** `Test Acc = 89.68%` (`8,968` đúng / `1,032` sai), `Test Loss = 0.3079`, `Macro-F1 = 89.67%`.
* **Phân tích lỗi:** Có `224` ca sai tự tin cao (`P ≥ 90%`, chiếm `21.71%` tổng số lỗi). Các nhầm lẫn chủ yếu tập trung vào cụm áo (`Shirt → T-shirt/top`: `129`, `T-shirt/top → Shirt`: `114`, `Pullover → Coat`: `85`) và các ảnh ngoại lai/mơ hồ nhãn ở Top High-Loss.

![Đường cong học Baseline vs MLP v1](../output/training/plots/step5_learning_curves.png)
![So sánh 4 biến thể L2](../output/optimization/plots/step6_l2_comparison.png)
![Top 10 cặp nhầm lẫn và F1 Val vs Test](../output/evaluation/plots/step7_test_confusion_and_f1.png)
![Top 20 ca lỗi High-Loss trên tập Test](../output/evaluation/plots/step7_high_loss_errors_gallery.png)

*(Xem chi tiết tại: [`03_baseline_and_mlp_training.md`](03_baseline_and_mlp_training.md), [`04_l2_regularization_and_model_selection.md`](04_l2_regularization_and_model_selection.md) & [`05_test_evaluation_and_error_analysis.md`](05_test_evaluation_and_error_analysis.md))*

---

## 4. Danh Mục Tài Liệu & Log Thực Nghiệm

* **Tài liệu từng giai đoạn:**
  * [`01_data_understanding_and_eda.md`](01_data_understanding_and_eda.md)
  * [`02_preprocessing_and_scaling.md`](02_preprocessing_and_scaling.md)
  * [`03_baseline_and_mlp_training.md`](03_baseline_and_mlp_training.md)
  * [`04_l2_regularization_and_model_selection.md`](04_l2_regularization_and_model_selection.md)
  * [`05_test_evaluation_and_error_analysis.md`](05_test_evaluation_and_error_analysis.md)
* **Hệ thống log thực nghiệm (`logs/`):**
  * [`logs/experiments_history.json`](../logs/experiments_history.json) — lịch sử chạy kèm cấu hình môi trường & hyperparameters
  * [`logs/metrics_leaderboard.csv`](../logs/metrics_leaderboard.csv) — bảng xếp hạng 5 mô hình
  * [`logs/model_comparison_summary.txt`](../logs/model_comparison_summary.txt) — báo cáo benchmark văn bản
  * [`logs/pipeline_training.log`](../logs/pipeline_training.log) — log mốc thực thi 7 bước
