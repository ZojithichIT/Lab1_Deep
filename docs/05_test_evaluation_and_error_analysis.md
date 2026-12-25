# 05. Đánh Giá Tập Test Độc Lập & Phân Tích Lỗi High-Loss (`Step 7`)

Tài liệu này chi tiết hóa **Bước 7** của Lab 1, tương ứng với [`src/evaluation.py`](../src/evaluation.py), [`src/evaluation_plots.py`](../src/evaluation_plots.py) và các báo cáo trong [`output/evaluation/`](../output/evaluation).

---

## 1. Quy Trình Đánh Giá Tập Test (`10,000` Mẫu)

* Tập kiểm thử `fashion-mnist_test.csv` (`10,000` mẫu, `1,000` mẫu/lớp, **không deduplicate**) được mở **đúng 1 lần duy nhất** sau khi đã chốt `mlp_v1_plain` ở Bước 6.
* Nạp lại đúng tham số chuẩn hóa [`scaler_minmax.json`](../output/preprocessing/step4_scaled/scaler_minmax.json) (`scale_factor = 255.0`, dải đầu ra `[0.0000, 1.0000]`, `mean = 0.2869`, `std = 0.3540`, `0 NaN`) và trọng số [`models/mlp_v1_plain_best.pt`](../models/mlp_v1_plain_best.pt) (`best_epoch = 18`).

---

## 2. Đối Chiếu Tổng Hợp: Validation vs Test (`mlp_v1_plain`)

| Chỉ số | Validation (`11,992` mẫu) | Test (`10,000` mẫu) | Chênh lệch $\Delta$ (`Test − Val`) |
| :--- | :---: | :---: | :---: |
| **Accuracy (%)** | `89.91%` | **`89.68%`** | `-0.23%` |
| **Cross-Entropy Loss** | `0.3086` | **`0.3079`** | `-0.0007` |
| **Macro-F1 (%)** | `89.91%` | **`89.67%`** | `-0.25%` |
| **Shirt F1 — lớp 6 (%)** | `74.22%` | **`72.82%`** | `-1.40%` |

* **Tổng quan sai số & độ tự tin (Calibration):**
  * Dự đoán đúng: **`8,968 / 10,000`** (`mean_conf = 94.99%`, `mean_loss = 0.0606`).
  * Dự đoán sai: **`1,032 / 10,000` (`10.32%`)** (`mean_conf = 71.43%`, `mean_loss = 2.4570`).
  * Số ca sai rất tự tin (`P ≥ 90%`): **`224` ca (`21.71%` tổng số lỗi)** — phản ánh đặc trưng của mô hình không dùng regularization (`||W||₂ = 49.64`) thường xuất xác suất rất gắt ngay cả khi nhầm.

---

## 3. Kết Quả Chi Tiết 10 Lớp & Ma Trận Nhầm Lẫn

| Nhãn | Tên lớp | Support | Precision | Recall | Test F1 | Val F1 | $\Delta$ F1 (`Test − Val`) |
|:---:|---|---:|---:|---:|---:|---:|---:|
| `0` | `T-shirt/top` | `1,000` | `83.70%` | `84.70%` | `84.19%` | `84.69%` | `-0.50%` |
| `1` | `Trouser` | `1,000` | `97.72%` | `98.70%` | **`98.21%`** | `98.21%` | `+0.00%` |
| `2` | `Pullover` | `1,000` | `85.58%` | `82.50%` | `84.01%` | `83.88%` | `+0.13%` |
| `3` | `Dress` | `1,000` | `91.91%` | `90.90%` | `91.40%` | `90.53%` | `+0.88%` |
| `4` | `Coat` | `1,000` | `83.68%` | `83.60%` | `83.64%` | `81.59%` | **`+2.05%`** |
| `5` | `Sandal` | `1,000` | `96.38%` | `95.90%` | `96.14%` | `97.32%` | `-1.18%` |
| `6` | `Shirt` | `1,000` | `72.64%` | `73.00%` | **`72.82%`** | `74.22%` | `-1.40%` |
| `7` | `Sneaker` | `1,000` | `95.20%` | `93.20%` | `94.19%` | `95.14%` | `-0.95%` |
| `8` | `Bag` | `1,000` | `95.61%` | `98.00%` | `96.79%` | `97.21%` | `-0.42%` |
| `9` | `Ankle boot` | `1,000` | `94.23%` | `96.30%` | `95.25%` | `96.35%` | `-1.10%` |

### Top 10 cặp nhầm lẫn lớn nhất trên Test
Khớp hoàn toàn với dự báo từ ma trận Cosine Similarity ở Bước 2, **`8/10` cặp nhầm lẫn hàng đầu nằm trọn trong cụm 4 lớp áo** (`Shirt`, `T-shirt/top`, `Pullover`, `Coat`):
1. `Shirt → T-shirt/top`: `129` (`12.9%`)
2. `T-shirt/top → Shirt`: `114` (`11.4%`)
3. `Pullover → Coat`: `85` (`8.5%`)
4. `Coat → Shirt`: `72` (`7.2%`)
5. `Coat → Pullover`: `61` (`6.1%`)
6. `Shirt → Pullover`: `61` (`6.1%`)
7. `Pullover → Shirt`: `60` (`6.0%`)
8. `Shirt → Coat`: `44` (`4.4%`)
9. `Sneaker → Ankle boot`: `40` (`4.0%`)
10. `Dress → Coat`: `28` (`2.8%`)

![Top 10 cặp nhầm lẫn (Lollipop) và Dumbbell F1 Val vs Test](../output/evaluation/plots/step7_test_confusion_and_f1.png)
![Lưới Predicted vs Actual trên tập Test](../output/evaluation/plots/step7_predicted_vs_actual_gallery.png)

---

## 4. Phân Tích Lỗi High-Loss (`test_high_loss_errors.csv`)

Quan sát Top các mẫu có Cross-Entropy Loss cao nhất trên Test cho thấy phần lớn rơi vào các ảnh **ngoại lai hình dáng** hoặc **nghi ngờ lỗi/mơ hồ nhãn gốc**:

| Rank | `test_idx` | Nhãn thật | Dự đoán | Loss | Xác suất đoán | Độ phủ (%) |
|:---:|---:|---|---|---:|---:|---:|
| `#1` | `4451` | `T-shirt/top` | `Bag` | `46.1947` | `100.00%` | `62.88%` |
| `#2` | `6517` | `Sandal` | `Bag` | `23.9607` | `97.08%` | `41.71%` |
| `#3` | `6541` | `T-shirt/top` | `Bag` | `17.4223` | `100.00%` | `70.54%` |
| `#4` | `5232` | `Dress` | `T-shirt/top` | `12.4241` | `99.59%` | `54.59%` |
| `#5` | `7402` | `Sandal` | `Sneaker` | `11.4228` | `99.99%` | `29.72%` |

![Top 20 ca lỗi High-Loss trên tập Test](../output/evaluation/plots/step7_high_loss_errors_gallery.png)

---

## 5. Hạn Chế & Hướng Phát Triển

* **Giới hạn kiến trúc MLP phẳng:** Duỗi ảnh $28 \times 28$ thành vector `784` chiều làm mất cấu trúc không gian 2D (đường viền cổ áo, khuy áo, họa tiết vải), khiến MLP chạm trần hiệu năng quanh `~90%` trên Fashion-MNIST.
* **Hướng cải tiến tiếp theo:**
  1. Chuyển sang **Mạng tích chập (CNN)** (`Conv2d + BatchNorm2d + MaxPool2d`) để khai thác đặc trưng không gian 2D.
  2. Thử nghiệm **`AdamW` + Cosine Annealing LR Scheduler** kết hợp `Dropout` (`0.2`–`0.3`) hoặc L2 nhẹ hơn ($\lambda_2 \in [10^{-5}, 5 \times 10^{-5}]$) để giảm tỷ lệ sai tự tin cao (`P ≥ 90%`).

---

**Bước trước:** [`04_l2_regularization_and_model_selection.md`](04_l2_regularization_and_model_selection.md) | **Tổng hợp:** [`report.md`](report.md)
