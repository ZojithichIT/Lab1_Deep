# 04. Tối Ưu Hóa Bằng L2 Regularization & Chọn Mô Hình Cuối (`Step 6`)

Tài liệu này chi tiết hóa **Bước 6** của Lab 1, tương ứng với [`src/trainer.py`](../src/trainer.py), [`src/training_plots.py`](../src/training_plots.py) và các báo cáo trong [`output/optimization/`](../output/optimization).

---

## 1. Công Thức L2 Thuần & Thiết Lập Thử Nghiệm

Để kiểm soát độ lớn trọng số (`||W||₂ = 49.64` trên `mlp_v1_plain`) mà không làm nhiễu thước đo Cross-Entropy trên tập Validation, hàm mục tiêu huấn luyện được cài đặt tường minh như sau:

$$\mathcal{L}_{\text{train}}(\theta) = \mathcal{L}_{\text{CE}}(y, \hat{y}) + \lambda_2 \sum_{w \in W} w^2$$

* **Không phạt `bias`:** Chỉ cộng bình phương của các ma trận trọng số (`weight`), bỏ qua vector `bias` (`weight_decay = 0.0` trong `Adam`).
* **Tách sạch `val_loss`:** Giá trị `val_loss` luôn là **Cross-Entropy thuần** để so sánh công bằng với `mlp_v1_plain`.
* **Dải khảo sát:** $\lambda_2 \in \{10^{-4}, 5 \times 10^{-4}, 10^{-3}\}$, huấn luyện `25` epochs, giữ nguyên kiến trúc `FashionMLP (784 → 256 → 128 → 10)`, `Adam (lr = 1e-3)`, `batch_size = 128`, `seed = 42`.

---

## 2. Bảng Đối Chiếu `4` Biến Thể MLP Trên Tập Validation (`11,992` Mẫu)

| Hạng | Mô hình | $\lambda_2$ | Best Ep | Train Acc | Val Acc | Gap (`Train − Val`) | Val Loss (CE) | Val Macro-F1 | Shirt F1 | `\|\|W\|\|₂` | Thời gian |
|:---:|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **`mlp_v1_plain`** *(chốt)* | `0.0` | `18/20` | `93.12%` | **`89.91%`** | `+3.21%` | **`0.3086`** | **`89.91%`** | **`74.22%`** | `49.64` | `45.28 s` |
| **#2** | `mlp_l2_1e-4` | `1e-4` | `24/25` | `92.66%` | `89.66%` | `+3.00%` | `0.3100` | `89.57%` | `72.54%` | `23.68` | `267.96 s` |
| **#3** | `mlp_l2_5e-4` | `5e-4` | `24/25` | `90.28%` | `88.98%` | `+1.29%` | `0.3147` | `88.85%` | `71.71%` | `13.59` | `274.06 s` |
| **#4** | `mlp_l2_1e-3` | `1e-3` | `23/25` | `88.83%` | `88.56%` | **`+0.27%`** | `0.3267` | `88.49%` | `69.95%` | `10.78` | `229.07 s` |

---

## 3. Phân Tích Trade-Off & Quyết Định Chọn Best Model

1. **Tác động kiểm soát trọng số của L2:**
   * Ngay tại $\lambda_2 = 10^{-4}$, chuẩn trọng số `||W||₂` giảm hơn một nửa từ `49.64` xuống **`23.68`**, kéo theo `overfit_gap_pct` giảm nhẹ từ `+3.21%` xuống `+3.00%`.
   * Khi tăng lên $\lambda_2 = 5 \times 10^{-4}$ và $10^{-3}$, `||W||₂` tiếp tục co mạnh về `13.59` và `10.78`, `gap` giảm sát `0` (`+0.27%`), nhưng **cả `Train Acc` lẫn `Val Acc` đều tụt mạnh** (`89.91% → 88.56%`, `Shirt F1` giảm từ `74.22% → 69.95%`). Đây là biểu hiện rõ của **underfitting** do ràng buộc L2 quá gắt.
2. **Chốt mô hình cuối theo kỷ luật đã khóa:**
   * Tiêu chí chọn mô hình đã khóa trước khi mở Test (xem [`best_model_selection.json`](../output/optimization/best_model_selection.json)): **`max(val_acc), tie-break min(val_loss)`**.
   * Với **`Val Acc = 89.91%`**, **`Val Loss = 0.3086`**, **`Val Macro-F1 = 89.91%`** và **`Shirt F1 = 74.22%`**, mô hình **`mlp_v1_plain`** đứng hạng `#1` trên cả `Val Acc` lẫn `Val Loss` và được chọn làm mô hình cuối để đánh giá trên tập Test ở Bước 7.

![So sánh 4 biến thể L2 trên 4 góc nhìn](../output/optimization/plots/step6_l2_comparison.png)
![Đường cong Validation theo Epoch của 4 biến thể L2](../output/optimization/plots/step6_l2_learning_curves.png)

---

**Bước trước:** [`03_baseline_and_mlp_training.md`](03_baseline_and_mlp_training.md) | **Bước tiếp theo:** [`05_test_evaluation_and_error_analysis.md`](05_test_evaluation_and_error_analysis.md)
