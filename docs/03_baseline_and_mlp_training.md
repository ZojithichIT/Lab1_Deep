# 03. Huấn Luyện Baseline Tuyến Tính & MLP Thuần (`Baseline vs MLP v1`)

Tài liệu này chi tiết hóa **Bước 5** của Lab 1, tương ứng với [`src/models.py`](../src/models.py), [`src/trainer.py`](../src/trainer.py) và [`src/training_plots.py`](../src/training_plots.py).

---

## 1. Thiết Kế Kiến Trúc & Cấu Hình Huấn Luyện

So sánh trực tiếp một mốc tuyến tính đơn giản với mạng nơ-ron đa tầng có tính phi tuyến `ReLU` trên cùng tập dữ liệu Min-Max (`47,965` Train / `11,992` Validation, `RANDOM_SEED = 42`):

| Thành phần | `baseline_softmax` | `mlp_v1_plain` |
| :--- | :--- | :--- |
| **Kiến trúc** | `Linear(784 → 10)` | `Linear(784 → 256) → ReLU → Linear(256 → 128) → ReLU → Linear(128 → 10)` |
| **Tổng số tham số** | `7,850` (`784×10 + 10`) | `235,146` (`200,960 + 32,896 + 1,290`) |
| **Dropout / BatchNorm** | Không | Không (`dropout = 0.0`, `use_batchnorm = False`) |
| **Hàm mất mát** | `nn.CrossEntropyLoss` (logits thô) | `nn.CrossEntropyLoss` (logits thô) |
| **Bộ tối ưu** | `Adam (lr = 1e-3, weight_decay = 0.0)` | `Adam (lr = 1e-3, weight_decay = 0.0)` |
| **Batch size / Epochs** | `128` / `20` epochs (`CPU`) | `128` / `20` epochs (`CPU`) |

---

## 2. Kết Quả So Sánh Trên Tập Validation (`11,992` Mẫu)

| Mô hình | Best Epoch | Train Acc | Val Acc | Gap (`Train − Val`) | Val Loss (CE) | Val Macro-F1 | Shirt F1 (Lớp 6) | `||W||₂` | Thời gian train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_softmax` | `20 / 20` | `86.59%` | `85.61%` | `+0.99%` | `0.4152` | `85.61%` | `63.40%` | `22.91` | `15.99 s` |
| **`mlp_v1_plain`** | `18 / 20` | `93.12%` | **`89.91%`** | `+3.21%` | **`0.3086`** | **`89.91%`** | **`74.22%`** | `49.64` | `45.28 s` |
| **Chênh lệch (`MLP − Baseline`)** | — | **`+6.53%`** | **`+4.30%`** | `+2.22%` | **`-0.1066`** | **`+4.30%`** | **`+10.82%`** | `+26.73` | `+29.29 s` |

---

## 3. Phân Tích Chẩn Đoán & Dấu Hiệu Overfitting

* **Sức mạnh của tầng ẩn phi tuyến:** Bổ sung 2 tầng ẩn `256 → 128` kèm `ReLU` giúp `mlp_v1_plain` tăng **`+4.30%`** Validation Accuracy và giảm **`0.1066`** Cross-Entropy Loss so với mô hình tuyến tính.
* **Cải thiện mạnh nhất ở lớp `Shirt`:** `Shirt F1` nhảy vọt từ **`63.40%` lên `74.22%` (`+10.82%`)**, chứng minh biểu diễn phi tuyến giúp tách tốt hơn ranh giới giữa các loại áo gần giống nhau (`T-shirt/top`, `Pullover`, `Coat`, `Shirt`).
* **Dấu hiệu Overfitting ở giai đoạn cuối:**
  * Khoảng cách `Train − Val` tăng từ `+0.99%` lên **`+3.21%`** tại `best_epoch = 18`.
  * Chuẩn trọng số `||W||₂` phình to lên **`49.64`** (gấp hơn 2 lần `baseline_softmax`), trong khi đường `Val Loss` bắt đầu đi ngang/nhích nhẹ sau epoch 12–14. Đây là động lực trực tiếp để khảo sát **L2 Regularization** ở Bước 6.

![Đường cong học Baseline vs MLP v1](../output/training/plots/step5_learning_curves.png)
![Chẩn đoán F1 từng lớp và Confusion Matrix Bước 5](../output/training/plots/step5_baseline_vs_mlp_diagnostics.png)

---

**Bước trước:** [`02_preprocessing_and_scaling.md`](02_preprocessing_and_scaling.md) | **Bước tiếp theo:** [`04_l2_regularization_and_model_selection.md`](04_l2_regularization_and_model_selection.md)
