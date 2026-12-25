# 02. Tiền Xử Lý, Chia Tập & Chuẩn Hóa Dữ Liệu (`Preprocessing & Min-Max Scaling`)

Tài liệu này chi tiết hóa **Bước 3 – Bước 4** của Lab 1, tương ứng với [`src/preprocessing.py`](../src/preprocessing.py) và [`src/preprocessing_plots.py`](../src/preprocessing_plots.py).

---

## 1. Quy Trình Chống Rò Rỉ Dữ Liệu (`Anti-Leakage Pipeline`)

Toàn bộ dữ liệu được xử lý theo thứ tự nghiêm ngặt trước khi bất kỳ mô hình nào tiếp xúc:

1. **Khử trùng lặp chính xác (Bước 3.1):** Loại `43` dòng trùng lặp pixel hoàn toàn trên tập train gốc (`60,000 → 59,957` ảnh duy nhất, `0` xung đột nhãn), tránh tình trạng cùng 1 ảnh xuất hiện đồng thời ở Train và Validation.
2. **Chia Stratified Train / Validation `80/20` (Bước 3.2):** Chia tập `59,957` ảnh theo phân tầng (`seed = 42`), giữ nguyên tỷ lệ `~80% / 20%` trên mọi lớp và kiểm chứng **`0` ảnh trùng chéo** giữa Train và Validation.
3. **Chuẩn hóa `PixelScaler` (Bước 4):** Duỗi phẳng `(N, 784) float32` và áp dụng Min-Max `/ 255.0` đưa về $[0.0, 1.0]$. Tham số `scaler_minmax.json` chỉ được `fit` trên tập Train và tái sử dụng lại cho Validation và Test.

---

## 2. Thống Kê Khử Trùng Lặp & Phân Bố Stratified Split

| Nhãn | Tên lớp | Bị loại (Dedup) | Tổng duy nhất | Train (`80%`) | Validation (`20%`) | Tỷ lệ Val (%) |
|:---:|---|---:|---:|---:|---:|---:|
| `0` | `T-shirt/top` | `2` | `5,998` | `4,798` | `1,200` | `20.01%` |
| `1` | `Trouser` | `4` | `5,996` | `4,797` | `1,199` | `20.00%` |
| `2` | `Pullover` | `12` | `5,988` | `4,790` | `1,198` | `20.01%` |
| `3` | `Dress` | `3` | `5,997` | `4,798` | `1,199` | `19.99%` |
| `4` | `Coat` | `5` | `5,995` | `4,796` | `1,199` | `20.00%` |
| `5` | `Sandal` | `0` | `6,000` | `4,800` | `1,200` | `20.00%` |
| `6` | `Shirt` | `11` | `5,989` | `4,791` | `1,198` | `20.00%` |
| `7` | `Sneaker` | `4` | `5,996` | `4,797` | `1,199` | `20.00%` |
| `8` | `Bag` | `0` | `6,000` | `4,800` | `1,200` | `20.00%` |
| `9` | `Ankle boot` | `2` | `5,998` | `4,798` | `1,200` | `20.01%` |
| **Tổng** | **10 lớp** | **`43`** | **`59,957`** | **`47,965`** | **`11,992`** | **`20.00%`** |

---

## 3. Quyết Định Kỹ Thuật Về Chuẩn Hóa & Đặc Trưng

* **Chọn Min-Max `/ 255.0` thay cho Per-pixel Z-score:**
  $$x_{\text{scaled}} = \frac{x}{255.0} \in [0.0, 1.0]$$
  Vì EDA phát hiện `4` pixel góc có $\sigma < 1.0$, chuẩn hóa Z-score theo từng pixel sẽ phóng đại sai số số học ở vùng biên ảnh. Min-Max `/ 255.0` giữ nguyên phân phối tương đối, đảm bảo dải $[0, 1]$ sạch và ổn định gradient cho `ReLU` + `Adam`.
* **Bỏ nhánh giảm chiều PCA:**
  Giữ nguyên đủ **`784` đặc trưng pixel gốc** thay vì nén bằng PCA để tầng ẩn đầu tiên của MLP (`784 → 256`) tự học trực tiếp tổ hợp không gian có giám sát, tránh mất thông tin cục bộ ở các chi tiết nhỏ (cổ áo, tay áo, dây kéo).

---

## 4. Kiểm Chứng Đầu Ra Tiền Xử Lý

Các artifact đầu ra được lưu tại `output/preprocessing/`:
* [`dedup_summary.json`](../output/preprocessing/step3_1_dedup/dedup_summary.json) & [`removed_duplicates_by_class.csv`](../output/preprocessing/step3_1_dedup/removed_duplicates_by_class.csv)
* [`split_summary.json`](../output/preprocessing/step3_2_split/split_summary.json) & [`class_distribution.csv`](../output/preprocessing/step3_2_split/class_distribution.csv)
* [`scaler_minmax.json`](../output/preprocessing/step4_scaled/scaler_minmax.json)

![Kiểm chứng phân phối Trước/Sau Min-Max và Stratified Split](../output/preprocessing/plots/scaling_and_split_verification.png)
![Kiểm chứng 10 ảnh mẫu sau chuẩn hóa Min-Max](../output/preprocessing/plots/scaled_sample_verification.png)

---

**Bước trước:** [`01_data_understanding_and_eda.md`](01_data_understanding_and_eda.md) | **Bước tiếp theo:** [`03_baseline_and_mlp_training.md`](03_baseline_and_mlp_training.md)
