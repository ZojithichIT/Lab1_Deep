# 01. Khám Phá Dữ Liệu & Phân Tích Thống Kê (`Data Understanding & EDA`)

Tài liệu này chi tiết hóa **Bước 1 – Bước 2** của Lab 1 Fashion-MNIST, tương ứng với các module [`src/config.py`](../src/config.py), [`src/data_loader.py`](../src/data_loader.py), [`src/eda_stats.py`](../src/eda_stats.py), [`src/eda_plots.py`](../src/eda_plots.py) và các cell EDA trong [`notebooks/fashion_mnist_mlp_v2.ipynb`](../notebooks/fashion_mnist_mlp_v2.ipynb).

---

## 1. Tập Dữ Liệu, Định Nghĩa Bài Toán & Thiết Lập Tái Lập

* **Nguồn dữ liệu:** Kaggle Fashion-MNIST (`zalando-research/fashionmnist`) gồm 2 tệp CSV trong `data/`:
  * `fashion-mnist_train.csv`: `60,000` mẫu huấn luyện thô (`44.92 MB` ở dạng `uint8`).
  * `fashion-mnist_test.csv`: `10,000` mẫu kiểm thử độc lập (`7.49 MB` ở dạng `uint8`, **chỉ mở đúng 1 lần ở Bước 7**).
* **Quy ước định dạng:** Mỗi dòng gồm `label` (`0..9`) và `784` cột pixel (`pixel1`..`pixel784`), tương ứng ảnh grayscale kích thước $28 \times 28$ trong dải $[0, 255]$. Không trộn dữ liệu `ubyte` với `.csv` vì hai bộ không dùng chung tập phân chia.
* **Khóa hạt giống & chỉ số đánh giá (trước khi huấn luyện):**
  * `RANDOM_SEED = 42` cố định cho Python, NumPy và PyTorch (`CPU`).
  * Chỉ số chính: `Accuracy` (phù hợp vì 10 lớp cân bằng tuyệt đối).
  * Chỉ số phụ: `Cross-Entropy Loss`, `Macro-F1`, `Per-class Precision/Recall/F1` (đặc biệt lớp `6: Shirt`), `Confusion Matrix`, số tham số và thời gian huấn luyện.

---

## 2. Kiểm Tra Schema & Chất Lượng Dữ Liệu

Kiểm tra schema tự động đạt **`5/5` tiêu chí**: đúng `785` cột (`label` + `pixel1..pixel784`), không có giá trị thiếu (`0 NaN`), dải pixel hợp lệ $[0, 255]$, dải nhãn hợp lệ $[0, 9]$, và `0` ảnh toàn đen hoặc toàn trắng.

| Tiêu chí kiểm tra chất lượng | Kết quả trên `fashion-mnist_train.csv` |
| :--- | :--- |
| Tổng số mẫu thô | `60,000` ảnh (`784` đặc trưng/ảnh) |
| Giá trị `NaN` (`images` / `labels`) | `0` / `0` |
| Dải pixel / Dải nhãn | `[0.0, 255.0]` / `[0.0, 9.0]` |
| Ảnh toàn đen / toàn trắng | `0` / `0` |
| Mean pixel theo ảnh | `min = 4.94` \| `max = 191.82` |
| Số ảnh duy nhất / Dòng trùng dư thừa | `59,957` / **`43` dòng** |
| Ảnh trùng nhưng khác nhãn (xung đột nhãn) | **`0` cặp** |

![Kiểm tra Schema tổng quan](../output/eda/schema_overview.png)
![Ảnh mẫu 10 lớp Fashion-MNIST](../output/eda/class_sample_images.png)
![Phân tích dòng trùng lặp](../output/eda/duplicate_analysis.png)

---

## 3. Phân Bố Lớp, Độ Phủ Vật Thể & Ngoại Lai Thống Kê

* Tập train gốc cân bằng tuyệt đối: mỗi lớp có đúng **`6,000` mẫu (`10.0%`)**.
* Theo nhóm độ phủ vật thể (`pixel > 0`), nhóm giày/dép (`Sandal 32.10%`, `Sneaker 33.75%`, `Trouser 34.93%`) chiếm ít diện tích hơn hẳn nhóm áo (`Pullover 64.85%`, `Shirt 62.93%`, `Coat 60.20%`, `T-shirt/top 59.49%`).
* Phát hiện **`1,502` ảnh ngoại lai thống kê** theo tiêu chí $1.5 \times \text{IQR}$ độ phủ. Các ảnh này được **giữ lại** (không xóa mù) để đối chiếu với các ca lỗi **High-Loss** ở Bước 7.

| Nhãn | Tên lớp | Số lượng | Mean Pixel | Std Pixel | Độ phủ TB (%) |
|:---:|---|---:|---:|---:|---:|
| `0` | `T-shirt/top` | `6,000` | `82.88` | `89.20` | `59.49%` |
| `1` | `Trouser` | `6,000` | `56.75` | `87.46` | `34.93%` |
| `2` | `Pullover` | `6,000` | `95.72` | `91.16` | `64.85%` |
| `3` | `Dress` | `6,000` | `66.20` | `90.33` | `42.93%` |
| `4` | `Coat` | `6,000` | `98.16` | `95.87` | `60.20%` |
| `5` | `Sandal` | `6,000` | `34.87` | `67.11` | `32.10%` |
| `6` | `Shirt` | `6,000` | `85.12` | `86.69` | `62.93%` |
| `7` | `Sneaker` | `6,000` | `42.84` | `75.28` | `33.75%` |
| `8` | `Bag` | `6,000` | `90.04` | `93.12` | `58.47%` |
| `9` | `Ankle boot` | `6,000` | `77.01` | `94.56` | `48.55%` |

![Boxplot độ phủ vật thể 10 lớp](../output/eda/class_coverage_boxplot.png)
![Lưới ảnh ngoại lai độ phủ](../output/eda/coverage_outliers_gallery.png)

---

## 4. Thống Kê Pixel & Tương Đồng Giữa Các Lớp

* **Phát hiện quan trọng ở các pixel góc:** Khảo sát độ lệch chuẩn theo từng vị trí pixel (`per-pixel std` trên $28 \times 28$) cho thấy **`4` pixel góc có `std < 1.0`** (gần như luôn bằng `0` nền đen). Đây là cơ sở kỹ thuật để **loại bỏ phương án `Per-pixel Z-score`** (vì chia cho $\sigma \approx 0$ sẽ khuếch đại nhiễu cực lớn) và chọn **Min-Max `/ 255.0`** ở Bước 4.
* **Cụm 4 lớp áo tương đồng cao:** Ma trận Cosine Similarity giữa ảnh trung bình các lớp cho thấy nhóm `{Shirt, Coat, Pullover, T-shirt/top}` chồng lấn hình thái rất mạnh (đỉnh điểm `Coat ↔ Shirt` gần `0.99`), dự báo trước đây sẽ là vùng khó phân biệt nhất đối với mô hình MLP phẳng.

![Histogram mức xám toàn cục](../output/eda/pixel_intensity_histogram.png)
![Heatmap độ lệch chuẩn từng pixel](../output/eda/per_pixel_std_heatmap.png)
![Ảnh trung bình và độ lệch chuẩn 10 lớp](../output/eda/class_mean_std_images.png)
![Ma trận Cosine Similarity giữa 10 lớp](../output/eda/cosine_similarity_heatmap.png)

---

**Bước tiếp theo:** [`02_preprocessing_and_scaling.md`](02_preprocessing_and_scaling.md) — Khử trùng lặp, Stratified Split `80/20` và chuẩn hóa Min-Max `/ 255.0`.
