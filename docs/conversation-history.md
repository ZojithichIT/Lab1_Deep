# Lịch sử Cuộc trò chuyện & Nhật ký Quyết định — Lab 1 (Fashion-MNIST + MLP)

## 1. Thông tin phiên làm việc

- **Workspace:** `d:\DL` (thư mục dự án: `d:\DL\lab1`)
- **Thời gian trao đổi:** `2026-12-20` → `2026-12-23`
- **Mục tiêu bài toán:** Phân loại ảnh `10` lớp **Fashion-MNIST** bằng mô hình **MLP** (kết hợp `NumPy` và `PyTorch`).
- **Ngôn ngữ & quy ước làm việc:** Tiếng Việt là chính, giữ technical terms tiếng Anh kèm giải thích dễ hiểu khi cần; tuân thủ bộ rules và workflows trong `d:\DL\.agents\`.

---

## 2. Diễn biến trao đổi theo trình tự thời gian

### Giai đoạn 1 (`2026-12-20`) — Rà soát Rules/Workflows & Ký cam kết

- Đọc toàn bộ `19` file rules trong `d:\DL\.agents\rules\` (`1.md`, `3.md`–`20.md`; ghi nhận thiếu `2.md`, hai file `14.md` và `15.md` trùng nội dung) và `3` file workflows trong `d:\DL\.agents\workflows\` (`1.md`–`3.md`).
- Phát hiện file `d:\DL\.agents\SIGNATURE.md` cũ chứa thông tin sai workspace (`Repository: d:\TQHDL`, `Acknowledgement date: 2026-11-17`) và tham chiếu các thành phần không tồn tại (`working_rule.md`, `.claude`, `.codex`, `.cursor`, `.gemini`).
- Thống nhất **Phương án A**: cập nhật đè `.agents/SIGNATURE.md` bằng tiếng Việt đúng với `d:\DL`, ngày `2026-12-20`, và giữ nguyên không tự ý xóa/sửa các file trong `.agents/rules/`.

### Giai đoạn 2 (`2026-12-21`) — Hiểu bản chất dữ liệu Fashion-MNIST & Định hướng bài toán

- **Giải thích định dạng `*-idx*-ubyte`:**
  - Bộ `4` file `ubyte` gồm `2` cặp (ảnh + nhãn): `train-images-idx3-ubyte` / `train-labels-idx1-ubyte` (`60,000` mẫu) và `t10k-images-idx3-ubyte` / `t10k-labels-idx1-ubyte` (`10,000` mẫu).
  - Đây là mảng byte nhị phân thô (`uint8`, `0`–`255`) kèm header big-endian (`16` bytes cho ảnh `idx3`, `8` bytes cho nhãn `idx1`), không phải file ảnh `.png`/`.jpg` mở trực tiếp.
  - Cảnh báo nguy cơ **data leakage** nếu trộn chéo `.csv` và `ubyte` do 2 bộ không dùng cùng split (tập test của hai bộ chỉ trùng nhau `1,291 / 10,000` mẫu).
- **Giải thích khái niệm nhãn (`label`):**
  - `label` (`0`–`9`) là "đáp án" cho biết loại sản phẩm của **toàn bộ bức ảnh** (bài toán Image Classification), không phải nhãn cho từng pixel riêng lẻ (bài toán đó là Semantic Segmentation).
  - Minh họa trực tiếp bằng 2 dòng đầu của `fashion-mnist_test.csv`: dòng `0` có `label = 0` (`T-shirt/top`), dòng `1` có `label = 1` (`Trouser`).
  - Cung cấp 3 đoạn code mẫu đọc và hiển thị ảnh bằng `matplotlib` trên `check.ipynb` (từ `df` có sẵn, từ `fashion-mnist_test.csv`, và từ file nhị phân `ubyte`).
- **Giải thích kích thước `28 × 28`:**
  - Fashion-MNIST được thiết kế làm *drop-in replacement* cho MNIST gốc (1998) nên giữ nguyên `28 × 28` grayscale (`784` pixel), `60,000` train / `10,000` test, `10` lớp.
  - Về mặt kỹ thuật, ảnh MNIST gốc thu phóng vật thể về khung `20 × 20` rồi căn giữa vào khung `28 × 28` để đủ viền cho phép tích chập (convolution) và chia đôi chẵn 2 lần (`28 → 14 → 7`) khi pooling.
- **Định hướng giải quyết bài toán & chỉ số đánh giá:**
  - Xác định task type: Multi-class Image Classification (Supervised Learning, `10` lớp cân bằng tuyệt đối).
  - Chốt metrics trước khi chọn mô hình: `Accuracy` làm chỉ số chính; `Cross-Entropy Loss`, `Macro F1-score`, `Precision/Recall` từng lớp, `Confusion Matrix (10 × 10)` và chi phí mô hình (`#Parameters`, thời gian train/epoch) làm chỉ số bổ trợ.
  - Trình bày lộ trình chuẩn từ đơn giản đến phức tạp: **Baseline (Softmax Regression) → MLP → CNN**.
  - Người dùng chọn hướng **MLP** và ưu tiên hoàn thiện **Data Preparation** trước (Split, EDA, Preprocessing, Feature Engineering).
- **Khảo sát EDA tổng quan ban đầu (read-only) & giải thích thuật ngữ dễ hiểu:**
  - Kiểm tra nhanh `fashion-mnist_train.csv` và đối chiếu `ubyte` vs `csv`.
  - Giải thích lại theo ngôn ngữ đơn giản:
    - `Mean` (độ sáng trung bình), `Std` (mức chênh lệch độ sáng), `Sparsity (% == 0)` (tỷ lệ nền đen trống), `Per-pixel Std` (độ thay đổi theo từng vị trí cột pixel — lý do tránh dùng per-pixel Z-score khi 4 góc ảnh có `std < 1`).
    - Độ phủ vật thể (`% pixel > 0`) và Độ giống nhau giữa các lớp (`Inter-class Cosine Similarity`, kèm công thức và ví dụ `Coat ↔ Shirt = 0.9875`).

### Giai đoạn 3 (`2026-12-22`) — Chốt cấu trúc 8 bước, kiến trúc `src/` & Triển khai từng bước nhỏ

- **Gợi ý biểu đồ trực quan hóa EDA:** chia thành 3 nhóm (nhìn trực tiếp ảnh `28 × 28`, nhìn phân phối số liệu, nhìn sự tách biệt qua PCA) và khuyến nghị bộ `5` biểu đồ cốt lõi.
- **Hiệu chỉnh & chốt cấu trúc `8` bước chuẩn:**
  - Đảo `Optimization` (dựa trên Validation) trước `Final Evaluation` (chạy đúng 1 lần trên Test) để tránh overfit tập Test.
  - Bổ sung bước định nghĩa bài toán & metrics (Bước 1) và mốc Baseline Softmax Regression trước MLP (Bước 6).
- **Chốt cách tổ chức code:**
  - Dùng notebook mới (`fashion_mnist_mlp.ipynb`) kết hợp thư mục module `d:\DL\lab1\src\` (`src/*.py` chứa toàn bộ logic, notebook chỉ điều phối và hiển thị kết quả).
  - Bổ sung quy ước **comment tiếng Việt giải thích từng dòng/khối code** để người dùng dễ đọc hiểu.
  - Thực hiện từng mục nhỏ dưới sự phê duyệt của người dùng.
- **Triển khai Bước 1 (`src/__init__.py`, `src/config.py`, `notebooks/fashion_mnist_mlp.ipynb`):**
  - Tạo xong cấu hình, hàm `set_seed()`, `check_environment()`, và bổ sung comment tiếng Việt cho cả `config.py` và Cell 3 của notebook.
  - Người dùng sắp xếp lại cấu trúc thư mục `d:\DL\lab1\` thành `data/`, `docs/`, `logs/`, `notebooks/`, `output/`, `src/`.
- **Lập kế hoạch & triển khai Bước 2.1 (`src/data_loader.py`):**
  - Giải thích khái niệm **Schema** (khuôn mẫu cấu trúc chuẩn của bảng dữ liệu: `785` cột gồm `label` ở đầu và `pixel1`..`pixel784`).
  - Người dùng chốt nguyên tắc tách trách nhiệm: `src/data_loader.py` **chỉ nạp dữ liệu và xác nhận nạp thành công**; toàn bộ kiểm tra chất lượng chuyển sang bước EDA.
  - Thống nhất chia nhỏ Bước 2 thành `4` phần: `2.1` (Data Loader) → `2.2` (EDA Stats) → `2.3` (Biểu đồ cơ bản) → `2.4` (Biểu đồ chuyên sâu & tổng kết).
  - Triển khai `src/data_loader.py`, bổ sung hằng số đường dẫn (`OUTPUT_DIR`, `EDA_OUTPUT_DIR`, `LOGS_DIR`, `DOCS_DIR`) vào `src/config.py`, sửa lỗi dò `lab_dir` trong notebook để chạy đúng từ `lab1/notebooks/`.
- **Lập kế hoạch Bước 2.2 (EDA Stats) & điểm đang chờ chốt:**
  - Đã lập kế hoạch thiết kế `src/eda_stats.py` gồm 5 hàm thống kê (không chứa code vẽ đồ thị).
  - Người dùng yêu cầu viết hàm kiểm tra schema trước; hiện đang chờ xác nhận **Phương án 1** (đặt `check_csv_schema` trong `src/eda_stats.py` mới) hay **Phương án 2** (tách `validate_fashion_mnist_schema` trong `src/data_loader.py`).

### Giai đoạn 4 (`2026-12-23`) — Lưu trữ tài liệu tổng hợp vào `docs/`

- Người dùng yêu cầu tổng hợp toàn bộ lịch sử trao đổi và kết quả đã làm thành file Markdown trong `d:\DL\lab1\docs\`.
- Chọn **phương án thay thế** tách riêng thành 2 file: `conversation-history.md` (file này) và `progress-log.md`.

---

## 3. Nhật ký quyết định đã chốt (Decision Log)

| STT | Hạng mục | Quyết định đã chốt | Lý do / Ghi chú |
| :---: | :--- | :--- | :--- |
| 1 | Cam kết rules & workflows | Phương án A: ghi đè `.agents/SIGNATURE.md` bằng tiếng Việt cho `d:\DL` | Đồng bộ đúng workspace; không tự ý xóa/sửa các file `.agents/rules/` |
| 2 | Nguồn dữ liệu chính | Cặp file `.csv` (`fashion-mnist_train.csv` & `fashion-mnist_test.csv`) | Không trộn chéo với `*-idx*-ubyte` để tránh data leakage |
| 3 | Lộ trình dự án | Cấu trúc chuẩn `8` bước (có Baseline, khóa Test chỉ mở ở Bước 8) | Chống overfit tập Test và tuân thủ quy tắc AI/ML (Rule 11) |
| 4 | Công nghệ mô hình | MLP kết hợp `NumPy` và `PyTorch` | Đã có sẵn `torch 2.16.0` và `numpy 2.4.6` trong `.venv` |
| 5 | Kiến trúc source code | Tách logic vào `d:\DL\lab1\src\*.py`; notebook ở `d:\DL\lab1\notebooks\fashion_mnist_mlp.ipynb` | Dễ bảo trì, tái sử dụng và kiểm thử độc lập |
| 6 | Quy ước chú thích code | Comment tiếng Việt dễ hiểu cho các dòng/khối code (Lựa chọn 1) | Áp dụng cho cả `src/*.py` và code cell trong notebook |
| 7 | Phạm vi `src/data_loader.py` | Chỉ nạp dữ liệu và xác nhận nạp thành công | Toàn bộ kiểm tra chất lượng dữ liệu chuyển sang bước EDA |
| 8 | Chia nhỏ Bước 2 (EDA) | Chia thành `2.1` → `2.2` → `2.3` → `2.4` | Dễ kiểm soát chất lượng từng module nhỏ |
