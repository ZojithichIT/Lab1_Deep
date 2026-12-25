# Lịch sử Cuộc trò chuyện & Nhật ký Quyết định — Lab 1 (Fashion-MNIST + MLP)

## 1. Thông tin phiên làm việc

- **Workspace:** `d:\DL` (thư mục dự án: `d:\DL\lab1`)
- **Thời gian trao đổi:** `2026-12-20` → `2026-12-25` *(cập nhật lần cuối: `2026-12-25`)*
- **Phạm vi phiên hiện tại bổ sung:** `2026-12-23 15:00` → `2026-12-25 19:10` (`99` lượt trao đổi từ người dùng trước khi yêu cầu tổng hợp file này)
- **Mục tiêu bài toán:** Phân loại ảnh `10` lớp **Fashion-MNIST** (`.csv`) bằng mô hình **MLP** (kết hợp `NumPy` và `PyTorch`).
- **Lộ trình hiện hành:** `7` bước *(đã bỏ PCA từ `2026-12-24`)* — đã hoàn tất **`6/7`** bước; tập Test (`fashion-mnist_test.csv`, `10,000` mẫu) vẫn khóa tuyệt đối cho tới Bước 7.
- **Trạng thái Git:** nhánh độc lập `feat/lab1-csv-eda` đã đẩy đến commit `bccdfe0` (hết Bước 4) trên `https://github.com/ZojithichIT/Lab1_Deep.git`; nhánh `main` giữ nguyên không bị chạm tới (`d8db198`).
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
- **Lập kế hoạch Bước 2.2 (EDA Stats) & điểm chờ chốt:**
  - Đã lập kế hoạch thiết kế `src/eda_stats.py` gồm các hàm thống kê (không chứa code vẽ đồ thị).
  - Điểm chờ chốt giữa **Phương án 1** (đặt kiểm tra schema trong `src/eda_stats.py`) và **Phương án 2** (tách trong `src/data_loader.py`) đã được giải quyết ở **Giai đoạn 5** bên dưới.

### Giai đoạn 4 (`2026-12-23`) — Lưu trữ tài liệu tổng hợp vào `docs/`

- Người dùng yêu cầu tổng hợp toàn bộ lịch sử trao đổi và kết quả đã làm thành file Markdown trong `d:\DL\lab1\docs\`.
- Chọn **phương án thay thế** tách riêng thành 2 file: `conversation-history.md` (file này) và `progress-log.md`.

### Giai đoạn 5 (`2026-12-23`) — Hoàn thiện EDA (Bước 2.2 → 2.4) & Phân tích chất lượng dữ liệu

- **Khởi tạo & chốt Bước 2.2 (`src/eda_stats.py`):**
  - Đọc lại `docs/` và `logs/` để nối tiếp mạch làm việc; chốt **Phương án 1**: đặt hàm kiểm tra schema (`5` tiêu chí) trong `src/eda_stats.py` (tách biệt hoàn toàn với `data_loader.py`).
  - Trực quan hóa kết quả kiểm tra schema bằng `matplotlib`/`seaborn` và giải thích cơ chế kiểm tra đủ `5` tiêu chí.
  - Theo yêu cầu người dùng, in trực quan lưới ảnh mẫu **`10` lớp × `5` ảnh/lớp** trước khi đi vào thống kê tổng quan.
  - Chạy thống kê tổng quan trên `fashion-mnist_train.csv` (`60,000 × 785`): giải thích bảng dòng trùng lặp theo lớp (**`43` cặp = `86` dòng dư thừa, `0` xung đột nhãn**), ý nghĩa các chỉ số của `10` lớp và vai trò ma trận **Cosine Similarity `10×10`** (phân biệt rõ với ma trận tương quan Pearson).
- **Bước 2.3 — Biểu đồ cơ bản (`src/eda_plots.py`) & rà soát dữ liệu:**
  - Vẽ toàn bộ các cặp ảnh trùng của từng lớp để đối chiếu trực tiếp.
  - Giải đáp nghi vấn *"lỡ nhãn ghi Ankle boot nhưng ảnh là Sneaker thì sao?"*: phân biệt cách kiểm chứng định lượng với cách trực quan hóa ảnh mẫu / ảnh trung bình từng lớp.
  - Cải tiến biểu đồ độ phủ vật thể: bỏ biểu đồ thanh số lượng mẫu (`6,000`/lớp), chỉ giữ boxplot độ phủ `10` lớp, bổ sung chú thích rõ ý nghĩa trục dọc/ngang và gắn nhãn giá trị số lên hình thoi đỏ (`Mean`).
  - Giải đáp `3` câu hỏi phân tích boxplot độ phủ: (1) vì sao `Bag` có thân hộp gần cụm áo nhưng dài hơn, (2) vì sao `Trouser` và `Sneaker` đều có phom gọn mảnh dù khác bản chất, (3) bản chất các chấm xám mờ ngoại lai.
  - Kiểm tra toàn bộ **`1,502`** ảnh ngoại lai độ phủ (`1.5×IQR`, `2.50%`, nhiều nhất ở `Trouser: 530`, `T-shirt/top: 335`, `Coat: 180`, `Shirt: 137`): quyết định **không xóa hàng loạt**, giữ lại để đối chiếu nhãn nhiễu qua **High-Loss Error Analysis** ở Bước 7.
  - Giải thích biểu đồ phân phối cường độ sáng pixel (`47,040,000` điểm ảnh; nền đen `== 0` chiếm `50.18%`, bão hòa `== 255` chỉ `0.81%` toàn cục / `1.62%` vùng vật thể) và lý do đỉnh sát `0` trên biểu đồ phóng to vùng vật thể đạt đỉnh rồi rớt vọt (pixel viền mờ anti-aliasing).
- **Bước 2.4 — Biểu đồ chuyên sâu:**
  - Giải thích lý do đặt **PCA** trong EDA (ban đầu chọn lựa chọn 1 để quan sát tách cụm trước khi sang tiền xử lý), hoàn tất `Per-pixel Std`, `Mean/Std Image` `10` lớp, `Cosine Heatmap` và `PCA`.

### Giai đoạn 6 (`2026-12-23`) — Tái cấu trúc Notebook v2 & Đồng bộ GitHub lần đầu

- Kiểm tra biểu đồ, bảng thống kê trùng lặp/dư thừa và nằm rải rác trong `notebooks/fashion_mnist_mlp.ipynb`.
- Theo yêu cầu, không sửa đè file cũ mà tạo mới **`notebooks/fashion_mnist_mlp_v2.ipynb`** với bố cục gọn, mạch lạc hơn (`2.1 → 2.7`).
- So sánh cấu trúc thư mục cục bộ với repo `Lab1_Deep`: xác nhận `Lab1_Deep` dùng dữ liệu `*-idx*-ubyte`, trong khi dự án này dùng riêng cặp `.csv` (không trộn chéo để tránh rò rỉ dữ liệu).
- Tạo nhánh độc lập **`feat/lab1-csv-eda`**, cấu hình `.gitignore` (bỏ qua data thô/binary) và đẩy commit đầu tiên **`41189b4`** lên `https://github.com/ZojithichIT/Lab1_Deep.git` (giữ nguyên nhánh `main`).

### Giai đoạn 7 (`2026-12-23 → 2026-12-24`) — Đọc sâu biểu đồ EDA chuyên sâu & Quyết định bỏ PCA

- **Phân tích `Per-pixel Std 28×28` & histogram `784` pixel:**
  - Giải thích định nghĩa và cách tính độ lệch chuẩn theo từng cột pixel qua `60,000` ảnh; xác nhận tổng số lượng các cột trên histogram bên phải cộng lại đúng bằng `784` pixel.
  - Chỉ ra `4` pixel góc có `std < 1.0` (`pixel1: 0.0947`, `pixel2: 0.2710`, `pixel29: 0.5490`, `pixel757: 0.9685`) → lý do tránh `Per-pixel Z-score` vì dễ chia cho số rất nhỏ và khuếch đại nhiễu.
- **Phân tích `Mean Image` & `Std Image` `10` lớp:** giải thích vì sao ảnh trung bình của `5: Sandal` mờ nhất (biến thiên kiểu dáng quai/đế nội lớp cao nhất).
- **Phân tích `Cosine Similarity Heatmap 10×10`:** nhấn mạnh cụm `4` lớp áo giống nhau cao (`Coat ↔ Shirt = 0.9875`, `Pullover ↔ Coat = 0.9846`, `Pullover ↔ Shirt = 0.9832`, `T-shirt/top ↔ Shirt = 0.9489`), xa nhất là `Trouser ↔ Sneaker = 0.4405`.
- **Phân tích biểu đồ PCA:** giải đáp cách tính & lý do chọn `PC1`, `PC2`, lý do lấy `300` ảnh/lớp (giảm chồng đặc), ý nghĩa `4` cụm hình học trên đồ thị `2D`, đường cong phương sai tích lũy, và rủi ro mất thông tin khi loại bỏ `325` chiều cuối.
- **Thay đổi lộ trình quan trọng (`2026-12-24`):**
  - Người dùng quyết định **bỏ toàn bộ PCA** khỏi cả EDA và pipeline (xóa `compute_pca_projection()` khỏi `src/eda_stats.py`, xóa `plot_pca_analysis()` khỏi `src/eda_plots.py`, xóa `output/eda/pca_analysis.png`; giữ nguyên `784` pixel đầu vào cho MLP; rút lộ trình từ `8 → 7` bước).
  - Người dùng từng đề xuất bỏ luôn Baseline Softmax; sau khi phân tích rủi ro theo Rule 11 (thiếu mốc đối chiếu định lượng để chứng minh hiệu quả của tầng ẩn phi tuyến), đã thống nhất **giữ lại Baseline Softmax**.
  - Cập nhật đồng bộ `d:\DL\lab1\logs\progress-log.md`.

### Giai đoạn 8 (`2026-12-24`) — Bước 3 & Bước 4: Tiền xử lý Min-Max, Xuất file từng bước & Trực quan kiểm chứng

- **Triển khai `src/preprocessing.py` (NumPy thuần, không dùng `scikit-learn`):**
  - **Bước 3.1 (Khử trùng lặp chính xác):** `60,000 → 59,957` mẫu (loại đúng `43` dòng trùng, `0` xung đột nhãn).
  - **Bước 3.2 (Stratified Train/Val Split `80/20`, `seed = 42`):** `Train = 47,965` mẫu (`80.00%`), `Val = 11,992` mẫu (`20.00%`), `0` ảnh trùng chéo.
  - Theo yêu cầu xuất file ở từng bước, lưu đủ **`8` file dữ liệu & báo cáo (`87.59 MB`)** trong `output/preprocessing/{step3_1_dedup, step3_2_split, step4_scaled}/`; cập nhật `.gitignore` bỏ qua `*.npz`/`*.npy` nhưng vẫn theo dõi `*.json`/`*.csv`.
- **Tinh gọn chuẩn hóa (Phương án B):** chỉ giữ duy nhất **Min-Max Scaling (`X / 255.0 → [0.0, 1.0]`)**, loại bỏ `global_zscore` để giữ nguyên nền đen tại `0.0` và đơn giản hóa pipeline.
- **Giải đáp bản chất dữ liệu tiền xử lý:**
  - `reshape (N, 28, 28)` ở EDA chỉ phục vụ vẽ ảnh, còn dữ liệu CSV vốn phẳng `(N, 784)` (giữ hàm `flatten_images()` như lớp kiểm soát giao diện khi nhận mảng 3D).
  - Xác nhận đã tách rõ đặc trưng `X` (`shape = (N, 784)`, `dtype = float32`) và nhãn `y` (`shape = (N,)`, `dtype = int64`).
  - Chỉ chuẩn hóa `X`, không chuẩn hóa hay One-Hot Encode `y` vì nhãn đã mã hóa `0–9` và `nn.CrossEntropyLoss` của PyTorch nhận trực tiếp raw logits cùng class index.
- **Kiểm chứng trực quan sau chuẩn hóa (`src/preprocessing_plots.py`):**
  - Tạo `2` biểu đồ kiểm chứng tại `output/preprocessing/plots/`: `scaling_and_split_verification.png` (`303.1 KB`) và `scaled_sample_verification.png` (`125.6 KB`).
  - Giải thích lý do chuyển `uint8 → float32`, ý nghĩa hai đường `Train scaled` / `Val scaled` và khái niệm `mean vùng vật thể`. *(Ghi chú: người dùng từng nhắc lưu ảnh vào thư mục `eda`, nhưng sau khi xem phân tích ưu/nhược đã chuyển thẳng sang Bước 5 mà chưa duyệt di chuyển, nên `2` ảnh vẫn giữ nguyên tại `output/preprocessing/plots/` và `output/eda/` có `18` PNG.)*

### Giai đoạn 9 (`2026-12-24`) — Bước 5: Huấn luyện Baseline Softmax vs MLP v1, Push GitHub từng bước & Lý thuyết Mạng Nơ-ron

- **Triển khai & chạy thực nghiệm Bước 5 (`src/models.py`, `src/trainer.py`, `src/training_plots.py`):**
  - Thiết lập công bằng trên `CPU` (`torch 2.16.0+cpu`), `CrossEntropyLoss`, `Adam (lr = 1e-3, weight_decay = 0.0)`, `batch_size = 128`, `epochs = 20`, `RANDOM_SEED = 42`.
  - **`baseline_softmax`** (`7,850` tham số): `Best Ep = 20`, `Val Acc = 85.61%`, `Val Loss = 0.4152`, `Macro-F1 = 85.61%`, `Shirt F1 = 63.40%`.
  - **`mlp_v1_plain`** (`784 → 256 → 128 → 10`, `235,146` tham số): `Best Ep = 16`, `Val Acc = 89.79%` (`+4.18%`), `Val Loss = 0.3139`, `Macro-F1 = 89.77%`, `Shirt F1 = 73.07%` (`+9.67%`). Lộ dấu hiệu overfitting rõ rệt ở cuối quá trình train (gap lên `+4.24%` tại epoch `20` theo ghi nhận `progress-log.md`), làm cơ sở trực tiếp sang Bước 6.
- **Đẩy GitHub tuần tự theo từng mốc sạch sẽ lên `origin/feat/lab1-csv-eda`:**
  - `a5ba8c3`: EDA không PCA và gỡ tracking file notebook `.ipynb` khỏi Git (vẫn giữ local).
  - `34c9300`: Bước 3.1 (khử trùng lặp & báo cáo).
  - `8dd82f7`: Bước 3.2 (chia Stratified Train/Val & báo cáo).
  - `bccdfe0`: Bước 4 (chuẩn hóa Min-Max & biểu đồ kiểm chứng).
- **Chuỗi hỏi–đáp nền tảng Deep Learning & phân tích code:**
  - Giải thích luồng hoạt động, các biến lưu trữ, cách viết code và siêu tham số của **Baseline Softmax**.
  - Phân biệt vai trò **`src/models.py`** (chỉ dựng kiến trúc mạng và hàm `forward()`) vs **`src/trainer.py`** (vòng lặp huấn luyện, tính loss/backprop, đánh giá metrics, lưu checkpoint).
  - Phân tích thành phần kiến trúc `SoftmaxRegression` vs `FashionMLP`, minh họa **ví dụ tính tay** 1 lượt dự đoán cho cả hai mô hình.
  - Làm rõ tính phi tuyến của **`ReLU`** (đặt ở tầng ẩn để bẻ cong không gian/tách cụm) và **`Softmax`** (đặt ở đầu ra cuối cùng để đổi raw logits thành phân phối xác suất có tổng bằng `1`); giải thích vì sao đặt `ReLU` ở lớp cuối không bao giờ cho ra xác suất hợp lệ.
  - Giải thích cơ chế học trọng số `W` và `b` (Forward → Loss → Backpropagation / Chain Rule → Optimizer Adam cập nhật).
  - Giải thích code chi tiết trong `models.py`/`trainer.py` và ý nghĩa chỉ số **`support`** (`cm.sum(axis=1)` = tổng số ảnh thật của từng lớp trong tập đang đánh giá).

### Giai đoạn 10 (`2026-12-24 → 2026-12-25`) — Bước 6: L2 Regularization thuần & Phân tích Biểu đồ Chẩn đoán

- **Thiết kế & trao đổi lý thuyết Regularization:**
  - Người dùng đề xuất chỉ dùng **L1 / L2 Regularization** (không dùng Dropout/BatchNorm) và không kết hợp L1+L2.
  - Qua `/grill-me` và loạt giải thích chuyên sâu (**L1 vs L2**, cơ chế ép trọng số về `0` của L1 vs co đều trọng số nhỏ của L2, ví dụ thực tế và **ví dụ tính tay đạo hàm & bước cập nhật trọng số**), chốt chạy **L2 thuần** trên `3` mức $\lambda_2 \in \{10^{-4}, 5\times 10^{-4}, 10^{-3}\}$ (lý do quét `3` mức: quan sát vùng chuyển pha từ Overfitting → Cân bằng → Underfitting thay vì đoán mù `1` mức duy nhất).
- **Thực nghiệm Bước 6 (`src/trainer.py`, `src/training_plots.py`):**
  - Phạt tường minh $\lambda_2 \sum_{w \in W} w^2$ **chỉ trên `weight` (không phạt `bias`)**; ghi nhận `val_loss` là **Cross-Entropy thuần**; `25` epochs mỗi cấu hình trên CPU.
  - `||W||₂` giảm đơn điệu đúng lý thuyết (`46.89 → 23.38 → 13.62 → 10.73`), `Overfit Gap` thu hẹp đơn điệu (`+2.70% → +2.58% → +1.18% → +0.65%`).
  - `mlp_l2_1e-4` đạt **`Val Loss` thấp nhất (`0.2964`, `-0.0175`)** và **`Shirt F1` cao nhất (`73.96%`, `+0.89%`)**; hai mức `5e-4` và `1e-3` bị underfitting.
  - Theo tiêu chí đã khóa `max(val_acc), tie-break min(val_loss)` trong `output/optimization/best_model_selection.json`, **`mlp_v1_plain` (`89.79%`)** tạm dẫn trước `mlp_l2_1e-4` (`89.58%`) đúng `0.21%` Acc.
- **Đọc hiểu biểu đồ chẩn đoán & Confusion Matrix (`2026-12-25`):**
  - Giải thích mục tiêu của `output/training/plots/step5_baseline_vs_mlp_diagnostics.png` (mổ xẻ F1 từng lớp kèm mức tăng $\Delta\text{F1}$ và Confusion Matrix để biết mô hình mạnh/yếu ở đâu thay vì chỉ nhìn `1` con số tổng `Val Acc`).
  - Thực hiện `/compact` để rút gọn ngữ cảnh phiên làm việc.
  - Giải thích chi tiết các số **`10, 1, 8, 1, 2, 5, 14, 4`** (và `1` ở cột cuối) trên hàng ngang **`8: Bag`** của Confusion Matrix: trên tổng `1,200` ảnh Val thật của lớp `Bag`, mô hình đoán đúng **`1,154` (`96.2%`)** và đoán nhầm **`46` (`3.8%`)** (`10` T-shirt, `1` Trouser, `8` Pullover, `1` Dress, `2` Coat, `5` Sandal, `14` Shirt, `4` Sneaker, `1` Ankle boot); quy ước ô `< 1.5%` chỉ in số lượng tuyệt đối để biểu đồ thoáng.

---

## 3. Tổng hợp Kiến thức Trọng tâm đã Trao đổi (Ghi chú ôn tập)

| Chủ đề | Điểm cốt lõi cần nhớ |
| :--- | :--- |
| **EDA & Chất lượng dữ liệu** | `4` pixel góc có `std < 1.0` (nhỏ nhất `pixel1 = 0.0947`) → tránh `Per-pixel Z-score` vì dễ khuếch đại nhiễu. `Cosine Similarity` đo góc/độ giống hình dáng vector trung bình giữa các lớp (khác `Correlation` trừ mean). Giữ lại `1,502` ngoại lai độ phủ để kiểm chứng nhãn nhiễu bằng **High-Loss** ở Bước 7 thay vì xóa cảm tính. |
| **Tiền xử lý cho PyTorch MLP** | Min-Max `X / 255.0 → [0.0, 1.0]` giữ nền đen tại `0.0` và đơn giản hóa pipeline. Đặc trưng `X` phải chuyển `uint8 → float32` (`shape (N, 784)`). Nhãn `y` giữ nguyên `int64` (`0–9`), không cần One-Hot Encoding vì `nn.CrossEntropyLoss` nhận trực tiếp raw logits + class index. |
| **Kiến trúc & Quy trình train** | `src/models.py` chỉ định nghĩa kiến trúc lớp mạng & `forward()`; `src/trainer.py` quản lý vòng lặp huấn luyện, tính loss/gradient, đo metrics và lưu checkpoint. `SoftmaxRegression` là mô hình tuyến tính (`7,850` tham số); `FashionMLP` (`784→256→128→10`, `235,146` tham số) có tầng ẩn phi tuyến nên tách cụm áo tốt hơn (`Shirt F1 +9.67%`). |
| **Hàm kích hoạt & Cơ chế học** | `ReLU` đặt ở tầng ẩn để tạo biên quyết định phi tuyến; `Softmax` đặt ở đầu ra (khi suy luận xác suất) để chuẩn hóa logits thành xác suất tổng bằng `1`. Không đặt `ReLU` ở cuối để ra xác suất. Học `W, b` qua chu trình: **Forward → Cross-Entropy Loss → Backpropagation (Chain Rule) → Optimizer (Adam) cập nhật**. |
| **Regularization (L1 vs L2)** | L1 ($\lambda_1 \sum \|w\|$) tạo độ thưa, kéo nhiều trọng số về đúng `0`; L2 ($\lambda_2 \sum w^2$) co mượt trọng số và giảm chuẩn `\|\|W\|\|₂` (**không phạt `bias`**). Cần quét nhiều mức $\lambda_2$ để nhìn rõ vùng chuyển pha Overfit → Cân bằng → Underfit. |
| **Metrics & Confusion Matrix** | `support` = tổng số ảnh thật của từng lớp (= tổng theo hàng của Confusion Matrix). Đường chéo chính = số ảnh đoán đúng (`Recall`); các ô ngoài đường chéo trên cùng hàng = ảnh thật bị đoán nhầm sang lớp ở cột tương ứng (ví dụ hàng `8: Bag` nhầm `46/1,200` mẫu, chủ yếu sang cụm áo `Shirt: 14`, `T-shirt: 10`, `Pullover: 8`). |

---

## 4. Nhật ký Quyết định đã chốt (Decision Log)

| STT | Hạng mục | Quyết định đã chốt | Lý do / Ghi chú |
| :---: | :--- | :--- | :--- |
| 1 | Cam kết rules & workflows | Phương án A: ghi đè `.agents/SIGNATURE.md` bằng tiếng Việt cho `d:\DL` | Đồng bộ đúng workspace; không tự ý xóa/sửa các file `.agents/rules/` |
| 2 | Nguồn dữ liệu chính | Cặp file `.csv` (`fashion-mnist_train.csv` & `fashion-mnist_test.csv`) | Không trộn chéo với `*-idx*-ubyte` để tránh data leakage |
| 3 | Lộ trình dự án | *Ban đầu (2026-12-22):* `8` bước có PCA. **Cập nhật (`2026-12-24`):** **`7` bước (bỏ PCA)**, giữ Baseline Softmax, khóa Test chỉ mở ở Bước 7 | Xem mục 12 & 13; tuân thủ Rule 11 |
| 4 | Công nghệ mô hình | MLP kết hợp `NumPy` và `PyTorch` | Đã có sẵn `torch 2.16.0` và `numpy 2.4.6` trong `.venv` (không cài `scikit-learn`) |
| 5 | Kiến trúc source code & notebook | Tách logic vào `d:\DL\lab1\src\*.py`; notebook chuyển từ `fashion_mnist_mlp.ipynb` sang **`fashion_mnist_mlp_v2.ipynb`** | Xem mục 11; dễ bảo trì, kiểm thử độc lập |
| 6 | Quy ước chú thích code | Comment tiếng Việt dễ hiểu cho các dòng/khối code (Lựa chọn 1) | Áp dụng cho cả `src/*.py` và code cell trong notebook |
| 7 | Phạm vi `src/data_loader.py` | Chỉ nạp dữ liệu và xác nhận nạp thành công | Toàn bộ kiểm tra chất lượng dữ liệu chuyển sang bước EDA |
| 8 | Chia nhỏ Bước 2 (EDA) | Chia thành `2.1` → `2.2` → `2.3` → `2.4` | Dễ kiểm soát chất lượng từng module nhỏ |
| 9 | Vị trí kiểm tra Schema | **Phương án 1:** đặt trong `src/eda_stats.py` (`5` tiêu chí) | Giữ đúng nguyên tắc tách trách nhiệm của `data_loader.py` |
| 10 | Xử lý `1,502` ngoại lai độ phủ | **Không xóa hàng loạt**; giữ lại để đối chiếu High-Loss ở Bước 7 | Tránh mất mẫu khó hợp lệ (quần ôm, áo rộng, túi nhỏ) |
| 11 | Notebook v2 & Tracking Git | Tạo `notebooks/fashion_mnist_mlp_v2.ipynb`; gỡ tracking `.ipynb` trên Git (`git rm --cached`) | Giữ file local đầy đủ; repo Git chỉ lưu `.py`, báo cáo `.json`/`.csv` và `.png` |
| 12 | Loại bỏ PCA | Xóa toàn bộ PCA khỏi `eda_stats.py`, `eda_plots.py`, `output/eda/pca_analysis.png` và lộ trình modeling | Giữ trọn `784` pixel gốc cho đầu vào MLP; rút lộ trình `8 → 7` bước |
| 13 | Giữ Baseline Softmax | Giữ nguyên `SoftmaxRegression` làm mốc đối chiếu trước `FashionMLP` | Đảm bảo có điểm xuất phát định lượng chứng minh giá trị tầng ẩn phi tuyến |
| 14 | Xuất file từng bước tiền xử lý | Xuất riêng từng thư mục `step3_1_dedup/`, `step3_2_split/`, `step4_scaled/` (`8` file); ignore `*.npz`/`*.npy` trên Git | Dễ kiểm chứng tái lập mà không phình dung lượng Git |
| 15 | Phương pháp Scaling | **Phương án B:** chỉ giữ **Min-Max (`X / 255.0 → [0.0, 1.0]`)**, bỏ `global_zscore` | Giữ nền đen bằng `0.0` và đơn giản hóa pipeline |
| 16 | Biểu đồ kiểm chứng tiền xử lý | Tách riêng module `src/preprocessing_plots.py` lưu vào `output/preprocessing/plots/` | Đảm bảo `preprocessing.py` thuần NumPy, không phụ thuộc `matplotlib` |
| 17 | Regularization Bước 6 | Chạy **L2 thuần** ($\lambda_2 \in \{10^{-4}, 5\times 10^{-4}, 10^{-3}\}$), không phạt `bias`, không L1/L1+L2/Dropout/BatchNorm | Cô lập tác động của L2 và quan sát đủ 3 vùng Overfit → Cân bằng → Underfit |

---

## 5. Tóm tắt Kết quả Kỹ thuật & Đồng bộ GitHub (tính đến `2026-12-25`)

### 5.1. So sánh `5` mô hình trên tập Validation (`11,992` mẫu, Min-Max `[0, 1]`, `Adam lr=1e-3`, `seed=42`)

*(Số liệu đối chiếu trực tiếp từ `output/training/step5_model_comparison.csv` và `output/optimization/step6_l2_comparison.csv`.)*

| Mô hình | #Params | `λ₂` | Best Ep | Train Acc | Val Acc | Gap | Val Loss (CE) | Macro-F1 | Shirt F1 | `\|\|W\|\|₂` | TG/ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_softmax` | `7,850` | `0.0` | `20` | `86.59%` | `85.61%` | `+0.99%` | `0.4152` | `85.61%` | `63.40%` | `22.91` | `0.92s` |
| `mlp_v1_plain` | `235,146` | `0.0` | `16` | `92.49%` | **`89.79%`** | `+2.70%` | `0.3139` | **`89.77%`** | `73.07%` | `46.89` | `1.86s` |
| `mlp_l2_1e-4` | `235,146` | `1e-4` | `21` | `92.16%` | `89.58%` | `+2.58%` | **`0.2964`** | `89.58%` | **`73.96%`** | `23.38` | `5.12s` |
| `mlp_l2_5e-4` | `235,146` | `5e-4` | `23` | `90.13%` | `88.95%` | `+1.18%` | `0.3081` | `88.89%` | `71.94%` | `13.62` | `5.37s` |
| `mlp_l2_1e-3` | `235,146` | `1e-3` | `24` | `88.92%` | `88.27%` | **`+0.65%`** | `0.3347` | `88.17%` | `70.70%` | `10.73` | `5.14s` |

### 5.2. Trạng thái đồng bộ GitHub (nhánh `feat/lab1-csv-eda`)

| Commit | Nội dung đã đẩy lên `origin/feat/lab1-csv-eda` |
| :---: | :--- |
| `41189b4` | `feat: add Lab 1 Fashion-MNIST CSV data loader and EDA pipeline` |
| `a5ba8c3` | `refactor: update EDA modules without PCA and untrack notebook` |
| `34c9300` | `feat: add Step 3.1 exact duplicate removal and reports` |
| `8dd82f7` | `feat: add Step 3.2 stratified train-val split and reports` |
| `bccdfe0` | `feat: add Step 4 Min-Max scaling and verification plots` |

- **Cục bộ chưa commit/push:** các file Bước 5 & Bước 6 (`src/config.py`, `src/models.py`, `src/trainer.py`, `src/training_plots.py`, `output/training/`, `output/optimization/`, `logs/progress-log.md`), cùng bản cập nhật `docs/conversation-history.md` này và file cục bộ untracked `notebooks/fashion_mnist_mlp_v2.ipynb`. *(Cũng ghi nhận `data/.gitkeep` và `models/.gitkeep` đang ở trạng thái modified sẵn trên working tree.)*

---

## 6. Đầu việc đang mở & Bước tiếp theo

1. **Chốt ứng viên cuối cho Bước 7 (KHÔNG mở tập Test trước khi người dùng xác nhận):**
   - **`mlp_v1_plain`** (`Val Acc = 89.79%`, thắng theo tiêu chí đã khóa `max(val_acc), tie-break min(val_loss)` trong `output/optimization/best_model_selection.json`).
   - Hoặc **`mlp_l2_1e-4`** (`Val Loss = 0.2964`, `Shirt F1 = 73.96%`, `Val Acc = 89.58%` — thấp hơn `0.21%` Acc nhưng hiệu chỉnh xác suất và phân loại lớp khó `Shirt` tốt hơn).
2. **Triển khai Bước 7 — Final Evaluation & Error Analysis (`src/evaluation.py`):**
   - Mở `fashion-mnist_test.csv` (`10,000` mẫu, không deduplicate tập Test) **đúng `1` lần**.
   - Áp dụng `PixelScaler.load("output/preprocessing/step4_scaled/scaler_minmax.json").transform(...)`.
   - Đánh giá các chỉ số Test, vẽ Test Confusion Matrix, so sánh `Val vs Test` gap.
   - Thực hiện **High-Loss Error Analysis**: xếp hạng ảnh Test đoán sai theo loss cá nhân, vẽ gallery `28×28` để kiểm chứng mẫu khó hợp lệ hay lỗi nhãn (khép vòng với `1,502` ngoại lai từ EDA).
   - Bổ sung cell Bước 7 vào `notebooks/fashion_mnist_mlp_v2.ipynb` và cập nhật `logs/progress-log.md` (`7/7` hoàn tất).
3. **Đầu việc phụ (khi người dùng yêu cầu):** push các thay đổi Bước 5, Bước 6, Bước 7 và tài liệu (`docs/`, `logs/`) lên `origin/feat/lab1-csv-eda`.
