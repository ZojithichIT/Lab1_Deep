# Lab 1 - Deep Learning (`Lab1_Deep`)

## 1. Tổng quan (Overview)
- **Môn học:** Deep Learning
- **Đề bài:** **Practice 1 — PyTorch FashionMNIST Classification** (xem chi tiết tại [docs/lab1_specification.md](./docs/lab1_specification.md) và ảnh đề gốc [docs/practice1_slide.jpg](./docs/practice1_slide.jpg))
- **Loại bài toán:** Multi-class Image Classification (10 lớp)
- **Framework:** PyTorch (`torch`, `torchvision`)
- **Bộ dữ liệu (Dataset):** FashionMNIST (`torchvision.datasets.FashionMNIST`) — ảnh grayscale kích thước `1 × 28 × 28`, gồm 10 lớp trang phục, 60,000 ảnh train và 10,000 ảnh test.
- **Hàm mất mát & Thước đo đánh giá:** `CrossEntropyLoss`, **Accuracy** (thước đo chính theo đề bài), kết hợp biểu đồ Loss curves và Confusion Matrix để phân tích lỗi.

---

## 2. Yêu cầu & Đầu ra cần bàn giao (Requirements & Deliverables)

1. **Learn:** PyTorch Tensors, `Dataset` / `DataLoader`, `Transforms`, xây dựng mô hình (`nn.Module`), Autograd, Optimization và Save/Load model.
2. **Implement:**
   - Load bộ dữ liệu FashionMNIST và áp dụng transforms.
   - Xây dựng mạng nơ-ron (ANN/MLP baseline trước, sau đó có thể mở rộng/so sánh).
   - Viết vòng lặp huấn luyện chuẩn (`forward` → `loss` → `backward` → `optimize`).
   - Đánh giá độ chính xác (Accuracy) và thực hiện lưu/nạp lại mô hình.
3. **Tasks:**
   - Thử nghiệm thay đổi kiến trúc mạng và hyperparameters (learning rate, batch size, epochs, optimizer, hidden layers, regularization).
   - Trực quan hóa biểu đồ loss qua các epoch.
   - Hiển thị hình ảnh so sánh nhãn dự đoán (`Predicted`) và nhãn thực tế (`Actual`).
4. **Deliver & Ánh xạ thư mục:**
   - **Python code:** Lưu module tái sử dụng trong `src/` và notebook thử nghiệm trong `notebooks/`.
   - **Saved model checkpoints:** Lưu trong `models/`.
   - **Loss graphs & Image displays:** Lưu trong `outputs/`.
   - **Brief report:** Lưu trong `docs/` (và cập nhật bảng kết quả tại `README.md`).
5. **Use:** Tham khảo tài liệu và hướng dẫn chính thức từ PyTorch docs/tutorials.

---

## 3. Cấu trúc thư mục (Project Structure)

```text
Lab1_Deep/
├── data/                        # Dữ liệu FashionMNIST tải về và dữ liệu đã xử lý
├── docs/                        # Đề bài, ảnh slide gốc và báo cáo ngắn
│   ├── lab1_specification.md    # Bản ghi chi tiết đề bài Practice 1
│   └── practice1_slide.jpg      # Ảnh chụp slide đề bài gốc
├── logs/                        # Log huấn luyện và TensorBoard runs
├── models/                      # Checkpoints và trọng số mô hình (.pth / .pt)
├── notebooks/                   # Notebooks EDA, baseline và trực quan hóa
├── outputs/                     # Biểu đồ loss, hình ảnh Predicted vs Actual, metrics
├── src/                         # Mã nguồn Python tái sử dụng (dataset, model, train, evaluate, utils)
└── README.md                    # Tài liệu tổng quan của Lab 1
```

---

## 4. Yêu cầu môi trường & Cài đặt (Environment & Setup)

Khuyến nghị sử dụng môi trường ảo (`venv` hoặc `conda`) với Python >= 3.10:

```bash
# Tạo và kích hoạt môi trường ảo (venv)
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Các thư viện chính cần thiết
pip install torch torchvision matplotlib numpy
# Hoặc cài theo requirements.txt (khi có)
pip install -r requirements.txt
```

> Lưu ý: Viết mã nguồn hỗ trợ chọn thiết bị tự động (`cuda` nếu có GPU khả dụng, ngược lại dùng `cpu`).

---

## 5. Quy trình thực nghiệm (Workflow)

Tuân thủ quy tắc thực hành của workspace Deep Learning:

1. **Khám phá dữ liệu (EDA) & Chia dữ liệu:**
   - Kiểm tra kích thước tensor (`(B, 1, 28, 28)`), phân bố 10 lớp nhãn và phạm vi giá trị pixel.
   - Tách tập **Validation** từ 60,000 ảnh train gốc để tinh chỉnh hyperparameter; giữ nguyên 10,000 ảnh **Test** độc lập để đánh giá cuối cùng.
   - Fit/tính toán chuẩn hóa (`mean`, `std`) chỉ trên tập Train để tránh data leakage.
2. **Xây dựng Baseline:**
   - Khởi tạo mô hình cơ sở đơn giản (ví dụ: Logistic Regression / MLP 1-2 tầng ẩn) để làm mốc benchmark.
3. **Thử nghiệm & Tối ưu hóa:**
   - So sánh các biến thể kiến trúc (số tầng, số neuron, activation, Dropout/BatchNorm) và hyperparameters (optimizer `SGD`/`Adam`, learning rate, batch size).
   - Lưu log vào `logs/` và checkpoint tốt nhất trên Validation vào `models/`.
4. **Chẩn đoán & Đánh giá:**
   - Trực quan hóa `Train Loss` vs `Val Loss` để nhận diện Underfitting/Overfitting.
   - Hiển thị ảnh `Predicted vs Actual` và phân tích các lớp dễ nhầm lẫn (Confusion Matrix) trước khi đánh giá một lần cuối trên tập Test.

---

## 6. Kết quả thực nghiệm (Experiments)

| Experiment / Model | Architecture & Hyperparameters | Val Accuracy | Test Accuracy | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `[TODO: Baseline]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| `[TODO: Experiment 2]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

---

## 7. Quy ước & Tái lập (Conventions & Reproducibility)
- **Random Seed:** Cố định seed cho `random`, `numpy`, và `torch` (`torch.manual_seed`, `torch.cuda.manual_seed_all`) để tái lập kết quả.
- **Tổ chức code:** Tách logic dùng chung (`dataset.py`, `model.py`, `train.py`, `evaluate.py`, `utils.py`) vào `src/`, tránh lặp code dài trong `notebooks/`.
- **Đặt tên:**
  - Python files/functions/variables: `snake_case`; Classes: `PascalCase`; Constants: `UPPER_SNAKE_CASE`.
  - Notebooks: đánh số thứ tự dạng `snake_case` (ví dụ: `01_eda.ipynb`, `02_baseline.ipynb`).
- **Quản lý Git:** Không commit dữ liệu tải về trong `data/`, trọng số trong `models/`, file log nặng trong `logs/`, hoặc API tokens/credentials.
