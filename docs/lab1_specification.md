# Practice 1: PyTorch FashionMNIST Classification

![Practice 1 Slide](./practice1_slide.jpg)

## Đề bài gốc (Original Prompt)

**Exercise: PyTorch FashionMNIST Classification**

1. **Learn:** Study PyTorch Tensors, Datasets/Loaders, Transforms, Model Building, Autograd, Optimization, and Model Saving/Loading.
2. **Implement:**
   - Load FashionMNIST dataset.
   - Apply transforms.
   - Build a neural network.
   - Create a training loop (forward, loss, backward, optimize).
   - Evaluate model accuracy.
   - Save and load the model.
3. **Tasks:**
   - Experiment with network/hyperparameters.
   - Visualize loss.
   - Display predicted vs actual images.
4. **Deliver:** Python code, brief report, loss graphs, image displays.
5. **Use:** PyTorch docs/tutorials.

---

## Ánh xạ đầu ra vào cấu trúc thư mục (`Lab1_Deep/`)

| Đầu ra yêu cầu (Deliverable) | Thư mục lưu trữ | Mô tả chi tiết |
| :--- | :--- | :--- |
| Python code | `src/`, `notebooks/` | Mã nguồn module tái sử dụng (`dataset.py`, `model.py`, `train.py`, `evaluate.py`, `utils.py`) trong `src/` và notebook thử nghiệm trong `notebooks/`. |
| Saved models | `models/` | Trọng số / checkpoint mô hình (`*.pth` / `*.pt`) dùng để save & load đánh giá. |
| Loss graphs | `outputs/` | Biểu đồ `Train Loss` / `Val Loss` và `Accuracy` qua các epochs. |
| Image displays (Predicted vs Actual) | `outputs/` | Hình ảnh trực quan hóa mẫu dự đoán đúng/sai kèm nhãn thực tế và nhãn dự đoán. |
| Brief report | `docs/`, `README.md` | Báo cáo ngắn tổng hợp cấu hình thử nghiệm, kết quả, nhận xét và phân tích lỗi. |
