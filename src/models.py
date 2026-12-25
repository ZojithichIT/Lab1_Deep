"""Module định nghĩa các kiến trúc mô hình PyTorch cho Lab 1 (Fashion-MNIST).

Bao gồm:
- `SoftmaxRegression`: mô hình tuyến tính Baseline (784 → 10, không có tầng ẩn phi tuyến).
- `FashionMLP`: mạng nơ-ron đa tầng (MLP) linh hoạt hỗ trợ tùy chọn BatchNorm1d và Dropout
  (Bước 5 chạy bản thuần `dropout=0.0, use_batchnorm=False`; Bước 6 dùng lại để tối ưu).
- `count_parameters`: đếm tổng số tham số và số tham số huấn luyện được.
"""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại
from __future__ import annotations

import torch  # Kiểu Tensor cho đầu vào/đầu ra
import torch.nn as nn  # Các lớp mạng nơ-ron chuẩn của PyTorch

# Nhập hằng số bài toán từ `src/config.py`
from src.config import NUM_CLASSES, NUM_FEATURES


class SoftmaxRegression(nn.Module):
    """
    Mô hình tuyến tính Baseline (Softmax Regression) cho phân loại 10 lớp Fashion-MNIST.

    Trả về `logits` thô shape `(batch_size, num_classes)` chưa qua Softmax để truyền trực tiếp
    vào `nn.CrossEntropyLoss` (ổn định số học hơn khi tích hợp sẵn LogSoftmax).
    """

    def __init__(
        self,
        input_dim: int = NUM_FEATURES,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.input_dim: int = int(input_dim)
        self.num_classes: int = int(num_classes)
        # Chỉ 1 tầng tuyến tính duy nhất: 784 * 10 + 10 = 7,850 tham số
        self.linear = nn.Linear(self.input_dim, self.num_classes)
        self.config: dict[str, int] = {
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lan truyền xuôi: nhận tensor phẳng `(batch_size, 784)`, trả `logits` `(batch_size, 10)`."""
        return self.linear(x)


class FashionMLP(nn.Module):
    """
    Mạng Multi-Layer Perceptron (MLP) cho phân loại ảnh Fashion-MNIST đã duỗi phẳng.

    Ở Bước 5 chạy phiên bản thuần (`hidden_dims=(256, 128)`, `dropout=0.0`, `use_batchnorm=False`)
    để đo mức cải thiện từ tính phi tuyến và quan sát rõ hiện tượng overfitting.
    Ở Bước 6 có thể bật `use_batchnorm=True` hoặc `dropout > 0` ngay trên cùng class này.
    """

    def __init__(
        self,
        input_dim: int = NUM_FEATURES,
        hidden_dims: tuple[int, ...] = (256, 128),
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.0,
        use_batchnorm: bool = False,
    ) -> None:
        super().__init__()
        if len(hidden_dims) < 1:
            raise ValueError("hidden_dims phải có ít nhất 1 tầng ẩn.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout phải nằm trong [0.0, 1.0), nhưng nhận {dropout}.")

        layers: list[nn.Module] = []
        prev_dim = int(input_dim)

        # Xây dựng tuần tự các khối tầng ẩn: Linear -> [BatchNorm1d] -> ReLU -> [Dropout]
        for h_dim in hidden_dims:
            h_int = int(h_dim)
            layers.append(nn.Linear(prev_dim, h_int))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h_int))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(p=float(dropout)))
            prev_dim = h_int

        # Tầng đầu ra xuất `logits` thô (10 lớp), KHÔNG gắn Softmax vì CrossEntropyLoss đã tích hợp sẵn
        layers.append(nn.Linear(prev_dim, int(num_classes)))

        self.network = nn.Sequential(*layers)
        self.config: dict[str, object] = {
            "input_dim": int(input_dim),
            "hidden_dims": [int(d) for d in hidden_dims],
            "num_classes": int(num_classes),
            "dropout": float(dropout),
            "use_batchnorm": bool(use_batchnorm),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lan truyền xuôi: nhận tensor `(batch_size, 784)`, trả `logits` `(batch_size, 10)`."""
        return self.network(x)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Đếm tổng số tham số và số tham số có thể huấn luyện của một mô hình PyTorch."""
    total = int(sum(p.numel() for p in model.parameters()))
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return {"total": total, "trainable": trainable}
