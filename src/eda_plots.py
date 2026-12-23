"""Module trực quan hóa (biểu đồ) cho bước EDA dữ liệu Fashion-MNIST."""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại (như `Path | str | None`)
from __future__ import annotations

from pathlib import Path  # Xử lý đường dẫn lưu ảnh gọn, tương thích đa hệ điều hành
from typing import Any  # Kiểu gợi ý cho dictionary báo cáo schema

import matplotlib.pyplot as plt  # Vẽ biểu đồ trực quan hóa schema và lưới 28x28
import numpy as np  # Tạo ma trận trạng thái 28x28 và vị trí đường lưới
import pandas as pd  # Đóng gói dữ liệu độ phủ để vẽ boxplot bằng seaborn
import seaborn as sns  # Vẽ boxplot phân bố độ phủ vật thể đẹp, gọn
from matplotlib.colors import BoundaryNorm, ListedColormap  # Bảng màu rời rạc 4 trạng thái
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # Chia bố cục nhiều vùng cân đối
from matplotlib.lines import Line2D  # Tạo ký hiệu đường/điểm cho chú giải boxplot
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # Vẽ thẻ bo góc, legend và khung đánh dấu pixel

# Nhập hằng số cấu hình chung, tiện ích reshape và danh sách cột chuẩn từ các module sẵn có
from src.config import (
    CLASS_NAMES,
    EDA_OUTPUT_DIR,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    RANDOM_SEED,
)
from src.data_loader import reshape_to_images
from src.eda_stats import EXPECTED_COLUMNS, _format_edge_columns

# Bảng màu và nhãn tiếng Việt cho 4 trạng thái của từng cột trong schema
_STATUS_COLORS: tuple[str, ...] = (
    "#66BB6A",  # 0: Hợp lệ (xanh lá)
    "#FFA726",  # 1: Sai vị trí (cam)
    "#EF5350",  # 2: Trùng tên / Sai kiểu int (đỏ)
    "#90A4AE",  # 3: Thiếu cột (xám xanh)
)
_STATUS_LABELS: tuple[str, ...] = (
    "Hợp lệ",
    "Sai vị trí",
    "Trùng tên / Sai kiểu int",
    "Thiếu cột",
)
_STATUS_BG_COLORS: tuple[str, ...] = (
    "#E8F5E9",  # 0: Nền nhạt xanh lá cho thẻ label
    "#FFF3E0",  # 1: Nền nhạt cam
    "#FFEBEE",  # 2: Nền nhạt đỏ
    "#ECEFF1",  # 3: Nền nhạt xám xanh
)

# Mô tả ngắn gọn 5 tiêu chí schema hiển thị ở vùng trái
_CHECK_DESCRIPTIONS: dict[str, str] = {
    "file_non_empty": "File tồn tại & có dòng dữ liệu mẫu",
    "exact_column_count": "Đúng tổng 785 cột (1 label + 784 pixel)",
    "no_duplicate_columns": "Không có tên cột bị trùng trên header",
    "exact_column_names_and_order": "Khớp tên & thứ tự label, pixel1..pixel784",
    "sample_integer_dtypes": "Các cột ở dòng mẫu đều là số nguyên",
}


def _classify_column_status(
    col_name: str,
    expected_index: int,
    raw_columns: list[str],
    raw_set: set[str],
    duplicate_set: set[str],
    non_int_set: set[str],
) -> int:
    """
    Hàm nội bộ: gán mã trạng thái (0..3) cho 1 cột chuẩn.

    Ưu tiên báo lỗi nặng trước: Thiếu (3) > Trùng / Sai kiểu (2) > Sai vị trí (1) > Hợp lệ (0).
    """
    if col_name not in raw_set:
        return 3
    if col_name in duplicate_set or col_name in non_int_set:
        return 2
    if expected_index >= len(raw_columns) or raw_columns[expected_index] != col_name:
        return 1
    return 0


def plot_schema_overview(
    schema_report: dict[str, Any],
    save_path: Path | str | None = EDA_OUTPUT_DIR / "schema_overview.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ sơ đồ trực quan hóa kết quả kiểm tra schema của CSV Fashion-MNIST.

    Bố cục gồm 2 vùng:
        - Vùng trái: thẻ cột `label`, tóm tắt danh sách cột đầu/cuối và bảng 5 tiêu chí PASS/FAIL.
        - Vùng phải: lưới `28 × 28` ánh xạ trực tiếp 784 cột `pixel1..pixel784` theo màu trạng thái.

    Tham số:
        schema_report: Dictionary kết quả trả về từ `src.eda_stats.check_csv_schema()`.
        save_path: Đường dẫn lưu file ảnh PNG (mặc định `output/eda/schema_overview.png`).
            Truyền `None` nếu không muốn lưu file.
        show: Nếu True, gọi `plt.show()` để hiển thị trực tiếp trong notebook.

    Trả về:
        Đối tượng `matplotlib.figure.Figure` đã vẽ.
    """
    # Bước 1: Trích xuất dữ liệu cần hiển thị từ `schema_report`
    file_name = Path(schema_report["file_path"]).name
    is_valid: bool = schema_report["is_valid"]
    num_columns: int = schema_report["num_columns"]
    expected_num_columns: int = schema_report["expected_num_columns"]
    sample_rows: int = schema_report["sample_rows_checked"]
    checks: dict[str, bool] = schema_report["checks"]
    raw_columns: list[str] = schema_report["columns"]
    column_dtypes: dict[str, str] = schema_report["column_dtypes"]
    sample_df = schema_report["sample_df"]

    raw_set = set(raw_columns)
    duplicate_set = set(schema_report["duplicate_columns"])
    non_int_set = set(schema_report["non_integer_columns"])

    # Bước 2: Phân loại trạng thái cho cột `label` và 784 cột `pixel1..pixel784`
    label_status = _classify_column_status(
        "label", 0, raw_columns, raw_set, duplicate_set, non_int_set
    )

    grid = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=int)
    for r in range(IMAGE_HEIGHT):
        for c in range(IMAGE_WIDTH):
            expected_idx = 1 + r * IMAGE_WIDTH + c
            col_name = EXPECTED_COLUMNS[expected_idx]
            grid[r, c] = _classify_column_status(
                col_name, expected_idx, raw_columns, raw_set, duplicate_set, non_int_set
            )

    # Đếm số ô pixel theo từng trạng thái để hiển thị kèm trên chú giải (legend)
    status_counts = [int(np.sum(grid == code)) for code in range(4)]

    # Bước 3: Khởi tạo figure nền trắng chia làm 2 vùng bằng GridSpec
    fig = plt.figure(figsize=(14.2, 6.8), dpi=150, facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.14, 1.06], wspace=0.12)

    overall_text = "ĐẠT" if is_valid else "CHƯA ĐẠT"
    overall_color = "#2E7D32" if is_valid else "#C62828"
    fig.suptitle(
        f"Kiểm tra Schema CSV: {file_name}  |  {num_columns}/{expected_num_columns} cột  |  Hợp lệ: {overall_text}",
        fontsize=13.5,
        fontweight="bold",
        color=overall_color,
        y=0.955,
    )

    # --- VÙNG TRÁI: Thẻ cột `label`, cấu trúc cột đầu/cuối và bảng 5 tiêu chí ---
    ax_info = fig.add_subplot(gs[0, 0])
    ax_info.set_xlim(0, 1)
    ax_info.set_ylim(0, 1)
    ax_info.axis("off")

    # Khối 1: Thẻ cột `label` (vị trí 0)
    label_card = FancyBboxPatch(
        (0.02, 0.77),
        0.96,
        0.18,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=_STATUS_BG_COLORS[label_status],
        edgecolor=_STATUS_COLORS[label_status],
        linewidth=1.8,
    )
    ax_info.add_patch(label_card)

    label_dtype = column_dtypes.get("label", "N/A")
    if not sample_df.empty and "label" in sample_df.columns:
        label_values = sample_df["label"].tolist()
        label_preview = f"Giá trị mẫu ({len(label_values)} dòng): {label_values}"
    else:
        label_preview = "Giá trị mẫu: (không có dữ liệu)"

    ax_info.text(
        0.05,
        0.905,
        f"Cột mục tiêu: label (vị trí 0)   •   Trạng thái: {_STATUS_LABELS[label_status]}",
        fontsize=10,
        fontweight="bold",
        color="#263238",
        va="center",
    )
    ax_info.text(
        0.05,
        0.845,
        f"Kiểu dữ liệu mẫu: {label_dtype}",
        fontsize=9.2,
        color="#37474F",
        va="center",
    )
    ax_info.text(
        0.05,
        0.795,
        label_preview,
        fontsize=9.0,
        color="#455A64",
        va="center",
    )

    # Khối 2: Thẻ cấu trúc danh sách cột rút gọn
    cols_card = FancyBboxPatch(
        (0.02, 0.55),
        0.96,
        0.18,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.4,
    )
    ax_info.add_patch(cols_card)

    edge_preview = _format_edge_columns(raw_columns, head=3, tail=2)
    ax_info.text(
        0.05,
        0.69,
        "Cấu trúc danh sách cột (Schema Header)",
        fontsize=10,
        fontweight="bold",
        color="#263238",
        va="center",
    )
    ax_info.text(
        0.05,
        0.635,
        f"Chuẩn: label, pixel1..pixel{IMAGE_HEIGHT * IMAGE_WIDTH}  |  Thực tế: {num_columns} cột (kiểm {sample_rows} dòng)",
        fontsize=8.6,
        color="#37474F",
        va="center",
    )
    ax_info.text(
        0.05,
        0.58,
        f"Đầu/cuối: {edge_preview}",
        fontsize=7.6,
        color="#455A64",
        family="monospace",
        va="center",
    )

    # Khối 3: Bảng 5 tiêu chí schema PASS / FAIL
    checks_card = FancyBboxPatch(
        (0.02, 0.04),
        0.96,
        0.47,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        linewidth=1.4,
    )
    ax_info.add_patch(checks_card)

    ax_info.text(
        0.05,
        0.475,
        "Kết quả 5 tiêu chí kiểm tra schema",
        fontsize=10,
        fontweight="bold",
        color="#263238",
        va="center",
    )

    row_y = 0.40
    row_step = 0.082
    for check_name, passed in checks.items():
        badge_color = "#2E7D32" if passed else "#C62828"
        badge_text = "PASS" if passed else "FAIL"
        desc = _CHECK_DESCRIPTIONS.get(check_name, "")

        # Huy hiệu màu PASS / FAIL
        badge = FancyBboxPatch(
            (0.05, row_y - 0.025),
            0.11,
            0.05,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=badge_color,
            edgecolor="none",
        )
        ax_info.add_patch(badge)
        ax_info.text(
            0.105,
            row_y,
            badge_text,
            fontsize=8.2,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
        )

        # Tên tiêu chí và mô tả ngắn tiếng Việt
        ax_info.text(
            0.19,
            row_y + 0.013,
            check_name,
            fontsize=8.4,
            fontweight="bold",
            color="#1E293B",
            family="monospace",
            va="center",
        )
        ax_info.text(
            0.19,
            row_y - 0.016,
            desc,
            fontsize=8.1,
            color="#475569",
            va="center",
        )
        row_y -= row_step

    # --- VÙNG PHẢI: Lưới 28 × 28 ánh xạ 784 cột pixel1..pixel784 ---
    ax_grid = fig.add_subplot(gs[0, 1])
    cmap = ListedColormap(_STATUS_COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    ax_grid.imshow(grid, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
    ax_grid.set_title(
        f"Bản đồ {IMAGE_HEIGHT * IMAGE_WIDTH} cột đặc trưng pixel1..pixel{IMAGE_HEIGHT * IMAGE_WIDTH} (lưới {IMAGE_HEIGHT}×{IMAGE_WIDTH})",
        fontsize=10.5,
        fontweight="bold",
        color="#263238",
        pad=10,
    )
    ax_grid.set_xlabel("Chỉ số cột ảnh (0 → 27)", fontsize=9.2, color="#37474F")
    ax_grid.set_ylabel("Chỉ số hàng ảnh (0 → 27)", fontsize=9.2, color="#37474F")

    # Ticks chính gọn gàng và lưới phụ màu trắng mảnh phân tách từng ô pixel
    ticks = [0, 7, 14, 21, 27]
    ax_grid.set_xticks(ticks)
    ax_grid.set_yticks(ticks)
    ax_grid.set_xticks(np.arange(-0.5, IMAGE_WIDTH, 1), minor=True)
    ax_grid.set_yticks(np.arange(-0.5, IMAGE_HEIGHT, 1), minor=True)
    ax_grid.grid(which="minor", color="white", linestyle="-", linewidth=0.55)
    ax_grid.tick_params(which="minor", bottom=False, left=False)
    ax_grid.tick_params(which="major", labelsize=8.5)

    # Đánh dấu 4 ô góc mốc để người đọc dễ liên hệ thứ tự phẳng (pixel1..pixel784) với ảnh 2D
    corner_markers = (
        (0, 0, "p1"),
        (0, IMAGE_WIDTH - 1, f"p{IMAGE_WIDTH}"),
        (IMAGE_HEIGHT - 1, 0, f"p{(IMAGE_HEIGHT - 1) * IMAGE_WIDTH + 1}"),
        (IMAGE_HEIGHT - 1, IMAGE_WIDTH - 1, f"p{IMAGE_HEIGHT * IMAGE_WIDTH}"),
    )
    for row_idx, col_idx, marker_text in corner_markers:
        ax_grid.text(
            col_idx,
            row_idx,
            marker_text,
            ha="center",
            va="center",
            fontsize=6.2,
            fontweight="bold",
            color="#1E293B",
            bbox={
                "boxstyle": "round,pad=0.14",
                "facecolor": "white",
                "edgecolor": "#334155",
                "linewidth": 0.4,
                "alpha": 0.88,
            },
        )

    # Chú giải ngang đặt bên dưới lưới kèm số lượng ô của từng trạng thái
    legend_handles = [
        Patch(
            facecolor=_STATUS_COLORS[code],
            edgecolor="#475569",
            linewidth=0.6,
            label=f"{_STATUS_LABELS[code]} ({status_counts[code]} ô)",
        )
        for code in range(4)
    ]
    ax_grid.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.3,
    )

    # Căn lề thủ công để tránh `tight_layout()` xung đột với tiêu đề chung và legend bên dưới
    fig.subplots_adjust(top=0.875, bottom=0.18, left=0.03, right=0.97)

    # Bước 4: Lưu ảnh PNG nếu người gọi truyền `save_path`
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"Đã lưu biểu đồ kiểm tra schema: {out_path}")

    # Hiển thị hình nếu đang chạy tương tác trong notebook
    if show:
        plt.show()

    return fig


def plot_class_sample_images(
    images: np.ndarray,
    labels: np.ndarray,
    samples_per_class: int = 5,
    class_names: tuple[str, ...] = CLASS_NAMES,
    seed: int = RANDOM_SEED,
    save_path: Path | str | None = EDA_OUTPUT_DIR / "class_sample_images.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ lưới ảnh mẫu Fashion-MNIST cho từng lớp sản phẩm (0..9) với thang xám cố định 0..255.

    Hỗ trợ 2 bố cục tự động:
        - `samples_per_class == 1`: lưới `2 × 5` (tối đa 10 ảnh).
        - `samples_per_class > 1`: lưới `num_classes × samples_per_class` (mặc định `10 × 5`).

    Tham số:
        images: Mảng ảnh phẳng `(N, 784)` hoặc mảng ảnh 2D `(N, 28, 28)`.
        labels: Mảng nhãn 1D `(N,)` tương ứng từng ảnh.
        samples_per_class: Số ảnh mẫu cần lấy cho mỗi lớp (phải > 0).
        class_names: Bộ tên lớp theo đúng thứ tự nhãn `0..len(class_names)-1`.
        seed: Hạt giống ngẫu nhiên cục bộ để chọn mẫu tái lập được.
        save_path: Đường dẫn lưu ảnh PNG (mặc định `output/eda/class_sample_images.png`).
            Truyền `None` nếu không muốn lưu file.
        show: Nếu True, gọi `plt.show()` để hiển thị trực tiếp trong notebook.

    Trả về:
        Đối tượng `matplotlib.figure.Figure` đã vẽ.
    """
    # Bước 1: Kiểm tra tính hợp lệ của tham số và chuẩn hóa ảnh về dạng 3D `(N, 28, 28)`
    if samples_per_class <= 0:
        raise ValueError("samples_per_class phải lớn hơn 0.")

    if images.ndim == 2:
        images_2d = reshape_to_images(images)
    elif images.ndim == 3 and images.shape[1:] == (IMAGE_HEIGHT, IMAGE_WIDTH):
        images_2d = images
    else:
        raise ValueError(
            f"images cần có shape (N, {IMAGE_HEIGHT * IMAGE_WIDTH}) hoặc "
            f"(N, {IMAGE_HEIGHT}, {IMAGE_WIDTH}), nhưng nhận {images.shape}."
        )

    labels_arr = np.asarray(labels)
    if len(images_2d) != len(labels_arr):
        raise ValueError(
            f"Số lượng ảnh ({len(images_2d)}) không khớp với số lượng nhãn ({len(labels_arr)})."
        )

    # Bước 2: Dùng bộ sinh số ngẫu nhiên cục bộ để chọn mẫu cố định theo `seed`
    # mà không làm thay đổi trạng thái ngẫu nhiên toàn cục của phiên chạy
    rng = np.random.default_rng(seed)
    num_classes = len(class_names)

    # Bước 3: Chọn bố cục lưới phù hợp với `samples_per_class`
    if samples_per_class == 1:
        n_rows = 2
        n_cols = int(np.ceil(num_classes / n_rows))
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(12.0, 5.2),
            dpi=150,
            facecolor="white",
            squeeze=False,
        )
        flat_axes = axes.ravel()

        # Vẽ từng lớp vào từng ô liên tiếp trên lưới 2 × 5
        for cls_id, cls_name in enumerate(class_names):
            ax = flat_axes[cls_id]
            cls_indices = np.flatnonzero(labels_arr == cls_id)

            if len(cls_indices) == 0:
                ax.text(
                    0.5,
                    0.5,
                    "Không có mẫu",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#64748B",
                )
                ax.set_title(f"{cls_id}: {cls_name}", fontsize=9.8, fontweight="bold", pad=6)
            else:
                sample_idx = int(rng.choice(cls_indices, size=1, replace=False)[0])
                # Khóa cố định thang sáng 0..255 để không làm sai lệch độ sáng giữa các lớp
                ax.imshow(
                    images_2d[sample_idx],
                    cmap="gray",
                    vmin=0,
                    vmax=255,
                    interpolation="nearest",
                )
                ax.set_title(
                    f"{cls_id}: {cls_name}\n(idx={sample_idx})",
                    fontsize=9.5,
                    fontweight="bold",
                    color="#1E293B",
                    pad=5,
                )

            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#94A3B8")
                spine.set_linewidth(0.8)

        # Ẩn các ô thừa nếu số lớp không chia hết cho 2
        for extra_idx in range(num_classes, len(flat_axes)):
            flat_axes[extra_idx].axis("off")

        fig.suptitle(
            f"Ảnh mẫu đại diện Fashion-MNIST ({num_classes} lớp × 1 ảnh/lớp | seed={seed})",
            fontsize=13.0,
            fontweight="bold",
            color="#1E293B",
            y=0.98,
        )
        fig.subplots_adjust(left=0.03, right=0.97, top=0.83, bottom=0.04, wspace=0.14, hspace=0.32)
    else:
        fig_width = max(8.5, 1.65 * samples_per_class + 2.2)
        fig_height = 1.25 * num_classes + 1.1
        fig, axes = plt.subplots(
            num_classes,
            samples_per_class,
            figsize=(fig_width, fig_height),
            dpi=150,
            facecolor="white",
            squeeze=False,
        )

        # Mỗi hàng ứng với 1 lớp sản phẩm, mỗi cột là 1 ảnh mẫu trong lớp đó
        for cls_id, cls_name in enumerate(class_names):
            cls_indices = np.flatnonzero(labels_arr == cls_id)
            if len(cls_indices) == 0:
                chosen_indices: np.ndarray | None = None
            else:
                use_replace = len(cls_indices) < samples_per_class
                chosen_indices = rng.choice(
                    cls_indices, size=samples_per_class, replace=use_replace
                )

            for col_idx in range(samples_per_class):
                ax = axes[cls_id, col_idx]
                if chosen_indices is None:
                    ax.text(
                        0.5,
                        0.5,
                        "Không có mẫu",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="#64748B",
                    )
                else:
                    sample_idx = int(chosen_indices[col_idx])
                    # Khóa cố định vmin=0, vmax=255 để giữ đúng cường độ sáng gốc của từng ảnh
                    ax.imshow(
                        images_2d[sample_idx],
                        cmap="gray",
                        vmin=0,
                        vmax=255,
                        interpolation="nearest",
                    )
                    ax.set_title(f"idx={sample_idx}", fontsize=8.0, color="#475569", pad=3)

                ax.set_xticks([])
                ax.set_yticks([])
                # Giữ viền xám mảnh để phân tách rõ nền ảnh đen trên nền trắng figure
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor("#94A3B8")
                    spine.set_linewidth(0.8)

                # Gắn nhãn tên lớp thẳng hàng ở bên trái cột đầu tiên
                if col_idx == 0:
                    ax.set_ylabel(
                        f"{cls_id}: {cls_name}",
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=12,
                        fontsize=10.0,
                        fontweight="bold",
                        color="#1E293B",
                    )

        fig.suptitle(
            f"Ảnh mẫu Fashion-MNIST ({num_classes} lớp × {samples_per_class} ảnh/lớp | seed={seed})",
            fontsize=13.5,
            fontweight="bold",
            color="#1E293B",
            y=0.982,
        )
        fig.subplots_adjust(left=0.17, right=0.98, top=0.942, bottom=0.02, wspace=0.14, hspace=0.34)

    # Bước 4: Lưu ảnh PNG nếu người gọi truyền `save_path`
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"Đã lưu biểu đồ ảnh mẫu 10 lớp: {out_path}")

    # Hiển thị hình nếu đang chạy tương tác trong notebook
    if show:
        plt.show()

    return fig


def _to_images_3d(images: np.ndarray) -> np.ndarray:
    """Hàm nội bộ: chuẩn hóa mảng ảnh về dạng 3D `(N, 28, 28)`."""
    if images.ndim == 2:
        return reshape_to_images(images)
    if images.ndim == 3 and images.shape[1:] == (IMAGE_HEIGHT, IMAGE_WIDTH):
        return images
    raise ValueError(
        f"images cần có shape (N, {IMAGE_HEIGHT * IMAGE_WIDTH}) hoặc "
        f"(N, {IMAGE_HEIGHT}, {IMAGE_WIDTH}), nhưng nhận {images.shape}."
    )


def _save_and_show(
    fig: plt.Figure,
    save_path: Path | str | None,
    show: bool,
    label: str,
) -> None:
    """Hàm nội bộ: lưu biểu đồ ra PNG (nếu có `save_path`) và gọi `plt.show()` (nếu `show=True`)."""
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"Đã lưu biểu đồ {label}: {out_path}")
    if show:
        plt.show()


def plot_duplicate_analysis(
    quality_report: dict[str, Any],
    images: np.ndarray,
    duplicate_pairs_df: pd.DataFrame,
    class_names: tuple[str, ...] = CLASS_NAMES,
    save_path: Path | str | None = EDA_OUTPUT_DIR / "duplicate_analysis.png",
    show: bool = True,
) -> plt.Figure:
    """
    Trực quan hóa phân bố dòng trùng dư thừa theo đủ 10 lớp kèm lưới cặp ảnh trùng đối chiếu.

    Vùng trái: biểu đồ cột ngang hiển thị số lượng, % trên tổng dòng trùng và % trên quy mô lớp.
    Vùng phải: cặp ảnh trùng thật đặt cạnh nhau để kiểm chứng trực quan lý do cần xóa trước Bước 3.
    """
    images_2d = _to_images_3d(images)
    num_samples = int(quality_report["num_samples"])
    total_dups = int(quality_report["exact_duplicate_rows_count"])
    num_conflicts = int(quality_report["label_conflict_images_count"])
    dup_df = quality_report["duplicate_distribution_by_class"]
    class_size = max(num_samples / max(len(class_names), 1), 1.0)

    # Bước 1: Tạo bảng đầy đủ 10 lớp (điền 0 cho các lớp không có dòng trùng như Sandal, Bag)
    dup_map = (
        dict(zip(dup_df["label"].astype(int), dup_df["duplicate_rows"].astype(int)))
        if not dup_df.empty
        else {}
    )
    bar_rows = [
        {
            "label": cls_id,
            "display_name": f"{cls_id}: {cls_name}",
            "duplicate_rows": int(dup_map.get(cls_id, 0)),
        }
        for cls_id, cls_name in enumerate(class_names)
    ]
    bar_df = pd.DataFrame(bar_rows).sort_values(
        by=["duplicate_rows", "label"], ascending=[False, True]
    )

    # Bước 2: Khởi tạo figure 2 vùng (khoảng trống wspace rộng để nhãn 2 bên không đè nhau)
    fig = plt.figure(figsize=(15.2, 6.8), dpi=150, facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.22, 0.92], wspace=0.48)

    fig.suptitle(
        f"Phân tích dòng trùng lặp hoàn toàn: {total_dups} dòng dư thừa  |  "
        f"{num_conflicts} ảnh xung đột nhãn (cần lọc trước khi chia Train/Val ở Bước 3)",
        fontsize=12.8,
        fontweight="bold",
        color="#1E293B",
        y=0.965,
    )

    # --- Vùng trái: Biểu đồ cột ngang cho đủ 10 lớp ---
    ax_bar = fig.add_subplot(gs[0, 0])
    counts = bar_df["duplicate_rows"].to_numpy()
    names = bar_df["display_name"].tolist()
    colors = ["#EF5350" if cnt > 0 else "#CBD5E1" for cnt in counts]

    y_pos = np.arange(len(names))
    ax_bar.barh(y_pos, counts, color=colors, edgecolor="#475569", linewidth=0.5, height=0.68)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(names, fontsize=9.4, color="#1E293B")
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Số dòng trùng dư thừa (cùng ảnh & cùng nhãn)", fontsize=9.6, color="#334155")
    ax_bar.set_title("Phân bố dòng trùng theo đủ 10 lớp", fontsize=10.8, fontweight="bold", pad=10)
    ax_bar.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.55)
    ax_bar.set_axisbelow(True)

    max_cnt = int(counts.max()) if len(counts) > 0 else 0
    ax_bar.set_xlim(0, max(max_cnt * 1.62, 3.0))

    # Gắn nhãn số lượng + % trên tổng dòng trùng + % trên quy mô lớp ngay cuối mỗi thanh
    for y_idx, cnt in enumerate(counts):
        if cnt > 0 and total_dups > 0:
            pct_total = 100.0 * cnt / total_dups
            pct_class = 100.0 * cnt / class_size
            txt = f" {cnt} ({pct_total:.1f}% | {pct_class:.2f}% lớp)"
            txt_color = "#991B1B"
        else:
            txt = " 0"
            txt_color = "#64748B"
        ax_bar.text(
            cnt,
            y_idx,
            txt,
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if cnt > 0 else "normal",
            color=txt_color,
        )

    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # --- Vùng phải: Lưới đối chiếu các cặp ảnh trùng thật ---
    if duplicate_pairs_df.empty:
        ax_empty = fig.add_subplot(gs[0, 1])
        ax_empty.axis("off")
        ax_empty.text(
            0.5,
            0.5,
            "Không có cặp dòng trùng hoàn toàn.",
            ha="center",
            va="center",
            fontsize=11,
            color="#475569",
            bbox={
                "boxstyle": "round,pad=0.6",
                "facecolor": "#F8FAFC",
                "edgecolor": "#CBD5E1",
            },
        )
    else:
        n_pairs = len(duplicate_pairs_df)
        inner_gs = GridSpecFromSubplotSpec(
            n_pairs, 2, subplot_spec=gs[0, 1], wspace=0.14, hspace=0.46
        )

        # Đặt tiêu đề nhỏ phía trên vùng phải bằng ax ẩn
        ax_title = fig.add_subplot(gs[0, 1])
        ax_title.axis("off")
        ax_title.set_title(
            f"Đối chiếu {n_pairs} cặp ảnh trùng tiêu biểu",
            fontsize=10.8,
            fontweight="bold",
            pad=10,
        )

        for row_idx, (_, pair) in enumerate(duplicate_pairs_df.iterrows()):
            lbl = int(pair["label"])
            cls_name = str(pair["class_name"])
            idx_a = int(pair["idx_a"])
            idx_b = int(pair["idx_b"])
            diff = float(pair["max_abs_diff"])

            for col_idx, sample_idx in enumerate((idx_a, idx_b)):
                ax_img = fig.add_subplot(inner_gs[row_idx, col_idx])
                ax_img.imshow(
                    images_2d[sample_idx],
                    cmap="gray",
                    vmin=0,
                    vmax=255,
                    interpolation="nearest",
                )
                ax_img.set_title(f"idx={sample_idx}", fontsize=8.0, color="#475569", pad=2)
                ax_img.set_xticks([])
                ax_img.set_yticks([])
                for spine in ax_img.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor("#94A3B8")
                    spine.set_linewidth(0.8)

                if col_idx == 0:
                    ax_img.set_ylabel(
                        f"{lbl}: {cls_name}\n(max|diff|={diff:.0f})",
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=10,
                        fontsize=8.3,
                        fontweight="bold",
                        color="#1E293B",
                    )

    fig.subplots_adjust(left=0.10, right=0.97, top=0.86, bottom=0.11)
    _save_and_show(fig, save_path, show, "phân tích dòng trùng lặp")
    return fig


def plot_extreme_brightness_images(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    save_path: Path | str | None = EDA_OUTPUT_DIR / "extreme_brightness_images.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ lưới 2 × 10 ảnh cực đoan sáng nhất và tối nhất (theo mean pixel) của từng lớp.

    Giúp kiểm chứng trực quan các mẫu cực trị đều là vật thể hợp lệ, không phải ảnh lỗi/toàn đen.
    """
    images_2d = _to_images_3d(images)
    labels_arr = np.asarray(labels)
    img_means = images_2d.mean(axis=(1, 2), dtype=np.float64)
    num_classes = len(class_names)

    fig, axes = plt.subplots(
        2,
        num_classes,
        figsize=(16.8, 5.0),
        dpi=150,
        facecolor="white",
        squeeze=False,
    )

    for cls_id, cls_name in enumerate(class_names):
        cls_indices = np.flatnonzero(labels_arr == cls_id)
        if len(cls_indices) == 0:
            for row_idx in range(2):
                axes[row_idx, cls_id].text(0.5, 0.5, "Trống", ha="center", va="center", fontsize=8)
                axes[row_idx, cls_id].set_xticks([])
                axes[row_idx, cls_id].set_yticks([])
            continue

        cls_means = img_means[cls_indices]
        darkest_idx = int(cls_indices[int(np.argmin(cls_means))])
        brightest_idx = int(cls_indices[int(np.argmax(cls_means))])

        for row_idx, sample_idx in enumerate((darkest_idx, brightest_idx)):
            ax = axes[row_idx, cls_id]
            ax.imshow(
                images_2d[sample_idx],
                cmap="gray",
                vmin=0,
                vmax=255,
                interpolation="nearest",
            )
            if row_idx == 0:
                ax.set_title(
                    f"{cls_id}: {cls_name}\nidx={sample_idx} | μ={img_means[sample_idx]:.1f}",
                    fontsize=7.9,
                    color="#1E293B",
                    pad=4,
                )
            else:
                ax.set_title(
                    f"idx={sample_idx} | μ={img_means[sample_idx]:.1f}",
                    fontsize=7.9,
                    color="#334155",
                    pad=4,
                )

            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("#94A3B8")
                spine.set_linewidth(0.8)

            if cls_id == 0:
                row_label = "Tối nhất\n(Min mean)" if row_idx == 0 else "Sáng nhất\n(Max mean)"
                ax.set_ylabel(
                    row_label,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=12,
                    fontsize=9.2,
                    fontweight="bold",
                    color="#1E293B",
                )

    fig.suptitle(
        "Ảnh cực đoan sáng nhất / tối nhất của 10 lớp (thang xám cố định 0..255)",
        fontsize=13.0,
        fontweight="bold",
        color="#1E293B",
        y=0.98,
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.81, bottom=0.04, wspace=0.14, hspace=0.32)
    _save_and_show(fig, save_path, show, "ảnh cực đoan sáng/tối")
    return fig


def plot_class_coverage_boxplot(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    save_path: Path | str | None = EDA_OUTPUT_DIR / "class_coverage_boxplot.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ boxplot nằm ngang phân bố độ phủ vật thể (`% pixel > 0`) của 10 lớp sản phẩm.

    Làm rõ ý nghĩa trục dọc/ngang, gắn trực tiếp giá trị số trên từng hình thoi đỏ (Mean),
    thêm cột đối chiếu `Mean | Median` bên phải, chú giải đủ 5 thành phần boxplot và nhận xét nhanh.
    """
    images_2d = _to_images_3d(images)
    flat_images = images_2d.reshape(len(images_2d), -1)
    labels_arr = np.asarray(labels)
    coverages = (flat_images > 0).mean(axis=1) * 100.0

    # Lọc các mẫu có nhãn hợp lệ và chuẩn bị nhãn hiển thị theo thứ tự 0 -> 9
    ordered_labels = [f"{cls_id}: {cls_name}" for cls_id, cls_name in enumerate(class_names)]
    valid_mask = (labels_arr >= 0) & (labels_arr < len(class_names))
    cov_df = pd.DataFrame(
        {
            "class_label": [ordered_labels[int(lbl)] for lbl in labels_arr[valid_mask]],
            "coverage_pct": coverages[valid_mask],
        }
    )

    # Tính trước Mean và Median từng lớp để gắn nhãn giá trị & kiểm tra độ cân bằng mẫu
    class_stats: list[tuple[int, float, float]] = []
    for cls_id in range(len(class_names)):
        cls_vals = coverages[labels_arr == cls_id]
        if len(cls_vals) == 0:
            class_stats.append((0, float("nan"), float("nan")))
        else:
            class_stats.append((int(len(cls_vals)), float(cls_vals.mean()), float(np.median(cls_vals))))

    sample_counts = [item[0] for item in class_stats]
    if len(set(sample_counts)) == 1 and sample_counts[0] > 0:
        y_count_note = f"mỗi lớp {sample_counts[0]:,} ảnh"
    else:
        y_count_note = f"tổng {sum(sample_counts):,} ảnh"

    fig, ax = plt.subplots(figsize=(14.0, 8.8), dpi=150, facecolor="white")

    # Vẽ boxplot ngang với `width=0.48` để chừa khoảng trống phía trên hộp cho nhãn Mean
    # Truyền `hue` kèm `legend=False` để tương thích sạch với seaborn 0.13+ (không cảnh báo)
    sns.boxplot(
        data=cov_df,
        x="coverage_pct",
        y="class_label",
        order=ordered_labels,
        hue="class_label",
        palette="Set2",
        legend=False,
        width=0.48,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "#DC2626",
            "markeredgewidth": 1.6,
            "markersize": 6.4,
            "zorder": 5,
        },
        flierprops={
            "marker": ".",
            "markersize": 2.2,
            "alpha": 0.22,
            "markerfacecolor": "#64748B",
            "markeredgecolor": "none",
        },
        linewidth=1.05,
        ax=ax,
    )

    # Làm rõ nhãn trục tung (dọc) và trục hoành (ngang)
    ax.set_ylabel(
        f"10 lớp sản phẩm thời trang\n(Label 0 → {len(class_names) - 1}; {y_count_note})",
        fontsize=10.0,
        fontweight="bold",
        color="#1E293B",
        labelpad=10,
    )
    ax.set_xlabel(
        "Độ phủ vật thể trên từng ảnh (% pixel > 0 trong tổng 784 pixel  |  0% = toàn đen, 100% = kín khung)",
        fontsize=9.8,
        fontweight="bold",
        color="#1E293B",
        labelpad=8,
    )
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 10))
    ax.set_xticklabels([f"{v}%" for v in range(0, 101, 10)], fontsize=9.0, color="#334155")
    ax.tick_params(axis="y", labelsize=9.6)
    # Chừa thêm khoảng phía trên hàng đầu tiên (0: T-shirt/top) để nhãn Mean không chạm viền trên
    ax.set_ylim(len(ordered_labels) - 0.42, -0.78)
    ax.grid(axis="x", linestyle="--", linewidth=0.65, alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Tiêu đề cột đối chiếu Mean | Median ở mép phải khung trục
    ax.text(
        1.018,
        1.01,
        "Mean   |  Median",
        transform=ax.transAxes,
        fontsize=8.8,
        fontweight="bold",
        color="#1E293B",
        family="monospace",
        ha="left",
        va="bottom",
    )

    # Gắn giá trị % trực tiếp phía trên mỗi hình thoi đỏ (Mean) và cột đối chiếu bên phải
    row_trans = ax.get_yaxis_transform()
    for y_idx, (cnt, mean_val, med_val) in enumerate(class_stats):
        if cnt == 0:
            continue
        ax.text(
            mean_val,
            y_idx - 0.28,
            f"{mean_val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#B91C1C",
            bbox={
                "boxstyle": "round,pad=0.14",
                "facecolor": "white",
                "edgecolor": "#FCA5A5",
                "linewidth": 0.6,
                "alpha": 0.94,
            },
            zorder=6,
        )
        ax.text(
            1.018,
            y_idx,
            f"{mean_val:5.1f}% | {med_val:5.1f}%",
            transform=row_trans,
            fontsize=8.5,
            color="#334155",
            family="monospace",
            ha="left",
            va="center",
        )

    # Tiêu đề chính và phụ đề giải thích rõ phép đo
    fig.suptitle(
        f"Phân bố độ phủ vật thể của {len(class_names)} lớp ({len(flat_images):,} ảnh tập Train)",
        fontsize=13.4,
        fontweight="bold",
        color="#1E293B",
        y=0.965,
    )
    ax.set_title(
        "Đo tỷ lệ diện tích khung 28×28 được vật thể chiếm chỗ (pixel > 0) — so sánh vị trí, độ rộng và ngoại lai giữa 10 lớp",
        fontsize=9.6,
        color="#475569",
        pad=12,
    )

    # Chú giải đủ 5 thành phần của boxplot đặt gọn bên dưới trục hoành
    legend_handles = [
        Patch(
            facecolor="#94A3B8",
            edgecolor="#334155",
            linewidth=0.9,
            alpha=0.75,
            label="Thân hộp (IQR: Q25 → Q75): chứa 50% ảnh phổ biến nhất",
        ),
        Line2D(
            [0],
            [0],
            color="#334155",
            linewidth=2.0,
            label="Vạch đứng trong hộp: Trung vị (Median / Q50)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="white",
            markeredgecolor="#DC2626",
            markeredgewidth=1.6,
            markersize=6.6,
            label="Hình thoi đỏ: Giá trị trung bình (Mean — ghi kèm số %)",
        ),
        Line2D(
            [0],
            [0],
            color="#334155",
            linewidth=1.1,
            marker="|",
            markersize=8,
            label="Râu ngang: Biên dao động bình thường (1.5 × IQR)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#64748B",
            markeredgecolor="none",
            alpha=0.55,
            markersize=5.0,
            label="Chấm xám mờ: Ảnh ngoại lai (rất mảnh hoặc rất kín khung)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.068),
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.3,
        columnspacing=2.0,
        handletextpad=0.7,
    )

    # Khung tóm tắt nhanh 3 nhóm độ phủ ở dưới cùng
    fig.text(
        0.50,
        0.014,
        "Nhận xét nhanh:  Nhóm áo & túi phủ rộng (~58–65%, 4 lớp áo chồng lấn mạnh)  •  "
        "Váy & bốt trung bình (~43–49%)  •  Quần, sneaker & sandal gọn mảnh (~32–35%)",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color="#1E293B",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#FEFCE8",
            "edgecolor": "#FDE047",
            "linewidth": 0.9,
        },
    )

    fig.subplots_adjust(left=0.14, right=0.84, top=0.88, bottom=0.25)
    _save_and_show(fig, save_path, show, "boxplot độ phủ vật thể 10 lớp")
    return fig


def plot_pixel_intensity_histogram(
    images: np.ndarray,
    pixel_stats: dict[str, Any],
    save_path: Path | str | None = EDA_OUTPUT_DIR / "pixel_intensity_histogram.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ histogram phân phối cường độ sáng pixel (0..255) gồm 2 khung: toàn dải và vùng vật thể (1..255).

    Tách riêng khung phóng to 1..255 giúp cột nền đen (0: ~50.18%) không đè bẹp phân phối sáng của vật thể.
    """
    flat_images = _to_images_3d(images).reshape(-1)
    hist = np.bincount(flat_images.astype(np.int64), minlength=256)[:256]
    total_pixels = int(hist.sum())
    pct_all = 100.0 * hist / max(total_pixels, 1)

    gs_dict = pixel_stats["global_stats"]
    global_mean = float(gs_dict["mean"])
    q75 = float(gs_dict["q75"])
    zero_pct = float(gs_dict["zero_ratio_pct"])
    sat_pct = float(gs_dict["saturated_ratio_pct"])

    levels_all = np.arange(256)
    bar_colors = ["#1E293B"] + ["#3B82F6"] * 254 + ["#EF4444"]

    fig, (ax_all, ax_fg) = plt.subplots(
        1, 2, figsize=(15.0, 5.5), dpi=150, facecolor="white"
    )

    # --- Vùng trái: Toàn bộ dải mức xám 0..255 ---
    ax_all.bar(levels_all, pct_all, width=1.0, color=bar_colors, edgecolor="none")
    ax_all.axvline(
        global_mean,
        color="#F59E0B",
        linestyle="--",
        linewidth=1.6,
        label=f"Mean toàn cục ({global_mean:.2f})",
    )
    ax_all.axvline(
        q75,
        color="#10B981",
        linestyle=":",
        linewidth=1.8,
        label=f"Q75 ({q75:.0f})",
    )
    ax_all.set_xlim(-2, 257)
    ax_all.set_ylim(0, max(float(pct_all.max()) * 1.16, 1.0))
    ax_all.set_xlabel("Giá trị pixel (0 = đen tuyệt đối → 255 = trắng tuyệt đối)", fontsize=9.5)
    ax_all.set_ylabel("Tỷ lệ trên toàn bộ pixel (%)", fontsize=9.5)
    ax_all.set_title("Toàn dải mức xám (0..255)", fontsize=11.0, fontweight="bold", pad=10)
    ax_all.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.55)
    ax_all.set_axisbelow(True)
    ax_all.legend(loc="upper center", bbox_to_anchor=(0.56, 0.98), fontsize=8.6, frameon=True)

    # Chú thích mũi tên cho cột nền đen (0) và cột bão hòa (255)
    ax_all.annotate(
        f"Nền đen (0): {zero_pct:.2f}%",
        xy=(0, pct_all[0]),
        xytext=(34, pct_all[0] * 0.96),
        arrowprops={"arrowstyle": "->", "color": "#1E293B", "lw": 1.1},
        fontsize=8.6,
        fontweight="bold",
        color="#1E293B",
        va="center",
    )
    ax_all.annotate(
        f"Bão hòa (255): {sat_pct:.2f}%",
        xy=(255, pct_all[255]),
        xytext=(170, pct_all[0] * 0.34),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.1},
        fontsize=8.5,
        fontweight="bold",
        color="#DC2626",
        va="center",
    )
    ax_all.spines["top"].set_visible(False)
    ax_all.spines["right"].set_visible(False)

    # --- Vùng phải: Phóng to vùng vật thể (1..255, loại bỏ nền đen 0) ---
    fg_hist = hist[1:]
    fg_levels = np.arange(1, 256)
    fg_total = int(fg_hist.sum())
    pct_fg = 100.0 * fg_hist / max(fg_total, 1)
    fg_mean = float((fg_hist * fg_levels).sum() / max(fg_total, 1))
    fg_sat_pct = float(pct_fg[-1])

    fg_colors = ["#3B82F6"] * 254 + ["#EF4444"]
    ax_fg.bar(fg_levels, pct_fg, width=1.0, color=fg_colors, edgecolor="none", alpha=0.92)
    ax_fg.axvline(
        fg_mean,
        color="#F59E0B",
        linestyle="--",
        linewidth=1.6,
        label=f"Mean vật thể ({fg_mean:.2f})",
    )
    ax_fg.set_xlim(0, 257)
    ax_fg.set_ylim(0, max(float(pct_fg.max()) * 1.18, 0.5))
    ax_fg.set_xlabel("Giá trị pixel vùng vật thể (1..255)", fontsize=9.5)
    ax_fg.set_ylabel("Tỷ lệ trong nhóm pixel > 0 (%)", fontsize=9.5)
    ax_fg.set_title(
        f"Phóng to vùng vật thể (bỏ nền đen 0, còn {100.0 - zero_pct:.2f}% pixel)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax_fg.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.55)
    ax_fg.set_axisbelow(True)
    ax_fg.legend(loc="upper left", fontsize=8.6, frameon=True)

    ax_fg.annotate(
        f"Đỉnh 255: {fg_sat_pct:.2f}%",
        xy=(255, pct_fg[-1]),
        xytext=(168, pct_fg[-1] * 0.94),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.1},
        fontsize=8.5,
        fontweight="bold",
        color="#DC2626",
        va="center",
    )
    ax_fg.spines["top"].set_visible(False)
    ax_fg.spines["right"].set_visible(False)

    fig.suptitle(
        f"Phân phối cường độ sáng pixel ({total_pixels:,} điểm ảnh tập Train)",
        fontsize=13.2,
        fontweight="bold",
        color="#1E293B",
        y=0.97,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.14, wspace=0.22)
    _save_and_show(fig, save_path, show, "histogram phân phối pixel")
    return fig


def plot_all_duplicate_images_by_class(
    images: np.ndarray,
    duplicate_pairs_df: pd.DataFrame,
    pairs_per_row: int = 3,
    save_dir: Path | str | None = EDA_OUTPUT_DIR,
    show: bool = True,
) -> dict[int, plt.Figure]:
    """
    Vẽ toàn bộ các cặp ảnh trùng hoàn toàn, tách thành từng hình riêng cho mỗi lớp có trùng.

    Mỗi cặp `A | B` đặt sát nhau trên cùng khung con để dễ đối chiếu trực tiếp, còn giữa các
    cặp khác nhau có khoảng trống rộng hơn. Ảnh lưu vào `save_dir/duplicates_cls_<id>_<slug>.png`.
    """
    if pairs_per_row <= 0:
        raise ValueError("pairs_per_row phải lớn hơn 0.")

    images_2d = _to_images_3d(images)

    if duplicate_pairs_df.empty:
        print("Không có cặp ảnh trùng lặp để vẽ.")
        return {}

    # Gom theo từng lớp và sắp xếp giảm dần theo số cặp trùng (sau đó tăng dần theo nhãn)
    grouped_items = [
        (int(lbl), cls_df.reset_index(drop=True))
        for lbl, cls_df in duplicate_pairs_df.groupby("label", sort=False)
    ]
    grouped_items.sort(key=lambda item: (-len(item[1]), item[0]))

    figs: dict[int, plt.Figure] = {}
    out_dir = Path(save_dir) if save_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for cls_id, cls_df in grouped_items:
        cls_name = str(cls_df["class_name"].iloc[0])
        n_pairs = len(cls_df)

        # Với 4 cặp dùng bố cục 2×2 cân đối; các số lượng khác dùng tối đa `pairs_per_row` cặp/hàng
        n_pair_cols = 2 if n_pairs == 4 else min(pairs_per_row, n_pairs)
        n_pair_rows = int(np.ceil(n_pairs / n_pair_cols))

        fig_width = 3.6 * n_pair_cols + 0.6
        fig_height = 2.05 * n_pair_rows + 1.15

        fig = plt.figure(figsize=(fig_width, fig_height), dpi=150, facecolor="white")
        outer_gs = GridSpec(n_pair_rows, n_pair_cols, wspace=0.24, hspace=0.45)

        for idx_pair, row in cls_df.iterrows():
            pair_num = int(idx_pair) + 1
            r = int(idx_pair) // n_pair_cols
            c = int(idx_pair) % n_pair_cols
            idx_a = int(row["idx_a"])
            idx_b = int(row["idx_b"])

            # Hai ảnh trong cùng 1 cặp đặt sát nhau (wspace nhỏ) để dễ nhìn sự giống hệt
            inner_gs = GridSpecFromSubplotSpec(
                1, 2, subplot_spec=outer_gs[r, c], wspace=0.06
            )
            for col_idx, (suffix, sample_idx) in enumerate((("A", idx_a), ("B", idx_b))):
                ax = fig.add_subplot(inner_gs[0, col_idx])
                ax.imshow(
                    images_2d[sample_idx],
                    cmap="gray",
                    vmin=0,
                    vmax=255,
                    interpolation="nearest",
                )
                ax.set_title(
                    f"#{pair_num}{suffix} | idx={sample_idx}",
                    fontsize=8.0,
                    color="#334155",
                    pad=3,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor("#64748B")
                    spine.set_linewidth(0.9)

        # Căn lề theo khoảng cách vật lý cố định để tiêu đề không đè hàng đầu dù ít hay nhiều hàng
        top_margin = 1.0 - 0.62 / fig_height
        suptitle_y = 1.0 - 0.18 / fig_height
        fig.suptitle(
            f"Toàn bộ ảnh trùng — Lớp {cls_id}: {cls_name} "
            f"({n_pairs} cặp = {n_pairs * 2} ảnh | max|diff|=0)",
            fontsize=11.5,
            fontweight="bold",
            color="#1E293B",
            y=suptitle_y,
        )
        fig.subplots_adjust(left=0.03, right=0.97, top=top_margin, bottom=0.03)

        if out_dir is not None:
            slug = cls_name.lower().replace("/", "_").replace(" ", "_")
            out_path = out_dir / f"duplicates_cls_{cls_id}_{slug}.png"
            fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
            print(f"Đã lưu ảnh trùng lớp {cls_id} ({cls_name}): {out_path}")

        if show:
            plt.show()

        figs[cls_id] = fig

    return figs


def plot_coverage_outliers_gallery(
    images: np.ndarray,
    extreme_outliers_df: pd.DataFrame,
    class_names: tuple[str, ...] = CLASS_NAMES,
    top_k: int = 4,
    save_path: Path | str | None = EDA_OUTPUT_DIR / "coverage_outliers_gallery.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ lưới `num_classes × (2 × top_k)` hiển thị các ảnh ngoại lai cực trị nhất theo độ phủ.

    Nửa trái (`top_k` cột, viền xanh): ngoại lai THẤP nhất (`cov < Q25 - 1.5×IQR`).
    Nửa phải (`top_k` cột, viền đỏ): ngoại lai CAO nhất (`cov > Q75 + 1.5×IQR`).
    """
    if top_k <= 0:
        raise ValueError("top_k phải lớn hơn 0.")

    images_2d = _to_images_3d(images)
    num_classes = len(class_names)

    fig_width = 1.65 * (2 * top_k) + 2.6
    fig_height = 1.48 * num_classes + 1.4
    fig = plt.figure(figsize=(fig_width, fig_height), dpi=150, facecolor="white")

    # Chừa 1 cột hẹp ở giữa (`index = top_k`) làm đường phân cách giữa 2 nửa thấp / cao
    width_ratios = [1.0] * top_k + [0.35] + [1.0] * top_k
    gs = GridSpec(
        num_classes,
        2 * top_k + 1,
        width_ratios=width_ratios,
        wspace=0.14,
        hspace=0.46,
    )

    # Vẽ đường nét đứt dọc phân tách rõ 2 nhóm ngoại lai
    ax_sep = fig.add_subplot(gs[:, top_k])
    ax_sep.set_xlim(0, 1)
    ax_sep.set_ylim(0, 1)
    ax_sep.axvline(0.5, color="#94A3B8", linestyle="--", linewidth=1.3)
    ax_sep.axis("off")

    for cls_id, cls_name in enumerate(class_names):
        if extreme_outliers_df.empty:
            low_df = extreme_outliers_df
            high_df = extreme_outliers_df
        else:
            cls_df = extreme_outliers_df[extreme_outliers_df["label"] == cls_id]
            low_df = cls_df[cls_df["side"] == "low"].sort_values("rank").head(top_k)
            high_df = cls_df[cls_df["side"] == "high"].sort_values("rank").head(top_k)

        # Vẽ nửa trái (ngoại lai thấp) và nửa phải (ngoại lai cao)
        sides = (
            (0, low_df, "#2563EB", "#1D4ED8"),
            (top_k + 1, high_df, "#DC2626", "#B91C1C"),
        )
        for col_offset, side_df, border_color, title_color in sides:
            side_rows = side_df.to_dict("records")
            for k in range(top_k):
                ax = fig.add_subplot(gs[cls_id, col_offset + k])
                if k < len(side_rows):
                    row = side_rows[k]
                    sample_idx = int(row["idx"])
                    cov_val = float(row["coverage_pct"])
                    ax.imshow(
                        images_2d[sample_idx],
                        cmap="gray",
                        vmin=0,
                        vmax=255,
                        interpolation="nearest",
                    )
                    ax.set_title(
                        f"idx={sample_idx}\ncov={cov_val:.1f}%",
                        fontsize=7.4,
                        color=title_color,
                        pad=3,
                    )
                    for spine in ax.spines.values():
                        spine.set_visible(True)
                        spine.set_edgecolor(border_color)
                        spine.set_linewidth(1.1)
                else:
                    # Ô trống khi lớp không có đủ `top_k` ngoại lai ở phía tương ứng
                    ax.set_facecolor("#F8FAFC")
                    ax.text(
                        0.5,
                        0.5,
                        "Không có",
                        ha="center",
                        va="center",
                        fontsize=7.6,
                        color="#94A3B8",
                    )
                    for spine in ax.spines.values():
                        spine.set_visible(True)
                        spine.set_edgecolor("#CBD5E1")
                        spine.set_linestyle("--")
                        spine.set_linewidth(0.8)

                ax.set_xticks([])
                ax.set_yticks([])

                if col_offset == 0 and k == 0:
                    ax.set_ylabel(
                        f"{cls_id}: {cls_name}",
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=10,
                        fontsize=9.8,
                        fontweight="bold",
                        color="#1E293B",
                    )

    fig.suptitle(
        f"Ảnh ngoại lai cực trị nhất theo độ phủ vật thể (Top {top_k} mỗi phía × {num_classes} lớp | thang xám 0..255)",
        fontsize=13.2,
        fontweight="bold",
        color="#1E293B",
        y=0.985,
    )

    # Nhãn tiêu đề cho 2 nửa trái / phải đặt ngay trên hàng đầu tiên
    fig.text(
        0.33,
        0.952,
        "← Ngoại lai THẤP nhất (cov < Q25 − 1.5×IQR)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1D4ED8",
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "#EFF6FF",
            "edgecolor": "#93C5FD",
            "linewidth": 0.9,
        },
    )
    fig.text(
        0.77,
        0.952,
        "Ngoại lai CAO nhất (cov > Q75 + 1.5×IQR) →",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#B91C1C",
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "#FEF2F2",
            "edgecolor": "#FCA5A5",
            "linewidth": 0.9,
        },
    )

    fig.subplots_adjust(left=0.12, right=0.985, top=0.915, bottom=0.02)
    _save_and_show(fig, save_path, show, "ảnh ngoại lai cực trị theo độ phủ")
    return fig


def plot_class_mean_and_std_images(
    mean_images: np.ndarray,
    std_images: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    save_path: Path | str | None = EDA_OUTPUT_DIR / "class_mean_std_images.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ lưới 2 × 10 gồm ảnh trung bình (`Mean Image`) và ảnh độ lệch chuẩn (`Std Image`) từng lớp.

    Hàng trên cho thấy hình bóng đại diện của từng lớp (thang xám cố định 0..255).
    Hàng dưới cho thấy vùng nào trong từng lớp biến thiên mạnh nhất (chung thang màu magma).
    """
    num_classes = len(class_names)
    max_std = float(np.nanmax(std_images))

    fig, axes = plt.subplots(
        2,
        num_classes,
        figsize=(16.8, 5.2),
        dpi=150,
        facecolor="white",
        squeeze=False,
    )

    std_im = None
    for cls_id, cls_name in enumerate(class_names):
        # Hàng 0: Ảnh trung bình của lớp
        ax_mean = axes[0, cls_id]
        ax_mean.imshow(
            mean_images[cls_id],
            cmap="gray",
            vmin=0,
            vmax=255,
            interpolation="nearest",
        )
        ax_mean.set_title(
            f"{cls_id}: {cls_name}",
            fontsize=8.6,
            fontweight="bold",
            color="#1E293B",
            pad=5,
        )
        ax_mean.set_xticks([])
        ax_mean.set_yticks([])
        for spine in ax_mean.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#94A3B8")
            spine.set_linewidth(0.8)

        # Hàng 1: Ảnh độ lệch chuẩn (vùng sáng vàng = biến thiên mạnh nhất giữa các mẫu cùng lớp)
        ax_std = axes[1, cls_id]
        std_im = ax_std.imshow(
            std_images[cls_id],
            cmap="magma",
            vmin=0,
            vmax=max_std,
            interpolation="nearest",
        )
        ax_std.set_xticks([])
        ax_std.set_yticks([])
        for spine in ax_std.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#94A3B8")
            spine.set_linewidth(0.8)

        if cls_id == 0:
            ax_mean.set_ylabel(
                "Ảnh trung bình\n(Mean Image)",
                rotation=0,
                ha="right",
                va="center",
                labelpad=12,
                fontsize=9.2,
                fontweight="bold",
                color="#1E293B",
            )
            ax_std.set_ylabel(
                "Độ lệch chuẩn\n(Std Image)",
                rotation=0,
                ha="right",
                va="center",
                labelpad=12,
                fontsize=9.2,
                fontweight="bold",
                color="#1E293B",
            )

    fig.subplots_adjust(
        left=0.10, right=0.918, top=0.82, bottom=0.06, wspace=0.12, hspace=0.22
    )

    # Thêm 1 thanh màu (colorbar) dùng chung cho hàng Std Image ở mép phải
    if std_im is not None:
        cbar_ax = fig.add_axes([0.932, 0.08, 0.012, 0.34])
        cbar = fig.colorbar(std_im, cax=cbar_ax)
        cbar.set_label("Std pixel", fontsize=8.8, color="#334155")
        cbar.ax.tick_params(labelsize=8.0)

    fig.suptitle(
        "Hình bóng trung bình (Mean) & Mức biến thiên nội lớp (Std) của 10 lớp",
        fontsize=13.2,
        fontweight="bold",
        color="#1E293B",
        y=0.96,
    )
    _save_and_show(fig, save_path, show, "Mean & Std Image của 10 lớp")
    return fig


def plot_per_pixel_std_heatmap(
    pixel_stats: dict[str, Any],
    save_path: Path | str | None = EDA_OUTPUT_DIR / "per_pixel_std_heatmap.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ bản đồ nhiệt `28 × 28` độ lệch chuẩn theo từng vị trí pixel kèm histogram phân phối 784 pixel.

    Khoanh khung đỏ 4 pixel góc có `std < 1.0` để giải thích trực quan lý do Bước 4 tránh per-pixel Z-score.
    """
    std_2d = pixel_stats["per_pixel_std_2d"]
    std_1d = pixel_stats["per_pixel_std"]
    low_var_df = pixel_stats["low_variance_pixels_df"]

    fig, (ax_map, ax_hist) = plt.subplots(
        1,
        2,
        figsize=(15.0, 5.8),
        dpi=150,
        facecolor="white",
        gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.28},
    )

    # --- Vùng trái: Heatmap 28 × 28 ---
    im = ax_map.imshow(std_2d, cmap="viridis", interpolation="nearest", aspect="equal")
    cbar = fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04)
    cbar.set_label("Độ lệch chuẩn (std)", fontsize=9.2, color="#334155")

    # Khoanh khung đỏ từng pixel góc có std < 1.0
    for _, row in low_var_df.iterrows():
        r_idx = int(row["row"])
        c_idx = int(row["col"])
        rect = Rectangle(
            (c_idx - 0.5, r_idx - 0.5),
            1.0,
            1.0,
            fill=False,
            edgecolor="#EF4444",
            linewidth=2.0,
            zorder=5,
        )
        ax_map.add_patch(rect)

    ticks = [0, 7, 14, 21, 27]
    ax_map.set_xticks(ticks)
    ax_map.set_yticks(ticks)
    ax_map.set_xlabel("Chỉ số cột ảnh (0 → 27)", fontsize=9.4)
    ax_map.set_ylabel("Chỉ số hàng ảnh (0 → 27)", fontsize=9.4)
    ax_map.set_title(
        f"Bản đồ Per-pixel Std 28×28 ({len(low_var_df)} ô góc std < 1.0)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    if not low_var_df.empty:
        pixel_names = ", ".join(low_var_df["pixel_name"].tolist())
        red_patch = Patch(
            facecolor="none",
            edgecolor="#EF4444",
            linewidth=1.8,
            label=f"std < 1.0: {pixel_names}",
        )
        ax_map.legend(
            handles=[red_patch],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            fontsize=8.3,
            frameon=True,
            facecolor="#FEF2F2",
            edgecolor="#FCA5A5",
        )

    # --- Vùng phải: Histogram phân phối của 784 vị trí pixel ---
    ax_hist.hist(
        std_1d,
        bins=32,
        color="#3B82F6",
        edgecolor="white",
        linewidth=0.6,
        alpha=0.88,
    )
    ax_hist.axvline(
        1.0,
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=f"std < 1.0 ({pixel_stats['std_lt_1_count']} pixel)",
    )
    ax_hist.axvline(
        5.0,
        color="#F59E0B",
        linestyle="--",
        linewidth=1.5,
        label=f"std < 5.0 ({pixel_stats['std_lt_5_count']} pixel)",
    )
    ax_hist.axvline(
        10.0,
        color="#10B981",
        linestyle="--",
        linewidth=1.5,
        label=f"std < 10.0 ({pixel_stats['std_lt_10_count']} pixel)",
    )
    ax_hist.set_xlabel("Độ lệch chuẩn của từng vị trí pixel (std)", fontsize=9.4)
    ax_hist.set_ylabel("Số lượng vị trí pixel (trên tổng 784)", fontsize=9.4)
    ax_hist.set_title(
        "Phân phối độ lệch chuẩn theo 784 cột đặc trưng",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_hist.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.55)
    ax_hist.set_axisbelow(True)
    ax_hist.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)

    # Hộp ghi chú ngắn liên kết quyết định kỹ thuật sang Bước 4 (Preprocessing)
    min_std = float(std_1d.min())
    ax_hist.text(
        0.5,
        -0.21,
        f"Lưu ý Bước 4: 4 pixel góc có std nhỏ nhất tới {min_std:.3f} → tránh Per-pixel Z-score "
        "(dễ khuếch đại nhiễu); ưu tiên X/255.0 hoặc Global Z-score.",
        transform=ax_hist.transAxes,
        ha="center",
        va="center",
        fontsize=8.2,
        color="#1E293B",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#FEFCE8",
            "edgecolor": "#FDE047",
            "linewidth": 0.9,
        },
    )

    fig.suptitle(
        "Phân tích biến thiên theo từng vị trí pixel (Per-pixel Std)",
        fontsize=13.2,
        fontweight="bold",
        color="#1E293B",
        y=0.97,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.85, bottom=0.22)
    _save_and_show(fig, save_path, show, "heatmap per-pixel std")
    return fig


def plot_cosine_similarity_heatmap(
    cosine_sim_df: pd.DataFrame,
    top_pairs_df: pd.DataFrame,
    save_path: Path | str | None = EDA_OUTPUT_DIR / "cosine_similarity_heatmap.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ ma trận nhiệt Cosine Similarity `10 × 10` cạnh biểu đồ cột ngang `Top 10` cặp giống nhau nhất.

    Làm nổi bật cụm lớp áo (`0, 2, 4, 6`) rất dễ nhầm lẫn khi dùng mô hình tuyến tính.
    """
    fig, (ax_hm, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(16.6, 6.8),
        dpi=150,
        facecolor="white",
        gridspec_kw={"width_ratios": [1.24, 0.92], "wspace": 0.44},
    )

    # --- Vùng trái: Heatmap ma trận Cosine Similarity 10×10 ---
    sns.heatmap(
        cosine_sim_df,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        vmin=0.40,
        vmax=1.00,
        square=True,
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 7.6},
        cbar_kws={"shrink": 0.80, "label": "Cosine Similarity"},
        ax=ax_hm,
    )
    ax_hm.set_title(
        "Ma trận Cosine Similarity giữa 10 ảnh trung bình",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_hm.tick_params(axis="x", labelsize=8.4)
    ax_hm.tick_params(axis="y", labelsize=8.4, rotation=0)
    plt.setp(ax_hm.get_xticklabels(), rotation=38, ha="right", rotation_mode="anchor")

    # --- Vùng phải: Cột ngang Top 10 cặp giống nhau nhất ---
    pair_labels = [
        f"{row['label_a']}:{row['class_a']} ↔ {row['label_b']}:{row['class_b']}"
        for _, row in top_pairs_df.iterrows()
    ]
    pair_scores = top_pairs_df["cosine_similarity"].to_numpy(dtype=np.float64)
    bar_colors = ["#DC2626" if s >= 0.94 else "#F59E0B" for s in pair_scores]

    y_pos = np.arange(len(pair_labels))
    ax_bar.barh(
        y_pos,
        pair_scores,
        color=bar_colors,
        edgecolor="#475569",
        linewidth=0.5,
        height=0.66,
    )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(pair_labels, fontsize=8.5, color="#1E293B")
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0.85, 1.038)
    ax_bar.set_xlabel(
        "Cosine Similarity (trục cắt từ 0.85 để dễ so sánh)",
        fontsize=9.3,
        color="#334155",
    )
    ax_bar.set_title(
        f"Top {len(top_pairs_df)} cặp lớp giống nhau nhất",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_bar.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.55)
    ax_bar.set_axisbelow(True)

    for y_idx, score in enumerate(pair_scores):
        ax_bar.text(
            score + 0.002,
            y_idx,
            f"{score:.4f}",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color="#991B1B" if score >= 0.94 else "#92400E",
        )

    ax_bar.legend(
        handles=[
            Patch(facecolor="#DC2626", edgecolor="#475569", linewidth=0.5, label="Rất cao (≥ 0.94 — cụm áo/Shirt)"),
            Patch(facecolor="#F59E0B", edgecolor="#475569", linewidth=0.5, label="Cao (0.85 – 0.94)"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.48, -0.20),
        fontsize=8.2,
        frameon=True,
    )
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    fig.suptitle(
        "Độ tương đồng hình dáng giữa 10 lớp (Inter-class Cosine Similarity)",
        fontsize=13.2,
        fontweight="bold",
        color="#1E293B",
        y=0.97,
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.19)
    _save_and_show(fig, save_path, show, "heatmap Cosine Similarity 10x10")
    return fig


def plot_pca_analysis(
    pca_result: dict[str, Any],
    labels: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    max_scatter_per_class: int = 300,
    seed: int = RANDOM_SEED,
    save_path: Path | str | None = EDA_OUTPUT_DIR / "pca_analysis.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ trực quan hóa PCA (chỉ để quan sát EDA): scatter `PCA 2D` và đường cong phương sai tích lũy.

    Lấy mẫu phân tầng `max_scatter_per_class` điểm/lớp để không đặc đen, đồng thời đánh dấu
    10 tâm cụm tính trên toàn bộ tập Train.
    """
    proj = pca_result["projection"]
    cum_var = pca_result["cumulative_variance_ratio"] * 100.0
    pc_pcts = pca_result["pc_variances_pct"]
    k_map = pca_result["n_components_for_variance"]
    labels_arr = np.asarray(labels)
    num_classes = len(class_names)

    rng = np.random.default_rng(seed)
    cmap = plt.get_cmap("tab10")

    fig, (ax_sc, ax_var) = plt.subplots(
        1,
        2,
        figsize=(16.2, 6.8),
        dpi=150,
        facecolor="white",
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.22},
    )

    # --- Vùng trái: Scatter PCA 2D lấy mẫu phân tầng + tâm cụm toàn tập ---
    for cls_id, cls_name in enumerate(class_names):
        cls_indices = np.flatnonzero(labels_arr == cls_id)
        if len(cls_indices) == 0:
            continue
        color = cmap(cls_id)

        take_n = min(max_scatter_per_class, len(cls_indices))
        sampled_idx = rng.choice(cls_indices, size=take_n, replace=False)
        ax_sc.scatter(
            proj[sampled_idx, 0],
            proj[sampled_idx, 1],
            s=13,
            alpha=0.40,
            color=color,
            edgecolors="none",
            label=f"{cls_id}: {cls_name}",
        )

        # Tâm cụm tính trên TOÀN BỘ mẫu của lớp (không chỉ trên mẫu lấy ngẫu nhiên)
        cx = float(proj[cls_indices, 0].mean())
        cy = float(proj[cls_indices, 1].mean())
        ax_sc.scatter(
            cx,
            cy,
            s=175,
            color="white",
            edgecolors="#0F172A",
            linewidths=1.4,
            zorder=9,
        )
        ax_sc.text(
            cx,
            cy,
            str(cls_id),
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
            zorder=10,
        )

    ax_sc.set_xlabel(f"PC1 ({pc_pcts[0]:.2f}% phương sai)", fontsize=9.6)
    ax_sc.set_ylabel(f"PC2 ({pc_pcts[1]:.2f}% phương sai)", fontsize=9.6)
    ax_sc.set_title(
        f"Chiếu PCA 2D (tổng {pc_pcts[0] + pc_pcts[1]:.2f}% phương sai | {max_scatter_per_class} mẫu/lớp)",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax_sc.grid(True, linestyle="--", linewidth=0.55, alpha=0.45)
    ax_sc.set_axisbelow(True)
    ax_sc.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=5,
        fontsize=7.9,
        frameon=True,
        markerscale=1.6,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    ax_sc.spines["top"].set_visible(False)
    ax_sc.spines["right"].set_visible(False)

    # --- Vùng phải: Đường cong phương sai tích lũy (1 → 784 chiều) ---
    dims = np.arange(1, len(cum_var) + 1)
    ax_var.plot(dims, cum_var, color="#2563EB", linewidth=2.0, label="Phương sai tích lũy (%)")
    ax_var.set_xlim(1, len(cum_var))
    ax_var.set_ylim(20, 103)
    ax_var.set_xlabel("Số thành phần chính giữ lại (k)", fontsize=9.6)
    ax_var.set_ylabel("Phương sai giải thích tích lũy (%)", fontsize=9.6)
    ax_var.set_title(
        "Phương sai tích lũy theo số chiều PCA (1 → 784)",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax_var.grid(True, linestyle="--", linewidth=0.55, alpha=0.55)

    # Định vị lệch nhau hợp lý để 4 nhãn mốc 80% / 90% / 95% / 99% không bao giờ chạm chữ
    marker_specs = (
        (80, "#10B981", (95, 62)),
        (90, "#F59E0B", (185, 73)),
        (95, "#EF4444", (320, 81)),
        (99, "#7C3AED", (450, 87.5)),
    )
    for pct, color, text_xy in marker_specs:
        k_val = int(k_map[pct])
        y_val = float(cum_var[k_val - 1])
        ax_var.scatter([k_val], [y_val], color=color, s=50, zorder=6, edgecolor="white", linewidth=0.8)
        ax_var.axhline(pct, color=color, linestyle=":", linewidth=0.9, alpha=0.65)
        ax_var.axvline(k_val, color=color, linestyle=":", linewidth=0.9, alpha=0.65)
        ax_var.annotate(
            f"{pct}%: k={k_val}",
            xy=(k_val, y_val),
            xytext=text_xy,
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.1},
            fontsize=8.6,
            fontweight="bold",
            color=color,
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "white",
                "edgecolor": color,
                "linewidth": 0.7,
                "alpha": 0.94,
            },
            zorder=7,
        )

    ax_var.legend(loc="lower right", fontsize=8.6, frameon=True)
    ax_var.spines["top"].set_visible(False)
    ax_var.spines["right"].set_visible(False)

    fig.suptitle(
        "Phân tích PCA trên tập Train (chỉ phục vụ quan sát EDA, chưa dùng huấn luyện)",
        fontsize=13.2,
        fontweight="bold",
        color="#1E293B",
        y=0.97,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.85, bottom=0.20)
    _save_and_show(fig, save_path, show, "PCA 2D và phương sai tích lũy")
    return fig
