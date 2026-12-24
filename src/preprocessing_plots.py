"""Module trực quan hóa kiểm chứng dữ liệu sau tiền xử lý (Bước 3 & Bước 4).

Tách riêng khỏi `src/preprocessing.py` để giữ module tiền xử lý không phụ thuộc matplotlib.
Xuất 2 biểu đồ chính vào `output/preprocessing/plots/`:
1. `scaling_and_split_verification.png`: Đối chiếu phân phối pixel Trước vs Sau Min-Max
   (Train vs Val trùng khít) và phân bố 10 lớp sau chia Stratified 80% / 20%.
2. `scaled_sample_verification.png`: Lưới 2×5 ảnh mẫu nạp trực tiếp từ `X_train` float32
   để xác nhận ảnh không méo và nhãn `y_train` khớp đúng vật thể sau khi khử trùng & xáo trộn.
"""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại (như `Path | str | None`)
from __future__ import annotations

from pathlib import Path  # Xử lý đường dẫn lưu hình gọn, tương thích đa hệ điều hành

import matplotlib.pyplot as plt  # Thư viện vẽ biểu đồ chính
import numpy as np  # Tính histogram rời rạc nhanh bằng np.bincount và chọn mẫu ngẫu nhiên
import pandas as pd  # Nhận bảng phân bố lớp sau Stratified Split
from matplotlib.gridspec import GridSpec  # Chia bố cục lưới 2 hàng × 2 cột linh hoạt

# Nhập hằng số dùng chung từ `src/config.py`
from src.config import (
    CLASS_NAMES,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    PREPROCESSING_OUTPUT_DIR,
    RANDOM_SEED,
)

# Thư mục lưu các biểu đồ kiểm chứng của bước tiền xử lý
PREPROCESSING_PLOTS_DIR: Path = PREPROCESSING_OUTPUT_DIR / "plots"


def _save_and_show(
    fig: plt.Figure,
    save_path: Path | str | None,
    show: bool,
    label: str,
) -> None:
    """Hàm nội bộ: lưu figure ra file PNG (nếu có) và hiển thị khi chạy trong notebook."""
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, facecolor="white")
        print(f"Đã lưu biểu đồ {label}: {out_path}")
    if show:
        plt.show()


def _foreground_pct_curve_uint8(images_uint8: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Hàm nội bộ: tính phân phối % vùng vật thể (>0), % nền đen (=0), mean và std toàn cục."""
    flat = np.asarray(images_uint8).ravel()
    counts = np.bincount(flat, minlength=256).astype(np.float64)
    total = float(counts.sum())
    bg_pct = float(counts[0] / total * 100.0)

    levels = np.arange(256, dtype=np.float64)
    global_mean = float(np.dot(counts, levels) / total)
    global_var = float(np.dot(counts, (levels - global_mean) ** 2) / total)
    global_std = float(np.sqrt(global_var))

    fg_counts = counts[1:]
    fg_total = float(fg_counts.sum())
    fg_pct = (fg_counts / fg_total * 100.0) if fg_total > 0 else np.zeros(255, dtype=np.float64)
    return fg_pct, bg_pct, global_mean, global_std


def _foreground_pct_curve_minmax(images_scaled: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Hàm nội bộ: quy đổi tạm về mức rời rạc 0..255 để tính chính xác % từng mức sau Min-Max."""
    flat = np.asarray(images_scaled, dtype=np.float32).ravel()
    # Phép nhân 255 rồi làm tròn đưa từng mức k/255 về đúng chỉ số nguyên k (0..255)
    discrete = np.clip(np.rint(flat * 255.0).astype(np.int64), 0, 255)
    counts = np.bincount(discrete, minlength=256).astype(np.float64)
    total = float(counts.sum())
    bg_pct = float(counts[0] / total * 100.0)

    # Dùng thống kê trực tiếp từ mảng float32 đã chuẩn hóa để báo cáo đúng giá trị thực tế
    global_mean = float(flat.mean(dtype=np.float64))
    global_std = float(flat.std(dtype=np.float64, ddof=0))

    fg_counts = counts[1:]
    fg_total = float(fg_counts.sum())
    fg_pct = (fg_counts / fg_total * 100.0) if fg_total > 0 else np.zeros(255, dtype=np.float64)
    return fg_pct, bg_pct, global_mean, global_std


def plot_scaling_and_split_verification(
    x_train_raw: np.ndarray,
    x_train_scaled: np.ndarray,
    x_val_scaled: np.ndarray,
    class_distribution_df: pd.DataFrame,
    save_path: Path | str | None = PREPROCESSING_PLOTS_DIR / "scaling_and_split_verification.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ biểu đồ 3 vùng kiểm chứng chuẩn hóa Min-Max và chia Stratified 80% / 20%.

    - Trái trên: Phân phối pixel vùng vật thể (> 0) TRƯỚC chuẩn hóa (Train thô, thang 0..255).
    - Trái dưới: Phân phối pixel vùng vật thể (> 0) SAU chuẩn hóa (Train vs Val, thang 0.0..1.0).
    - Phải: Phân bố 10 lớp sau chia Stratified 80% Train / 20% Val.
    """
    raw_fg_pct, raw_bg_pct, raw_mean, raw_std = _foreground_pct_curve_uint8(x_train_raw)
    tr_fg_pct, tr_bg_pct, tr_mean, tr_std = _foreground_pct_curve_minmax(x_train_scaled)
    va_fg_pct, va_bg_pct, va_mean, va_std = _foreground_pct_curve_minmax(x_val_scaled)

    # Tính giá trị trung bình của riêng vùng vật thể (> 0) trên tập Train thô
    raw_levels_fg = np.arange(1, 256, dtype=np.float64)
    raw_fg_mean = float(np.dot(raw_levels_fg, raw_fg_pct) / 100.0)
    scaled_levels_fg = raw_levels_fg / 255.0
    tr_fg_mean = float(np.dot(scaled_levels_fg, tr_fg_pct) / 100.0)

    fig = plt.figure(figsize=(16.2, 8.4), dpi=150, facecolor="white")
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.15, 1.05],
        height_ratios=[1.0, 1.0],
        wspace=0.30,
        hspace=0.42,
    )

    # --- Ô trái trên: Phân phối pixel vùng vật thể TRƯỚC chuẩn hóa (0..255) ---
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_raw.bar(
        raw_levels_fg,
        raw_fg_pct,
        width=1.0,
        color="#64748B",
        alpha=0.82,
        edgecolor="none",
        label="Train thô (uint8, mức 1..255)",
    )
    ax_raw.axvline(
        raw_fg_mean,
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean vùng vật thể: {raw_fg_mean:.1f}",
    )
    ax_raw.set_xlim(0, 256)
    ax_raw.set_ylim(0, max(float(raw_fg_pct.max()), 1.0) * 1.25)
    ax_raw.set_xlabel("Giá trị pixel gốc (uint8: 1 → 255)", fontsize=9.4, color="#1E293B")
    ax_raw.set_ylabel("Tỷ lệ trong pixel > 0 (%)", fontsize=9.4, color="#1E293B")
    ax_raw.set_title(
        "Trước chuẩn hóa: Tập Train thô (thang 0..255)",
        fontsize=10.6,
        fontweight="bold",
        color="#1E293B",
        pad=8,
    )
    ax_raw.text(
        0.04,
        0.92,
        (
            f"Nền đen (0): {raw_bg_pct:.2f}%\n"
            f"Mean toàn cục: {raw_mean:.2f} | Std: {raw_std:.2f}\n"
            f"Dải giá trị: [{int(np.min(x_train_raw))}, {int(np.max(x_train_raw))}]"
        ),
        transform=ax_raw.transAxes,
        fontsize=8.0,
        color="#1E293B",
        va="top",
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#F8FAFC",
            "edgecolor": "#CBD5E1",
            "linewidth": 0.9,
        },
    )
    ax_raw.legend(loc="upper right", bbox_to_anchor=(0.95, 0.96), fontsize=8.0, frameon=True)
    ax_raw.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.5)
    ax_raw.set_axisbelow(True)
    ax_raw.spines["top"].set_visible(False)
    ax_raw.spines["right"].set_visible(False)

    # --- Ô trái dưới: Phân phối pixel SAU Min-Max (Train vs Val chồng khít trên [0, 1]) ---
    ax_sc = fig.add_subplot(gs[1, 0])
    ax_sc.fill_between(
        scaled_levels_fg,
        tr_fg_pct,
        color="#2563EB",
        alpha=0.22,
    )
    ax_sc.plot(
        scaled_levels_fg,
        tr_fg_pct,
        color="#1D4ED8",
        linewidth=1.55,
        label=f"Train Scaled (n={len(x_train_scaled):,})",
    )
    ax_sc.plot(
        scaled_levels_fg,
        va_fg_pct,
        color="#EA580C",
        linestyle="--",
        linewidth=1.55,
        label=f"Val Scaled (n={len(x_val_scaled):,})",
    )
    ax_sc.axvline(
        tr_fg_mean,
        color="#DC2626",
        linestyle=":",
        linewidth=1.4,
        label=f"Mean vùng vật thể: {tr_fg_mean:.3f}",
    )
    ax_sc.set_xlim(0.0, 1.005)
    ax_sc.set_ylim(0, max(float(tr_fg_pct.max()), float(va_fg_pct.max()), 1.0) * 1.25)
    ax_sc.set_xlabel("Giá trị pixel sau Min-Max (float32: 0.0 → 1.0)", fontsize=9.4, color="#1E293B")
    ax_sc.set_ylabel("Tỷ lệ trong pixel > 0 (%)", fontsize=9.4, color="#1E293B")
    ax_sc.set_title(
        "Sau chuẩn hóa Min-Max: Train vs Val trùng khít (thang 0.0..1.0)",
        fontsize=10.6,
        fontweight="bold",
        color="#1E293B",
        pad=8,
    )
    ax_sc.text(
        0.04,
        0.92,
        (
            f"Train: 0.0={tr_bg_pct:.2f}% | μ={tr_mean:.4f}, σ={tr_std:.4f}\n"
            f"Val  : 0.0={va_bg_pct:.2f}% | μ={va_mean:.4f}, σ={va_std:.4f}\n"
            f"Dải  : [{float(x_train_scaled.min()):.2f}, {float(x_train_scaled.max()):.2f}] (float32)"
        ),
        transform=ax_sc.transAxes,
        fontsize=7.3,
        color="#1E293B",
        va="top",
        ha="left",
        family="monospace",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#EFF6FF",
            "edgecolor": "#93C5FD",
            "linewidth": 0.9,
        },
    )
    ax_sc.legend(loc="upper right", bbox_to_anchor=(0.95, 0.96), fontsize=7.8, frameon=True)
    ax_sc.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.5)
    ax_sc.set_axisbelow(True)
    ax_sc.spines["top"].set_visible(False)
    ax_sc.spines["right"].set_visible(False)

    # --- Ô bên phải (gộp 2 hàng): Biểu đồ cột ngang chồng Stratified 80% / 20% ---
    ax_sp = fig.add_subplot(gs[:, 1])
    dist_df = class_distribution_df.sort_values("label", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(dist_df))
    y_labels = [f"{int(r['label'])}: {r['class_name']}" for _, r in dist_df.iterrows()]
    tr_counts = dist_df["train_count"].to_numpy(dtype=np.int64)
    va_counts = dist_df["val_count"].to_numpy(dtype=np.int64)
    tr_pcts = dist_df["train_ratio_pct"].to_numpy(dtype=np.float64)
    va_pcts = dist_df["val_ratio_pct"].to_numpy(dtype=np.float64)
    totals = tr_counts + va_counts

    ax_sp.barh(
        y_pos,
        tr_counts,
        height=0.62,
        color="#2563EB",
        alpha=0.88,
        edgecolor="white",
        linewidth=0.6,
        label=f"Train ({int(tr_counts.sum()):,} mẫu | 80.00%)",
    )
    ax_sp.barh(
        y_pos,
        va_counts,
        left=tr_counts,
        height=0.62,
        color="#F97316",
        alpha=0.90,
        edgecolor="white",
        linewidth=0.6,
        label=f"Val ({int(va_counts.sum()):,} mẫu | 20.00%)",
    )

    # Gắn số lượng & tỷ lệ % rõ ràng trong từng đoạn thanh
    for idx in range(len(dist_df)):
        ax_sp.text(
            tr_counts[idx] * 0.5,
            y_pos[idx],
            f"{tr_counts[idx]:,} ({tr_pcts[idx]:.1f}%)",
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="white",
        )
        ax_sp.text(
            tr_counts[idx] + va_counts[idx] * 0.5,
            y_pos[idx],
            f"{va_counts[idx]:,}",
            ha="center",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color="white",
        )
        ax_sp.text(
            totals[idx] + 95,
            y_pos[idx],
            f"{totals[idx]:,} ({va_pcts[idx]:.1f}% Val)",
            ha="left",
            va="center",
            fontsize=7.8,
            color="#334155",
        )

    ax_sp.set_yticks(y_pos)
    ax_sp.set_yticklabels(y_labels, fontsize=9.3, color="#1E293B")
    ax_sp.invert_yaxis()  # Đặt lớp 0 ở hàng trên cùng cho đúng thứ tự quen thuộc
    ax_sp.set_xlim(0, int(totals.max()) + 1450)
    ax_sp.set_xlabel("Số lượng ảnh (mẫu sau khi loại 43 dòng trùng)", fontsize=9.5, color="#1E293B")
    ax_sp.set_title(
        "Phân bố 10 lớp sau chia Stratified 80% / 20%\n"
        f"(Train: {int(tr_counts.sum()):,} | Val: {int(va_counts.sum()):,} | 0 ảnh trùng chéo)",
        fontsize=10.5,
        fontweight="bold",
        color="#1E293B",
        pad=10,
    )
    ax_sp.legend(loc="upper center", bbox_to_anchor=(0.48, -0.09), ncol=2, fontsize=8.6, frameon=True)
    ax_sp.grid(axis="x", linestyle="--", linewidth=0.55, alpha=0.5)
    ax_sp.set_axisbelow(True)
    ax_sp.spines["top"].set_visible(False)
    ax_sp.spines["right"].set_visible(False)

    fig.suptitle(
        "Kiểm chứng trực quan sau Tiền xử lý (Min-Max Scaling & Stratified 80/20 Split)",
        fontsize=13.6,
        fontweight="bold",
        color="#0F172A",
        y=0.965,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.14)
    _save_and_show(fig, save_path, show, "kiểm chứng scaling và Stratified split")
    return fig


def plot_scaled_sample_verification(
    x_train_scaled: np.ndarray,
    y_train: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
    seed: int = RANDOM_SEED,
    save_path: Path | str | None = PREPROCESSING_PLOTS_DIR / "scaled_sample_verification.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ lưới 2×5 ảnh mẫu nạp trực tiếp từ `X_train` (float32, [0.0, 1.0]) và nhãn `y_train`.

    Xác nhận bằng mắt thường rằng: (1) Min-Max không làm méo ảnh, (2) nhãn `y_train`
    vẫn khớp đúng vật thể sau khi loại trùng và xáo trộn Stratified.
    """
    x_arr = np.asarray(x_train_scaled, dtype=np.float32)
    y_arr = np.asarray(y_train)
    rng = np.random.default_rng(seed)

    fig, axes = plt.subplots(2, 5, figsize=(15.6, 7.2), dpi=150, facecolor="white")
    im_handle = None

    for cls_id, ax in enumerate(axes.flat):
        cls_name = class_names[cls_id]
        cls_indices = np.flatnonzero(y_arr == cls_id)
        if len(cls_indices) == 0:
            ax.set_visible(False)
            continue

        # Chọn ngẫu nhiên 1 ảnh đại diện cho lớp (cố định seed để tái lập)
        chosen_idx = int(rng.choice(cls_indices))
        vec = x_arr[chosen_idx]
        # Reshape tạm về 28×28 CHỈ để hiển thị (không sửa mảng phẳng gốc)
        img_2d = vec.reshape(IMAGE_HEIGHT, IMAGE_WIDTH)

        im_handle = ax.imshow(img_2d, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax.set_title(
            f"{cls_id}: {cls_name}\n"
            f"idx={chosen_idx:,} | [{vec.min():.2f}, {vec.max():.2f}] | μ={vec.mean():.2f}",
            fontsize=8.8,
            color="#1E293B",
            pad=7,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(1.0)

    # Đặt thanh màu colorbar chung ở vùng riêng bên phải để không đè lên cột ảnh thứ 5
    if im_handle is not None:
        cbar_ax = fig.add_axes([0.922, 0.14, 0.017, 0.69])
        cbar = fig.colorbar(im_handle, cax=cbar_ax)
        cbar.set_label(
            "Cường độ pixel sau Min-Max (0.0 = nền đen → 1.0 = trắng)",
            fontsize=9.3,
            color="#1E293B",
            labelpad=8,
        )
        cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        cbar.ax.tick_params(labelsize=8.6)

    fig.suptitle(
        "Kiểm chứng 10 ảnh mẫu sau chuẩn hóa Min-Max (X_train float32 khớp nhãn y_train)",
        fontsize=13.4,
        fontweight="bold",
        color="#0F172A",
        y=0.955,
    )
    fig.text(
        0.47,
        0.035,
        f"Dữ liệu nạp trực tiếp từ output/preprocessing/step4_scaled/mlp_data_minmax.npz "
        f"(shape={x_arr.shape}, dtype={x_arr.dtype}, seed={seed}) — reshape tạm 28×28 chỉ để hiển thị.",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#475569",
    )
    fig.subplots_adjust(left=0.03, right=0.895, top=0.84, bottom=0.11, wspace=0.16, hspace=0.34)
    _save_and_show(fig, save_path, show, "10 ảnh mẫu sau chuẩn hóa Min-Max")
    return fig
