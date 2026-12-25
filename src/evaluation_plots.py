"""Module trực quan hóa kết quả đánh giá cuối cùng trên tập Test (Bước 7).

Tách riêng khỏi `src/evaluation.py` để giữ module đánh giá không phụ thuộc matplotlib.
Xuất `3` biểu đồ chính vào `output/evaluation/plots/`:
1. `step7_test_confusion_and_f1.png`: Horizontal Lollipop (Top `10` cặp nhầm lẫn) + Dumbbell (`Val → Test F1`).
2. `step7_predicted_vs_actual_gallery.png`: Lưới ảnh `Predicted vs Actual` (`10` đúng + `10` sai).
3. `step7_high_loss_errors_gallery.png`: Top `20` mẫu đoán sai có Cross-Entropy Loss cao nhất.
"""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại
from __future__ import annotations

from pathlib import Path  # Quản lý đường dẫn xuất hình
from typing import Any  # Kiểu gợi ý cho dictionary kết quả từ `evaluate_on_test`

import matplotlib.pyplot as plt  # Thư viện vẽ biểu đồ chính
import numpy as np  # Xử lý mảng số cho ma trận nhầm lẫn và ảnh 28×28

# Nhập hằng số cấu hình dùng chung
from src.config import (
    CLASS_NAMES,
    EVALUATION_OUTPUT_DIR,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    RANDOM_SEED,
)

# Thư mục lưu các biểu đồ của Bước 7
EVALUATION_PLOTS_DIR: Path = EVALUATION_OUTPUT_DIR / "plots"


def _save_and_show(
    fig: plt.Figure,
    save_path: Path | str | None,
    show: bool,
    label: str,
) -> None:
    """Hàm nội bộ: lưu hình PNG rõ nét và hiển thị khi chạy trong notebook."""
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, facecolor="white")
        print(f"Đã lưu biểu đồ {label}: {out_path}")
    if show:
        plt.show()


def _style_image_tile_border(ax: plt.Axes, color: str, linewidth: float = 2.0) -> None:
    """Tô viền màu quanh ô ảnh để phân biệt nhanh nhóm đoán đúng (xanh) / đoán sai (đỏ)."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(color)
        spine.set_linewidth(linewidth)


def plot_test_confusion_and_f1(
    eval_result: dict[str, Any],
    save_path: Path | str | None = EVALUATION_PLOTS_DIR / "step7_test_confusion_and_f1.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ `1×2` chẩn đoán tập Test:
    - Trái: **Horizontal Lollipop Chart** cho Top `10` cặp nhầm lẫn lớn nhất (`True → Pred`).
    - Phải: **Dumbbell Chart** so sánh `Validation F1 → Test F1` của `10` lớp.
    """
    top_pairs_df = eval_result["top_confused_pairs_df"].head(10).reset_index(drop=True)
    per_class_df = eval_result["per_class_df"]
    summary = eval_result["summary"]
    model_name = summary["model_name"]
    short_labels = [f"{i}: {name}" for i, name in enumerate(CLASS_NAMES)]

    # Nhóm 4 lớp áo dễ nhầm lẫn đã phát hiện từ EDA (T-shirt/top, Pullover, Coat, Shirt)
    top_wear_cluster = {0, 2, 4, 6}

    fig, (ax_err, ax_f1) = plt.subplots(
        1,
        2,
        figsize=(17.2, 7.2),
        dpi=150,
        facecolor="white",
        gridspec_kw={"width_ratios": [1.08, 1.0]},
    )

    # --- Ô trái: Horizontal Lollipop Chart — Top 10 cặp nhầm lẫn lớn nhất ---
    n_pairs = len(top_pairs_df)
    y_pairs = np.arange(n_pairs)
    pair_labels = [
        f"{row['true_name']} → {row['pred_name']}"
        for _, row in top_pairs_df.iterrows()
    ]
    pair_counts = top_pairs_df["count"].to_numpy(dtype=np.float64)
    pair_pcts = top_pairs_df["row_pct"].to_numpy(dtype=np.float64)
    is_top_wear = [
        (int(row["true_label"]) in top_wear_cluster and int(row["pred_label"]) in top_wear_cluster)
        for _, row in top_pairs_df.iterrows()
    ]

    used_top_wear_legend = False
    used_other_legend = False
    for i in range(n_pairs):
        color = "#DC2626" if is_top_wear[i] else "#D97706"
        label = None
        if is_top_wear[i] and not used_top_wear_legend:
            label = "Cụm áo dễ nhầm (T-shirt / Pullover / Coat / Shirt)"
            used_top_wear_legend = True
        elif (not is_top_wear[i]) and not used_other_legend:
            label = "Nhóm khác (giày dép / váy)"
            used_other_legend = True

        # Thân kẹo ngang từ 0 tới số mẫu nhầm
        ax_err.hlines(
            y=y_pairs[i],
            xmin=0.0,
            xmax=pair_counts[i],
            color=color,
            linewidth=2.8,
            alpha=0.85,
            zorder=2,
        )
        # Đầu chấm tròn ở giá trị số mẫu nhầm
        ax_err.scatter(
            [pair_counts[i]],
            [y_pairs[i]],
            color=color,
            s=120,
            edgecolor="white",
            linewidth=0.9,
            zorder=3,
            label=label,
        )
        # Nhãn số lượng + % trên tổng mẫu thật của lớp gốc (support = 1,000)
        ax_err.text(
            pair_counts[i] + 3.5,
            y_pairs[i],
            f"{int(pair_counts[i])} ({pair_pcts[i]:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#0F172A",
            fontweight="bold" if i == 0 else "normal",
        )

    max_count = float(pair_counts.max()) if n_pairs > 0 else 10.0
    ax_err.set_yticks(y_pairs)
    ax_err.set_yticklabels(pair_labels, fontsize=9.2)
    ax_err.invert_yaxis()  # Đặt cặp nhầm nhiều nhất lên trên cùng
    ax_err.set_xlim(0.0, max_count * 1.32)
    ax_err.set_xlabel("Số ảnh nhầm lẫn trên Test (% theo lớp thật)", fontsize=10.2, labelpad=6)
    ax_err.set_title(
        f"Top {n_pairs} cặp nhầm lẫn lớn nhất (tổng sai: {summary['num_errors']:,}/10,000)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_err.grid(axis="x", linestyle="--", alpha=0.45)
    ax_err.set_axisbelow(True)
    ax_err.spines["top"].set_visible(False)
    ax_err.spines["right"].set_visible(False)
    ax_err.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white")

    # --- Ô phải: Dumbbell Chart — So sánh F1 từng lớp từ Validation sang Test ---
    y_pos = np.arange(len(CLASS_NAMES))
    val_f1_pct = per_class_df["val_f1"].to_numpy(dtype=np.float64) * 100.0
    test_f1_pct = per_class_df["f1"].to_numpy(dtype=np.float64) * 100.0
    deltas = test_f1_pct - val_f1_pct

    used_up_legend = False
    used_down_legend = False
    for i in range(len(CLASS_NAMES)):
        delta = float(deltas[i])
        seg_label = None
        if delta >= 0.05:
            seg_color = "#16A34A"
            if not used_up_legend:
                seg_label = "Tăng trên Test (Δ ≥ +0.05%)"
                used_up_legend = True
        elif delta <= -0.05:
            seg_color = "#DC2626"
            if not used_down_legend:
                seg_label = "Giảm trên Test (Δ ≤ −0.05%)"
                used_down_legend = True
        else:
            seg_color = "#64748B"

        # Đoạn thẳng nối giữa Val F1 và Test F1 của từng lớp
        ax_f1.plot(
            [val_f1_pct[i], test_f1_pct[i]],
            [y_pos[i], y_pos[i]],
            color=seg_color,
            linewidth=3.0,
            solid_capstyle="round",
            zorder=2,
            label=seg_label,
        )

    # Vẽ chấm Val F1 (xám) và Test F1 (xanh dương) nổi bật trên đoạn nối
    ax_f1.scatter(
        val_f1_pct,
        y_pos,
        color="#64748B",
        s=80,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        label="Validation F1 (%)",
    )
    ax_f1.scatter(
        test_f1_pct,
        y_pos,
        color="#2563EB",
        s=96,
        edgecolor="white",
        linewidth=0.9,
        zorder=4,
        label="Test F1 (%)",
    )

    # Gắn nhãn Test F1 và chênh lệch Δ = Test − Val ở phía phải mỗi cặp chấm
    for i in range(len(CLASS_NAMES)):
        delta = float(deltas[i])
        right_edge = max(val_f1_pct[i], test_f1_pct[i])
        if delta >= 0.05:
            txt_color = "#15803D"
        elif delta <= -0.05:
            txt_color = "#B91C1C"
        else:
            txt_color = "#475569"
        ax_f1.text(
            right_edge + 0.7,
            y_pos[i],
            f"{test_f1_pct[i]:.1f}% ({delta:+.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
            color=txt_color,
            fontweight="bold" if i in (4, 6) else "normal",
        )

    ax_f1.set_yticks(y_pos)
    ax_f1.set_yticklabels(short_labels, fontsize=9.2)
    ax_f1.invert_yaxis()  # Đặt lớp 0 ở trên cùng
    ax_f1.set_xlim(68.0, 108.5)
    ax_f1.set_xlabel("F1-score (%) — Δ = Test − Val", fontsize=10.2, labelpad=6)
    ax_f1.set_title(
        f"Dumbbell F1 từng lớp: Val → Test (Macro-F1={summary['test_macro_f1'] * 100:.2f}%)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax_f1.grid(axis="x", linestyle="--", alpha=0.45)
    ax_f1.set_axisbelow(True)
    ax_f1.spines["top"].set_visible(False)
    ax_f1.spines["right"].set_visible(False)
    ax_f1.legend(loc="lower left", fontsize=8.4, frameon=True, facecolor="white")

    fig.suptitle(
        f"Bước 7 — Phân tích lỗi & Tổng quát hóa trên tập Test: {model_name} "
        f"(Acc={summary['test_acc'] * 100:.2f}%, Loss={summary['test_loss']:.4f})",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.135, right=0.98, bottom=0.11, top=0.86, wspace=0.28)
    _save_and_show(fig, save_path, show, "Test Error Lollipop & F1 Dumbbell")
    return fig


def plot_predicted_vs_actual_gallery(
    eval_result: dict[str, Any],
    n_correct: int = 10,
    n_incorrect: int = 10,
    seed: int = RANDOM_SEED,
    save_path: Path | str | None = EVALUATION_PLOTS_DIR / "step7_predicted_vs_actual_gallery.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ lưới `4×5` trực quan hóa ảnh `Predicted vs Actual`:
    - `2` hàng trên (`10` ảnh): dự đoán **ĐÚNG** (đại diện `1` ảnh cho mỗi lớp `0..9`).
    - `2` hàng dưới (`10` ảnh): dự đoán **SAI** (ưu tiên phủ đa dạng các lớp nhầm lẫn).
    """
    x_raw = np.asarray(eval_result["x_test_raw"], dtype=np.uint8)
    y_true = np.asarray(eval_result["y_test"], dtype=np.int64)
    y_pred = np.asarray(eval_result["y_pred"], dtype=np.int64)
    probs = np.asarray(eval_result["probs"], dtype=np.float64)
    model_name = eval_result["summary"]["model_name"]

    rng = np.random.default_rng(seed)

    # Chọn 10 ảnh đoán ĐÚNG: ưu tiên 1 ảnh mỗi lớp từ 0 -> 9
    correct_selected: list[int] = []
    for cls_id in range(len(CLASS_NAMES)):
        candidates = np.flatnonzero((y_true == cls_id) & (y_pred == cls_id))
        if candidates.size > 0:
            correct_selected.append(int(rng.choice(candidates)))
    if len(correct_selected) < n_correct:
        extra = np.setdiff1d(np.flatnonzero(y_true == y_pred), correct_selected)
        if extra.size > 0:
            take = min(n_correct - len(correct_selected), int(extra.size))
            correct_selected.extend([int(i) for i in rng.choice(extra, size=take, replace=False)])
    correct_selected = correct_selected[:n_correct]

    # Chọn 10 ảnh đoán SAI: lấy đa dạng từ các lớp bị nhầm nhiều nhất trước
    incorrect_selected: list[int] = []
    error_counts_by_class = [
        (int(np.sum((y_true == c) & (y_pred != c))), c) for c in range(len(CLASS_NAMES))
    ]
    error_counts_by_class.sort(reverse=True)
    for _, cls_id in error_counts_by_class:
        if len(incorrect_selected) >= n_incorrect:
            break
        candidates = np.flatnonzero((y_true == cls_id) & (y_pred != cls_id))
        if candidates.size > 0:
            incorrect_selected.append(int(rng.choice(candidates)))
    if len(incorrect_selected) < n_incorrect:
        extra_err = np.setdiff1d(np.flatnonzero(y_true != y_pred), incorrect_selected)
        if extra_err.size > 0:
            take = min(n_incorrect - len(incorrect_selected), int(extra_err.size))
            incorrect_selected.extend([int(i) for i in rng.choice(extra_err, size=take, replace=False)])
    incorrect_selected = incorrect_selected[:n_incorrect]

    fig, axes = plt.subplots(4, 5, figsize=(16.0, 12.8), dpi=150, facecolor="white")

    # Vẽ 2 hàng trên: nhóm đoán ĐÚNG
    for slot in range(10):
        ax = axes[slot // 5, slot % 5]
        if slot >= len(correct_selected):
            ax.axis("off")
            continue
        idx = correct_selected[slot]
        img = x_raw[idx].reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
        t_lbl = int(y_true[idx])
        p_lbl = int(y_pred[idx])
        conf = float(probs[idx, p_lbl]) * 100.0

        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        _style_image_tile_border(ax, "#16A34A", linewidth=2.2)
        ax.set_title(
            f"idx={idx} | True: {CLASS_NAMES[t_lbl]}\nPred: {CLASS_NAMES[p_lbl]} ({conf:.1f}%)",
            fontsize=8.7,
            color="#15803D",
            fontweight="bold",
            pad=5,
        )

    # Vẽ 2 hàng dưới: nhóm đoán SAI
    for slot in range(10):
        ax = axes[2 + slot // 5, slot % 5]
        if slot >= len(incorrect_selected):
            ax.axis("off")
            continue
        idx = incorrect_selected[slot]
        img = x_raw[idx].reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
        t_lbl = int(y_true[idx])
        p_lbl = int(y_pred[idx])
        conf = float(probs[idx, p_lbl]) * 100.0

        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        _style_image_tile_border(ax, "#DC2626", linewidth=2.2)
        ax.set_title(
            f"idx={idx} | T: {CLASS_NAMES[t_lbl]}\nP: {CLASS_NAMES[p_lbl]} ({conf:.1f}%)",
            fontsize=8.7,
            color="#B91C1C",
            fontweight="bold",
            pad=5,
        )

    # Nhãn phân tách rõ 2 nhóm Đúng / Sai
    fig.text(
        0.5,
        0.922,
        "10 mẫu DỰ ĐOÁN ĐÚNG (đại diện đủ 10 lớp 0–9)",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#15803D",
    )
    fig.text(
        0.5,
        0.472,
        "10 mẫu DỰ ĐOÁN SAI (lấy đa dạng từ các lớp có nhiều lỗi nhất)",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#B91C1C",
    )

    fig.suptitle(
        f"Bước 7 — Trực quan Predicted vs Actual trên tập Test ({model_name}, seed={seed})",
        fontsize=13.8,
        fontweight="bold",
        y=0.968,
    )
    fig.subplots_adjust(left=0.03, right=0.97, top=0.875, bottom=0.03, wspace=0.18, hspace=0.44)
    _save_and_show(fig, save_path, show, "Predicted vs Actual Gallery")
    return fig


def plot_high_loss_errors_gallery(
    eval_result: dict[str, Any],
    top_n: int = 20,
    save_path: Path | str | None = EVALUATION_PLOTS_DIR / "step7_high_loss_errors_gallery.png",
    show: bool = True,
) -> plt.Figure:
    """Vẽ lưới `4×5` hiển thị Top `20` mẫu đoán sai có Cross-Entropy Loss cao nhất trên tập Test."""
    errors_df = eval_result["high_loss_errors_df"].head(int(top_n))
    x_raw = np.asarray(eval_result["x_test_raw"], dtype=np.uint8)
    summary = eval_result["summary"]
    model_name = summary["model_name"]

    n_rows, n_cols = 4, 5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16.8, 14.2), dpi=150, facecolor="white")
    flat_axes = axes.ravel()

    for slot, ax in enumerate(flat_axes):
        if slot >= len(errors_df):
            ax.axis("off")
            continue

        row = errors_df.iloc[slot]
        idx = int(row["test_idx"])
        img = x_raw[idx].reshape(IMAGE_HEIGHT, IMAGE_WIDTH)
        pred_pct = float(row["pred_prob"]) * 100.0
        true_pct = float(row["true_prob"]) * 100.0
        cov_pct = float(row["coverage_pct"])
        loss_val = float(row["loss"])

        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        # Đánh dấu viền đỏ đậm cho các ca sai nhưng tự tin >= 90%
        border_color = "#991B1B" if pred_pct >= 90.0 else "#DC2626"
        _style_image_tile_border(ax, border_color, linewidth=2.2 if pred_pct >= 90.0 else 1.5)
        ax.set_title(
            f"#{int(row['rank'])} | idx={idx} | Loss={loss_val:.2f}\n"
            f"T: {row['true_name']} → P: {row['pred_name']}\n"
            f"P(pred)={pred_pct:.1f}% | P(true)={true_pct:.2f}% | Cov={cov_pct:.0f}%",
            fontsize=8.0,
            color="#0F172A",
            pad=5,
        )

    fig.suptitle(
        f"Bước 7 — Top {len(errors_df)} ca lỗi High-Loss trên tập Test ({model_name})\n"
        f"Sai nhưng tự tin ≥ 90%: {summary['high_conf_errors_ge_90']}/{summary['num_errors']} "
        f"({summary['high_conf_errors_ge_90_pct']:.1f}% tổng số ca sai) — "
        f"nghi ngờ nhãn nhiễu hoặc mẫu khó ngoại lai",
        fontsize=13.0,
        fontweight="bold",
        y=0.972,
    )
    fig.subplots_adjust(left=0.025, right=0.975, top=0.885, bottom=0.025, wspace=0.18, hspace=0.46)
    _save_and_show(fig, save_path, show, "High-Loss Errors Gallery")
    return fig
