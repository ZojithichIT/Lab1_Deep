"""Module trực quan hóa kết quả huấn luyện (Bước 5 & Bước 6).

Tách riêng khỏi `src/trainer.py` để giữ module huấn luyện không phụ thuộc matplotlib.
Xuất 2 biểu đồ chính vào `output/training/plots/`:
1. `step5_learning_curves.png`: Loss và Accuracy (Train vs Val) theo epoch của Baseline vs MLP v1.
2. `step5_baseline_vs_mlp_diagnostics.png`: So sánh F1-score 10 lớp + Confusion Matrix 10×10 của MLP v1.
"""

# Cho phép dùng cú pháp ghi chú kiểu dữ liệu hiện đại
from __future__ import annotations

from pathlib import Path  # Quản lý đường dẫn xuất hình
from typing import Any  # Kiểu gợi ý cho dictionary kết quả từ `train_model`

import matplotlib.pyplot as plt  # Thư viện vẽ biểu đồ chính
import numpy as np  # Xử lý mảng số cho cột nhóm và ma trận nhầm lẫn
import pandas as pd  # Nhận bảng so sánh & lịch sử huấn luyện

# Nhập hằng số cấu hình dùng chung
from src.config import CLASS_NAMES, OPTIMIZATION_OUTPUT_DIR, TRAINING_OUTPUT_DIR

# Thư mục lưu các biểu đồ của bước huấn luyện và tối ưu hóa
TRAINING_PLOTS_DIR: Path = TRAINING_OUTPUT_DIR / "plots"
OPTIMIZATION_PLOTS_DIR: Path = OPTIMIZATION_OUTPUT_DIR / "plots"

# Bảng màu phân biệt rõ từng mô hình
_MODEL_COLORS: tuple[str, ...] = ("#64748B", "#2563EB", "#DC2626", "#10B981")


def _save_and_show(
    fig: plt.Figure,
    save_path: Path | str | None,
    show: bool,
    label: str,
) -> None:
    """Hàm nội bộ: lưu hình PNG và hiển thị khi chạy trong notebook."""
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, facecolor="white")
        print(f"Đã lưu biểu đồ {label}: {out_path}")
    if show:
        plt.show()


def plot_training_curves(
    results: list[dict[str, Any]],
    title: str = "Đường cong huấn luyện: Baseline Softmax vs MLP v1 (Train & Validation)",
    save_path: Path | str | None = TRAINING_PLOTS_DIR / "step5_learning_curves.png",
    show: bool = True,
) -> plt.Figure:
    """Vẽ 2 biểu đồ song song (Cross-Entropy Loss & Accuracy) theo epoch kèm mốc `best_epoch`."""
    fig, (ax_loss, ax_acc) = plt.subplots(
        1,
        2,
        figsize=(15.8, 6.4),
        dpi=150,
        facecolor="white",
    )

    max_epoch = 1
    for i, res in enumerate(results):
        color = _MODEL_COLORS[i % len(_MODEL_COLORS)]
        hist = res["history_df"]
        epochs = hist["epoch"].to_numpy()
        max_epoch = max(max_epoch, int(epochs.max()))
        name = res["model_name"]
        best_ep = int(res["best_epoch"])
        best_row = hist.loc[hist["epoch"] == best_ep].iloc[0]

        # Trái: Cross-Entropy Loss (Train nét đứt nhạt, Val nét liền đậm)
        ax_loss.plot(
            epochs,
            hist["train_loss"],
            color=color,
            linestyle="--",
            linewidth=1.5,
            alpha=0.65,
            label=f"{name} — Train",
        )
        ax_loss.plot(
            epochs,
            hist["val_loss"],
            color=color,
            linestyle="-",
            linewidth=2.1,
            label=f"{name} — Val",
        )
        ax_loss.scatter(
            [best_ep],
            [float(best_row["val_loss"])],
            color=color,
            marker="*",
            s=130,
            edgecolor="white",
            linewidth=0.7,
            zorder=6,
        )

        # Phải: Accuracy (%) (Train nét đứt nhạt, Val nét liền đậm)
        ax_acc.plot(
            epochs,
            hist["train_acc"] * 100.0,
            color=color,
            linestyle="--",
            linewidth=1.5,
            alpha=0.65,
            label=f"{name} — Train",
        )
        ax_acc.plot(
            epochs,
            hist["val_acc"] * 100.0,
            color=color,
            linestyle="-",
            linewidth=2.1,
            label=f"{name} — Val (best={res['val_acc'] * 100:.2f}% @ep{best_ep})",
        )
        ax_acc.scatter(
            [best_ep],
            [float(best_row["val_acc"]) * 100.0],
            color=color,
            marker="*",
            s=130,
            edgecolor="white",
            linewidth=0.7,
            zorder=6,
        )

    xticks = [1] + list(range(5, max_epoch + 1, 5))
    if max_epoch not in xticks:
        xticks.append(max_epoch)
    xticks = sorted(set(xticks))

    ax_loss.set_title("Cross-Entropy Loss theo Epoch (thấp hơn = tốt hơn)", fontsize=10.8, fontweight="bold", pad=9)
    ax_loss.set_xlabel("Epoch", fontsize=9.8)
    ax_loss.set_ylabel("Loss", fontsize=9.8)
    ax_loss.set_xticks(xticks)
    ax_loss.set_xlim(0.7, max_epoch + 0.5)
    ax_loss.grid(True, linestyle="--", linewidth=0.55, alpha=0.5)
    ax_loss.legend(loc="upper right", fontsize=8.3, frameon=True)
    ax_loss.spines["top"].set_visible(False)
    ax_loss.spines["right"].set_visible(False)

    ax_acc.set_title("Accuracy theo Epoch (cao hơn = tốt hơn | ★ = best_epoch)", fontsize=10.8, fontweight="bold", pad=9)
    ax_acc.set_xlabel("Epoch", fontsize=9.8)
    ax_acc.set_ylabel("Accuracy (%)", fontsize=9.8)
    ax_acc.set_xticks(xticks)
    ax_acc.set_xlim(0.7, max_epoch + 0.5)
    ax_acc.grid(True, linestyle="--", linewidth=0.55, alpha=0.5)
    ax_acc.legend(loc="lower right", fontsize=8.3, frameon=True)
    ax_acc.spines["top"].set_visible(False)
    ax_acc.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=13.2, fontweight="bold", color="#0F172A", y=0.96)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.12, wspace=0.20)
    _save_and_show(fig, save_path, show, "đường cong huấn luyện")
    return fig


def plot_baseline_vs_mlp_diagnostics(
    baseline_res: dict[str, Any],
    mlp_res: dict[str, Any],
    class_names: tuple[str, ...] = CLASS_NAMES,
    save_path: Path | str | None = TRAINING_PLOTS_DIR / "step5_baseline_vs_mlp_diagnostics.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ chẩn đoán chi tiết trên Validation:
    - Trái: So sánh F1-score 10 lớp giữa Baseline Softmax và MLP v1 kèm chênh lệch ΔF1.
    - Phải: Confusion Matrix 10×10 (chuẩn hóa % theo hàng) của MLP v1.
    """
    base_df = baseline_res["val_metrics"]["per_class_df"].sort_values("label").reset_index(drop=True)
    mlp_df = mlp_res["val_metrics"]["per_class_df"].sort_values("label").reset_index(drop=True)
    cm = mlp_res["val_metrics"]["confusion_matrix"]

    # Chuẩn hóa theo hàng để mỗi hàng cộng lại = 100% (Recall từng lớp nằm trên đường chéo)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = cm / row_sums * 100.0

    fig, (ax_f1, ax_cm) = plt.subplots(
        1,
        2,
        figsize=(17.0, 7.6),
        dpi=150,
        facecolor="white",
        gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.30},
    )

    # --- Panel trái: Biểu đồ cột ngang nhóm so sánh F1-score 10 lớp ---
    y_pos = np.arange(len(class_names))
    bar_h = 0.37
    base_f1 = base_df["f1"].to_numpy() * 100.0
    mlp_f1 = mlp_df["f1"].to_numpy() * 100.0
    deltas = mlp_f1 - base_f1

    ax_f1.barh(
        y_pos - bar_h / 2,
        base_f1,
        height=bar_h,
        color="#94A3B8",
        edgecolor="white",
        linewidth=0.5,
        label=f"{baseline_res['model_name']} (Macro-F1: {baseline_res['val_macro_f1'] * 100:.2f}%)",
    )
    ax_f1.barh(
        y_pos + bar_h / 2,
        mlp_f1,
        height=bar_h,
        color="#2563EB",
        edgecolor="white",
        linewidth=0.5,
        label=f"{mlp_res['model_name']} (Macro-F1: {mlp_res['val_macro_f1'] * 100:.2f}%)",
    )

    for idx in range(len(class_names)):
        max_x = max(float(base_f1[idx]), float(mlp_f1[idx]))
        delta = float(deltas[idx])
        delta_color = "#15803D" if delta >= 0 else "#B91C1C"
        ax_f1.text(
            max_x + 1.0,
            y_pos[idx],
            f"{mlp_f1[idx]:.1f}% ({delta:+.1f}%)",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color=delta_color,
        )

    ax_f1.set_yticks(y_pos)
    ax_f1.set_yticklabels([f"{i}: {name}" for i, name in enumerate(class_names)], fontsize=9.1)
    ax_f1.invert_yaxis()
    ax_f1.set_xlim(0, 118)
    ax_f1.set_xlabel("F1-score trên tập Validation (%)", fontsize=9.6)
    ax_f1.set_title(
        "So sánh F1-score từng lớp (kèm mức tăng ΔF1)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_f1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.10), ncol=1, fontsize=8.3, frameon=True)
    ax_f1.grid(axis="x", linestyle="--", linewidth=0.55, alpha=0.5)
    ax_f1.set_axisbelow(True)
    ax_f1.spines["top"].set_visible(False)
    ax_f1.spines["right"].set_visible(False)

    # --- Panel phải: Confusion Matrix 10×10 của MLP v1 ---
    im = ax_cm.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0)
    short_labels = [f"{i}:{name.split('/')[0]}" for i, name in enumerate(class_names)]
    ax_cm.set_xticks(range(len(class_names)))
    ax_cm.set_xticklabels(short_labels, rotation=36, ha="right", fontsize=8.1)
    ax_cm.set_yticks(range(len(class_names)))
    ax_cm.set_yticklabels([f"{i}: {name}" for i, name in enumerate(class_names)], fontsize=8.4)
    ax_cm.set_xlabel("Nhãn dự đoán (Predicted)", fontsize=9.6, labelpad=6)
    ax_cm.set_ylabel("Nhãn thật (True)", fontsize=9.6)
    ax_cm.set_title(
        f"Confusion Matrix — {mlp_res['model_name']} "
        f"(Val Acc: {mlp_res['val_acc'] * 100:.2f}%)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )

    for r in range(len(class_names)):
        for c in range(len(class_names)):
            val_pct = float(cm_pct[r, c])
            cnt = int(cm[r, c])
            if cnt == 0:
                continue
            txt_color = "white" if val_pct >= 50.0 else "#0F172A"
            if r == c:
                label_txt = f"{val_pct:.1f}%\n({cnt})"
                font_w = "bold"
                font_s = 7.0
            elif val_pct >= 1.5:
                label_txt = f"{val_pct:.1f}%\n({cnt})"
                font_w = "normal"
                font_s = 6.6
            else:
                label_txt = str(cnt)
                font_w = "normal"
                font_s = 6.4
                txt_color = "#475569"
            ax_cm.text(
                c,
                r,
                label_txt,
                ha="center",
                va="center",
                color=txt_color,
                fontsize=font_s,
                fontweight=font_w,
            )

    cbar = fig.colorbar(im, ax=ax_cm, fraction=0.044, pad=0.03)
    cbar.set_label("Tỷ lệ theo nhãn thật (%)", fontsize=9.0)
    cbar.ax.tick_params(labelsize=8.2)

    fig.suptitle(
        "Chẩn đoán chi tiết trên Validation: Baseline Softmax vs MLP v1 (chưa Regularization)",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        y=0.965,
    )
    fig.subplots_adjust(left=0.09, right=0.96, top=0.86, bottom=0.17)
    _save_and_show(fig, save_path, show, "chẩn đoán F1 & Confusion Matrix")
    return fig


def plot_step6_l2_comparison(
    comparison_df: pd.DataFrame,
    save_path: Path | str | None = OPTIMIZATION_PLOTS_DIR / "step6_l2_comparison.png",
    show: bool = True,
) -> plt.Figure:
    """
    Vẽ lưới 2×2 so sánh toàn diện 4 mô hình (mlp_v1_plain + 3 mức L2 thuần):
    (1) Train vs Val Accuracy, (2) Overfit Gap & Val Loss, (3) Macro-F1 & Shirt F1, (4) Weight L2 Norm.
    """
    df = comparison_df.copy().reset_index(drop=True)
    x = np.arange(len(df))
    labels = [
        "Plain\n(λ₂=0)" if float(row["l2_lambda"]) == 0.0 else f"L2\n(λ₂={row['l2_lambda']:.0e})".replace("e-0", "e-")
        for _, row in df.iterrows()
    ]
    best_idx = int(df["val_acc_pct"].idxmax())

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8), dpi=150, facecolor="white")
    (ax_acc, ax_gap), (ax_f1, ax_norm) = axes

    # --- 1. Trái trên: Train Acc vs Val Acc ---
    w = 0.35
    b_tr = ax_acc.bar(x - w / 2, df["train_acc_pct"], width=w, color="#94A3B8", edgecolor="white", label="Train Acc (%)")
    val_colors = ["#15803D" if i == best_idx else "#2563EB" for i in range(len(df))]
    b_va = ax_acc.bar(x + w / 2, df["val_acc_pct"], width=w, color=val_colors, edgecolor="white", label="Val Acc (%) — xanh lá = cao nhất")
    for bars in (b_tr, b_va):
        for bar in bars:
            h = float(bar.get_height())
            ax_acc.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1E293B")
    ax_acc.set_title("Train vs Validation Accuracy (cao hơn = tốt hơn)", fontsize=10.6, fontweight="bold", pad=9)
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(labels, fontsize=9.0)
    ax_acc.set_ylabel("Accuracy (%)", fontsize=9.4)
    min_acc = float(min(df["train_acc_pct"].min(), df["val_acc_pct"].min()))
    max_acc = float(max(df["train_acc_pct"].max(), df["val_acc_pct"].max()))
    ax_acc.set_ylim(max(0.0, min_acc - 2.0), max_acc + 1.6)
    ax_acc.legend(loc="upper right", fontsize=8.1, frameon=True)
    ax_acc.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.5)
    ax_acc.set_axisbelow(True)
    ax_acc.spines["top"].set_visible(False)
    ax_acc.spines["right"].set_visible(False)

    # --- 2. Phải trên: Overfit Gap (cột) + Val Loss (đường trục phụ) ---
    bars_gap = ax_gap.bar(x, df["overfit_gap_pct"], width=0.46, color="#F59E0B", alpha=0.88, edgecolor="white", label="Overfit Gap: Train − Val (%)")
    for bar in bars_gap:
        h = float(bar.get_height())
        # Đặt nhãn ở gần chân cột để không bao giờ va chạm với đường Val Loss màu đỏ phía trên
        ax_gap.text(bar.get_x() + bar.get_width() / 2, 0.16, f"{h:+.2f}%", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#78350F")
    ax_gap.set_title("Overfit Gap & Val Cross-Entropy Loss (thấp hơn = tốt hơn)", fontsize=10.6, fontweight="bold", pad=9)
    ax_gap.set_xticks(x)
    ax_gap.set_xticklabels(labels, fontsize=9.0)
    ax_gap.set_ylabel("Overfit Gap (%)", fontsize=9.4, color="#92400E")
    ax_gap.set_ylim(0.0, max(float(df["overfit_gap_pct"].max()), 0.5) * 1.32)
    ax_gap.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45)
    ax_gap.set_axisbelow(True)
    ax_gap.spines["top"].set_visible(False)

    ax_loss = ax_gap.twinx()
    ax_loss.plot(x, df["val_loss"], color="#DC2626", marker="o", linewidth=2.1, markersize=7, label="Val Loss (Cross-Entropy thuần)")
    for xi, lv in zip(x, df["val_loss"]):
        ax_loss.text(xi, float(lv) + 0.0045, f"{lv:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#B91C1C")
    ax_loss.set_ylabel("Val Loss", fontsize=9.4, color="#B91C1C")
    loss_span = max(float(df["val_loss"].max() - df["val_loss"].min()), 0.02)
    ax_loss.set_ylim(float(df["val_loss"].min()) - loss_span * 0.45, float(df["val_loss"].max()) + loss_span * 0.72)
    ax_loss.spines["top"].set_visible(False)

    h1, l1 = ax_gap.get_legend_handles_labels()
    h2, l2 = ax_loss.get_legend_handles_labels()
    ax_gap.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True)

    # --- 3. Trái dưới: Macro-F1 vs Shirt F1 ---
    b_mf = ax_f1.bar(x - w / 2, df["val_macro_f1_pct"], width=w, color="#0EA5E9", edgecolor="white", label="Macro-F1 (%)")
    b_sh = ax_f1.bar(x + w / 2, df["shirt_f1_pct"], width=w, color="#7C3AED", edgecolor="white", label="Shirt F1 — lớp 6 (%)")
    for bars in (b_mf, b_sh):
        for bar in bars:
            h = float(bar.get_height())
            ax_f1.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1E293B")
    ax_f1.set_title("Macro-F1 & Shirt F1 (lớp khó nhất) trên Validation", fontsize=10.6, fontweight="bold", pad=9)
    ax_f1.set_xticks(x)
    ax_f1.set_xticklabels(labels, fontsize=9.0)
    ax_f1.set_ylabel("F1-score (%)", fontsize=9.4)
    ax_f1.set_ylim(max(0.0, float(df["shirt_f1_pct"].min()) - 6.0), float(df["val_macro_f1_pct"].max()) + 9.0)
    ax_f1.legend(loc="upper center", ncol=2, fontsize=8.1, frameon=True)
    ax_f1.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.5)
    ax_f1.set_axisbelow(True)
    ax_f1.spines["top"].set_visible(False)
    ax_f1.spines["right"].set_visible(False)

    # --- 4. Phải dưới: Weight L2 Norm ||W||₂ ---
    norm_colors = ["#64748B", "#60A5FA", "#2563EB", "#1E3A8A"][: len(df)]
    b_norm = ax_norm.bar(x, df["weight_l2_norm"], width=0.46, color=norm_colors, edgecolor="white")
    for bar in b_norm:
        h = float(bar.get_height())
        ax_norm.text(bar.get_x() + bar.get_width() / 2, h + float(df["weight_l2_norm"].max()) * 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E293B")
    ax_norm.set_title("Chuẩn trọng số ||W||₂ (chứng minh tác động thu nhỏ của L2)", fontsize=10.6, fontweight="bold", pad=9)
    ax_norm.set_xticks(x)
    ax_norm.set_xticklabels(labels, fontsize=9.0)
    ax_norm.set_ylabel("||W||₂ (không tính bias)", fontsize=9.4)
    ax_norm.set_ylim(0.0, float(df["weight_l2_norm"].max()) * 1.20)
    ax_norm.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.5)
    ax_norm.set_axisbelow(True)
    ax_norm.spines["top"].set_visible(False)
    ax_norm.spines["right"].set_visible(False)

    fig.suptitle(
        "Bước 6 — Đánh giá tác động của L2 Regularization thuần (784 → 256 → 128 → 10, không phạt bias)",
        fontsize=13.4,
        fontweight="bold",
        color="#0F172A",
        y=0.965,
    )
    fig.subplots_adjust(left=0.06, right=0.94, top=0.88, bottom=0.08, wspace=0.25, hspace=0.33)
    _save_and_show(fig, save_path, show, "so sánh 4 mô hình L2 (Bước 6)")
    return fig


def plot_step6_l2_learning_curves(
    plain_history_df: pd.DataFrame,
    l2_results: list[dict[str, Any]],
    best_model_name: str,
    save_path: Path | str | None = OPTIMIZATION_PLOTS_DIR / "step6_l2_learning_curves.png",
    show: bool = True,
) -> plt.Figure:
    """So sánh đường cong Validation Loss và Validation Accuracy giữa Plain và 3 mức L2."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(15.8, 6.4), dpi=150, facecolor="white")

    # Vẽ đường tham chiếu mlp_v1_plain (20 epochs, nét đứt xám)
    p_ep = plain_history_df["epoch"].to_numpy()
    p_best_idx = int(plain_history_df["val_acc"].idxmax())
    p_best_acc = float(plain_history_df.loc[p_best_idx, "val_acc"]) * 100.0
    p_best_ep = int(plain_history_df.loc[p_best_idx, "epoch"])
    ax_loss.plot(p_ep, plain_history_df["val_loss"], color="#64748B", linestyle="--", linewidth=1.9, label="mlp_v1_plain (λ₂=0)")
    ax_acc.plot(
        p_ep,
        plain_history_df["val_acc"] * 100.0,
        color="#64748B",
        linestyle="--",
        linewidth=1.9,
        label=f"mlp_v1_plain (best={p_best_acc:.2f}% @ep{p_best_ep})",
    )
    if best_model_name == "mlp_v1_plain":
        ax_loss.scatter([p_best_ep], [float(plain_history_df.loc[p_best_idx, "val_loss"])], color="#64748B", marker="*", s=160, edgecolor="white", zorder=7)
        ax_acc.scatter([p_best_ep], [p_best_acc], color="#64748B", marker="*", s=160, edgecolor="white", zorder=7)

    l2_colors = ("#2563EB", "#15803D", "#DC2626", "#7C3AED")
    max_epoch = int(p_ep.max())
    for idx, res in enumerate(l2_results):
        color = l2_colors[idx % len(l2_colors)]
        hist = res["history_df"]
        eps = hist["epoch"].to_numpy()
        max_epoch = max(max_epoch, int(eps.max()))
        name = res["model_name"]
        best_ep = int(res["best_epoch"])
        best_row = hist.loc[hist["epoch"] == best_ep].iloc[0]
        is_winner = name == best_model_name
        lw = 2.4 if is_winner else 1.75
        suffix = " ★ BEST" if is_winner else ""

        ax_loss.plot(eps, hist["val_loss"], color=color, linewidth=lw, label=f"{name}{suffix}")
        ax_acc.plot(
            eps,
            hist["val_acc"] * 100.0,
            color=color,
            linewidth=lw,
            label=f"{name} (best={res['val_acc'] * 100:.2f}% @ep{best_ep}){suffix}",
        )
        if is_winner:
            ax_loss.scatter([best_ep], [float(best_row["val_loss"])], color=color, marker="*", s=175, edgecolor="white", linewidth=0.8, zorder=7)
            ax_acc.scatter([best_ep], [float(best_row["val_acc"]) * 100.0], color=color, marker="*", s=175, edgecolor="white", linewidth=0.8, zorder=7)

    xticks = [1] + list(range(5, max_epoch + 1, 5))
    if max_epoch not in xticks:
        xticks.append(max_epoch)
    xticks = sorted(set(xticks))

    ax_loss.set_title("Validation Cross-Entropy Loss thuần theo Epoch", fontsize=10.8, fontweight="bold", pad=9)
    ax_loss.set_xlabel("Epoch", fontsize=9.8)
    ax_loss.set_ylabel("Val Loss (CE thuần)", fontsize=9.8)
    ax_loss.set_xticks(xticks)
    ax_loss.set_xlim(0.7, max_epoch + 0.5)
    ax_loss.grid(True, linestyle="--", linewidth=0.55, alpha=0.5)
    ax_loss.legend(loc="upper right", fontsize=8.3, frameon=True)
    ax_loss.spines["top"].set_visible(False)
    ax_loss.spines["right"].set_visible(False)

    ax_acc.set_title("Validation Accuracy theo Epoch (★ = mô hình thắng cuộc)", fontsize=10.8, fontweight="bold", pad=9)
    ax_acc.set_xlabel("Epoch", fontsize=9.8)
    ax_acc.set_ylabel("Val Accuracy (%)", fontsize=9.8)
    ax_acc.set_xticks(xticks)
    ax_acc.set_xlim(0.7, max_epoch + 0.5)
    ax_acc.grid(True, linestyle="--", linewidth=0.55, alpha=0.5)
    ax_acc.legend(loc="lower right", fontsize=8.2, frameon=True)
    ax_acc.spines["top"].set_visible(False)
    ax_acc.spines["right"].set_visible(False)

    fig.suptitle(
        "Đường cong Validation: mlp_v1_plain (λ₂=0) vs 3 mức L2 thuần (25 epochs)",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.12, wspace=0.20)
    _save_and_show(fig, save_path, show, "đường cong Validation Bước 6 (L2)")
    return fig
