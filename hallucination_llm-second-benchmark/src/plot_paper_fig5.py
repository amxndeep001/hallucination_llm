"""Generate Figure 5 (fig5_ood_and_overfitting.png) for the IEEE conference paper.

Matches the two-panel Okabe-Ito publication style of fig2-fig4:
  (a) External zero-shot, ProcessBench-free OOD, and cross-dataset Protocol F1
  (b) Multi-regime overfitting diagnostics (Train vs. 5-Fold OOF CV vs. Held-Out Test vs. Permuted Null)
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_fig5(out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "axes.edgecolor": "#222222",
            "axes.linewidth": 1.3,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=300)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "External & OOD Protocol F1 (Left) and Multi-Regime Overfitting Diagnostics (Right)",
        fontsize=16,
        fontweight="bold",
        color="#1A1A1A",
        y=0.965,
    )

    # ------------------------------------------------------------------
    # Panel (a): External, OOD, & Cross-Dataset Protocol F1
    # ------------------------------------------------------------------
    regimes_a = [
        "PB to MR-GSM8K\n(Zero-Shot, 500)",
        "PRM800K\n(In-Domain, 100)",
        "Math-Shepherd\n(In-Domain, 100)",
        "PRM800K to\nMath-Shep (100)",
    ]
    ours_f1 = [64.5, 45.7, 60.3, 66.9]
    prm_f1 = [53.9, 42.9, 53.5, 47.7]

    x1 = np.arange(len(regimes_a))
    w1 = 0.34

    bars_ours = ax1.bar(
        x1 - w1 / 2 - 0.015,
        ours_f1,
        width=w1,
        color="#0072B2",
        edgecolor="#222222",
        linewidth=0.8,
        label="ALL+PRM+(f')+Probe",
        zorder=3,
    )
    bars_prm = ax1.bar(
        x1 + w1 / 2 + 0.015,
        prm_f1,
        width=w1,
        color="#D55E00",
        edgecolor="#222222",
        linewidth=0.8,
        label="PRM Alone (1st < t)",
        zorder=3,
    )

    for bars in (bars_ours, bars_prm):
        for b in bars:
            h = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#1A1A1A",
            )

    ax1.set_title(
        "(a) External, OOD, & Cross-Dataset Protocol F1",
        fontsize=13,
        fontweight="bold",
        color="#1A1A1A",
        pad=32,
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(regimes_a, fontsize=10, fontweight="bold", color="#222222")
    ax1.set_ylim(0, 76)
    ax1.set_yticks([0, 15, 30, 45, 60, 75])
    ax1.set_yticklabels(["0", "15", "30", "45", "60", "75"], fontsize=10.5, color="#333333")
    ax1.yaxis.grid(True, color="#DCE1E6", linewidth=0.9, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="x", length=0, pad=8)
    ax1.tick_params(axis="y", length=0, pad=6)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.095),
        ncol=2,
        frameon=False,
        fontsize=10.5,
        handlelength=1.1,
        handleheight=1.1,
        columnspacing=2.2,
    )

    # ------------------------------------------------------------------
    # Panel (b): Multi-Regime Overfitting Diagnostics (Detection AUROC)
    # ------------------------------------------------------------------
    regimes_b = [
        "ProcessBench\n(n = 1,300)",
        "PRM800K\n(200 train / 100 test)",
        "Math-Shepherd\n(200 train / 100 test)",
    ]
    auroc_train = [0.922, 0.949, 0.990]
    auroc_cv = [0.916, 0.887, 0.970]
    auroc_test = [0.911, 0.898, 0.993]
    auroc_null = [0.508, 0.474, 0.410]

    x2 = np.arange(len(regimes_b))
    w2 = 0.185
    offsets = [-1.5 * (w2 + 0.012), -0.5 * (w2 + 0.012), 0.5 * (w2 + 0.012), 1.5 * (w2 + 0.012)]
    series = [
        (auroc_train, "#56B4E9", "In-Sample Train"),
        (auroc_cv, "#0072B2", "5-Fold OOF CV"),
        (auroc_test, "#009E73", "Held-Out Test / LOSO"),
        (auroc_null, "#CC79A7", "Permuted-Label Null"),
    ]

    ax2.axhline(0.50, color="#777777", linestyle="--", linewidth=1.0, zorder=1)

    for offset, (vals, color, label) in zip(offsets, series):
        bars = ax2.bar(
            x2 + offset,
            vals,
            width=w2,
            color=color,
            edgecolor="#222222",
            linewidth=0.8,
            label=label,
            zorder=3,
        )
        for b in bars:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#1A1A1A",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85),
                zorder=4,
            )

    ax2.set_title(
        "(b) Detection AUROC Generalization & Permutation Null",
        fontsize=13,
        fontweight="bold",
        color="#1A1A1A",
        pad=38,
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(regimes_b, fontsize=10, fontweight="bold", color="#222222")
    ax2.set_ylim(0.0, 1.10)
    ax2.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])
    ax2.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=10.5, color="#333333")
    ax2.yaxis.grid(True, color="#DCE1E6", linewidth=0.9, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="x", length=0, pad=8)
    ax2.tick_params(axis="y", length=0, pad=6)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.125),
        ncol=2,
        frameon=False,
        fontsize=9.6,
        handlelength=1.1,
        handleheight=1.1,
        columnspacing=1.6,
    )

    plt.subplots_adjust(left=0.055, right=0.98, bottom=0.13, top=0.81, wspace=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    target = (
        Path(__file__).resolve().parent.parent
        / "paper"
        / "figures"
        / "fig5_ood_and_overfitting.png"
    )
    generate_fig5(target)
    print(f"Wrote {target}")
