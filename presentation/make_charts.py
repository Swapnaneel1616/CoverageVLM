#!/usr/bin/env python3
"""Generate dark-theme result charts for the CoverageVLM deck."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT = Path(__file__).resolve().parent / "charts"
OUT.mkdir(exist_ok=True)

BG = "#0B0B0D"
FG = "#F4F4F5"
MUTED = "#A1A1AA"
ACCENT = "#5EEAD4"
AMBER = "#FBBF24"
CARD = "#16161A"
GRID = "#27272A"


def style_ax(ax):
    ax.set_facecolor(BG)
    ax.figure.patch.set_facecolor(BG)
    ax.tick_params(colors=MUTED, labelsize=11)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.title.set_color(FG)


def chart_pct_oracle():
    labels = ["Center", "Random", "UNet v2", "UNet v3\n(demo)"]
    values = [69.5, 67.7, 76.1, 79.7]
    colors = [MUTED, MUTED, ACCENT, AMBER]

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=160)
    style_ax(ax)
    bars = ax.bar(labels, values, color=colors, width=0.62, zorder=3)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of oracle (test, 71 maps)", fontsize=11)
    ax.axhline(100, color=GRID, ls="--", lw=1, zorder=1)
    ax.text(3.45, 97, "oracle = 100%", color=MUTED, fontsize=9, ha="right")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1.8,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            color=FG,
            fontsize=12,
            fontweight="bold",
        )
    ax.set_title("Placement quality vs baselines", color=FG, fontsize=14, pad=12, loc="left")
    fig.tight_layout()
    path = OUT / "pct_oracle.png"
    fig.savefig(path, facecolor=BG, edgecolor="none")
    plt.close(fig)
    print("wrote", path)


def chart_train_journey():
    stages = ["v1\nrecon", "v2\n%oracle stop", "v3\ntop-5 stop"]
    pct = [None, 76.1, 79.7]  # v1 no clean test pct in deck; show as qualitative
    # Use proxy: show val L1 for v1 narrative separately; here show ranking metrics available
    top5 = [None, 9.9, 12.7]
    rank = [None, 30.6, 27.2]

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=160)
    style_ax(ax)
    x = np.arange(3)
    # Only plot v2/v3 points connected
    xs = [1, 2]
    ax.plot(xs, [76.1, 79.7], color=AMBER, marker="o", ms=10, lw=2.5, label="% of oracle", zorder=3)
    ax.plot(xs, [9.9, 12.7], color=ACCENT, marker="s", ms=8, lw=2, label="Top-5 hit %", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_xlim(-0.3, 2.4)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test metric (%)", fontsize=11)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    # v1 annotation
    ax.annotate(
        "v1: strong L1 (~0.074)\nweak ranking",
        xy=(0, 35),
        xytext=(0, 55),
        color=MUTED,
        fontsize=10,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=MUTED),
    )
    ax.text(1, 80, "76.1%", color=AMBER, fontsize=11, fontweight="bold", ha="center")
    ax.text(2, 84, "79.7%", color=AMBER, fontsize=11, fontweight="bold", ha="center")
    ax.text(1, 14, "9.9%", color=ACCENT, fontsize=10, ha="center")
    ax.text(2, 17, "12.7%", color=ACCENT, fontsize=10, ha="center")
    leg = ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=FG, fontsize=10, loc="upper left")
    ax.set_title("Training journey — ranking metrics improve v2 → v3", color=FG, fontsize=14, pad=12, loc="left")
    fig.tight_layout()
    path = OUT / "train_journey.png"
    fig.savefig(path, facecolor=BG, edgecolor="none")
    plt.close(fig)
    print("wrote", path)


def chart_gt_rank():
    labels = ["Random\n(expected)", "UNet v2", "UNet v3"]
    values = [40.5, 30.6, 27.2]
    colors = [MUTED, ACCENT, AMBER]

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    style_ax(ax)
    bars = ax.barh(labels, values, color=colors, height=0.55, zorder=3)
    ax.set_xlim(0, 80)
    ax.invert_yaxis()
    ax.set_xlabel("Mean GT rank (lower is better)  ·  1 = best of 80", fontsize=11)
    ax.axvline(1, color=GRID, ls="--", lw=1)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    for b, v in zip(bars, values):
        ax.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", color=FG, fontsize=12, fontweight="bold")
    ax.set_title("Where does our #1 pick land in the true ranking?", color=FG, fontsize=13, pad=12, loc="left")
    fig.tight_layout()
    path = OUT / "gt_rank.png"
    fig.savefig(path, facecolor=BG, edgecolor="none")
    plt.close(fig)
    print("wrote", path)


def chart_pipeline_simple():
    """Simple horizontal diagram as PNG for approach slide."""
    fig, ax = plt.subplots(figsize=(11, 2.8), dpi=160)
    ax.set_facecolor(BG)
    fig.patch.set_facecolor(BG)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3)
    ax.axis("off")

    boxes = [
        (0.3, "Map +\n80 TX", ACCENT),
        (2.6, "Coverage\nUNet", AMBER),
        (4.9, "Rank &\nPlan", ACCENT),
        (7.2, "Coverage\noverlay", MUTED),
        (9.3, "Scoped\nVLM", "#94A3B8"),
    ]
    for i, (x, text, color) in enumerate(boxes):
        rect = mpatches.FancyBboxPatch(
            (x, 0.85), 1.7, 1.35,
            boxstyle="round,pad=0.04,rounding_size=0.15",
            linewidth=1.5,
            edgecolor=color,
            facecolor=CARD,
        )
        ax.add_patch(rect)
        ax.text(x + 0.85, 1.55, text, ha="center", va="center", color=FG, fontsize=11, fontweight="bold")
        if i < len(boxes) - 1:
            ax.annotate(
                "",
                xy=(boxes[i + 1][0] - 0.05, 1.55),
                xytext=(x + 1.75, 1.55),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6),
            )
    ax.text(5.5, 0.35, "placement model first  →  language second", ha="center", color=MUTED, fontsize=11)
    path = OUT / "pipeline.png"
    fig.savefig(path, facecolor=BG, edgecolor="none", bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    chart_pct_oracle()
    chart_train_journey()
    chart_gt_rank()
    chart_pipeline_simple()
