"""Draw the README charts from the saved results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00a37f"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 11, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID})


def save(fig, title, subtitle, name, source):
    height = fig.get_figheight()
    fig.text(0.02, 1 - 0.18 / height, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.02, 1 - 0.55 / height, subtitle, color=MUTED, va="top")
    fig.text(0.02, 0.1 / height, source, fontsize=9, color=MUTED)
    (ROOT / "charts").mkdir(exist_ok=True)
    fig.savefig(ROOT / "charts" / name, dpi=150, facecolor="white")
    plt.close(fig)


def maps():
    df = pd.read_csv(ROOT / "results" / "maps.csv.gz")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.76, bottom=0.08, wspace=0.05)
    for ax, method in zip(axes, ["PCA", "t-SNE", "UMAP"]):
        part = df[df["method"] == method]
        ax.scatter(part["x"], part["y"], c=part["digit"], cmap="tab10", s=1.5, alpha=0.6, lw=0)
        for digit, group in part.groupby("digit"):
            ax.text(group["x"].median(), group["y"].median(), str(digit), fontsize=13,
                    fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=GRID, alpha=0.9))
        ax.set_title(method, loc="left", color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
    save(fig, "PCA overlaps the digits, while t-SNE and UMAP pull them apart",
         "12,000 handwritten digits, each reduced from 784 pixels to 2 values. Labels mark the centre of each digit.",
         "maps.png", "Source: MNIST, re-run with src/benchmark.py")


def trust():
    df = pd.read_csv(ROOT / "results" / "research_results.csv")
    names = list(dict.fromkeys(df["dataset"]))
    fig, ax = plt.subplots(figsize=(9, 4.9))
    fig.subplots_adjust(left=0.17, right=0.96, top=0.72, bottom=0.15)
    for i, name in enumerate(names):
        part = df[df["dataset"] == name].set_index("method")["trustworthiness"]
        ax.plot([part.min(), part.max()], [i, i], color=GRID, lw=3, zorder=1)
        for method, colour, marker in [("PCA", BLUE, "o"), ("UMAP", ORANGE, "s"), ("t-SNE", GREEN, "D")]:
            ax.scatter(part[method], i, color=colour, marker=marker, s=80, zorder=2,
                       edgecolor="white", lw=1.5, label=method if i == 0 else None)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(0.64, 1.01)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.84),
               ncol=3, frameon=False)
    save(fig, "t-SNE preserved local structure best on every dataset",
         "Trustworthiness, where 1.0 is perfect (axis starts at 0.64)", "trustworthiness.png",
         "Source: research notebooks. MNIST 12K used a different scaling from 3K and 6K.")


if __name__ == "__main__":
    maps()
    trust()
