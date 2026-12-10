"""J2 figures: precision/recall and Jev yes-rate vs true prevalence."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import REPORTS

FIG_DIR = REPORTS / "figures"
DATASET_ORDER = ["jigsaw", "dbpedia", "toxic"]


def _short(pred: str) -> str:
    return pred.split(".", 1)[1]


def _plot_metric(ax, cell: pd.DataFrame, metric: str):
    for pred, g in cell.groupby("predicate_id", sort=True):
        g = g.sort_values("p")
        color = None
        if len(g) == 1:
            ax.plot(
                g["p"], g[f"{metric}_mean"], marker="o", linestyle="none",
                markersize=7, label=_short(pred),
            )
        else:
            ax.plot(g["p"], g[f"{metric}_mean"], marker="o", linewidth=1.5, label=_short(pred))
            ax.fill_between(
                g["p"], g[f"{metric}_min"], g[f"{metric}_max"], alpha=0.15,
            )
    ax.set_xscale("log")
    ax.set_xlim(5e-4, 0.25)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("true prevalence (log scale)")
    ax.set_ylabel(metric.replace("_", " "))
    ax.grid(alpha=0.25, which="both")


def make_figures() -> list[Path]:
    cell = pd.read_csv(REPORTS / "j2_s5_grid_cells.csv")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    fig, axes = plt.subplots(3, 2, figsize=(12, 11), sharex=True)
    for row, dataset in enumerate(DATASET_ORDER):
        sub = cell[cell["dataset"] == dataset]
        _plot_metric(axes[row, 0], sub, "precision")
        _plot_metric(axes[row, 1], sub, "recall")
        axes[row, 0].set_title(f"{dataset}: precision")
        axes[row, 1].set_title(f"{dataset}: recall")
        axes[row, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("S5 Jev baseline: precision and recall vs true prevalence (mean, min–max over 5 table seeds)")
    fig.tight_layout()
    p1 = FIG_DIR / "j2_precision_recall_vs_prevalence.png"
    fig.savefig(p1, dpi=200)
    fig.savefig(p1.with_suffix(".pdf"))
    plt.close(fig)
    paths += [p1, p1.with_suffix(".pdf")]

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for row, dataset in enumerate(DATASET_ORDER):
        sub = cell[cell["dataset"] == dataset]
        _plot_metric(axes[row], sub, "yes_rate")
        axes[row].set_title(f"{dataset}: Jev yes-rate")
        axes[row].set_ylabel("share with noul ≥ 0.5")
        axes[row].legend(fontsize=7, loc="upper left")
    axes[-1].set_xlabel("true prevalence (log scale)")
    fig.suptitle("S5 Jev baseline: yes-rate vs true prevalence (mean, min–max over 5 table seeds)")
    fig.tight_layout()
    p2 = FIG_DIR / "j2_yes_rate_vs_prevalence.png"
    fig.savefig(p2, dpi=200)
    fig.savefig(p2.with_suffix(".pdf"))
    plt.close(fig)
    paths += [p2, p2.with_suffix(".pdf")]
    return paths


if __name__ == "__main__":
    for path in make_figures():
        print(path)
