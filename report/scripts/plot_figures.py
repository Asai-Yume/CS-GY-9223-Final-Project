"""Render the paper's vector figures using only the aggregate CSVs in data/."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / "data", ROOT / "figures"
INK, BLUE, RUST = "#233745", "#126868", "#ae4826"
SHADE = LinearSegmentedColormap.from_list("cost", ["#f2f5f4", "#afd8cd", "#397f78", "#185653"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.labelcolor": INK, "axes.edgecolor": "#acb7b7",
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def chart_axes(ax, heading, xlab, ylab):
    ax.set_title(heading, loc="left", pad=9)
    ax.set(xlabel=xlab, ylabel=ylab)
    ax.grid(axis="y", color="#e1e7e6", lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def acquisition():
    d = pd.read_csv(DATA / "acquisition.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.43, 2.01))
    fig.subplots_adjust(left=.14, right=.98, wspace=.38, bottom=.34, top=.87)
    for method, color, marker in [("Random", BLUE, "o"), ("Discovery", RUST, "s")]:
        m = d[d.method == method].sort_values("prevalence")
        label = "Uniform" if method == "Random" else "Query-score discovery"
        for ax, values in [(left, m.train_positive), (right, 100*m.recall)]:
            ax.plot(100*m.prevalence, values, color=color, marker=marker,
                    ms=3.1, lw=1.35, label=label)
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xticks([.1, 1, 20], ["0.1", "1", "20"])
        ax.minorticks_off()
        ax.grid(axis="y", color="#e1e7e6", lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, labelsize=7.6, pad=2)
    left.set_yscale("log")
    left.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    right.set(ylim=(-4, 104), yticks=[0, 50, 100])
    left.set_title("(a) Positives found", fontsize=8.1, loc="left")
    right.set_title("(b) Held-out recall (%)", fontsize=8.1, loc="left")
    fig.supxlabel("Training prevalence (%)", y=.165, fontsize=8)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=2,
               fontsize=7.3, handlelength=1.5, columnspacing=1.1)
    save(fig, "discovery")


def heatmap(datafile, name, rowkey, ordered_rows, rates, labels, height, missing=False):
    d = pd.read_csv(DATA / datafile).set_index([rowkey, "prevalence"])
    compact = name == "payoff-map"
    fig, ax = plt.subplots(figsize=(3.43 if compact else 7.1, height))
    for y, (row, _) in enumerate(ordered_rows):
        for x, rate in enumerate(rates):
            if (row, rate) not in d.index:
                assert missing
                ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor="#ffffff",
                                       edgecolor="#e1e4e2", hatch="///", linewidth=.2))
                continue
            cell = d.loc[(row, rate)]
            saving = cell.saving
            ax.add_patch(Rectangle((x-.5, y-.5), 1, 1,
                                   facecolor=SHADE(saving), edgecolor="white", linewidth=1.8))
            label = labels[cell.method]
            separator = "\n" if compact else " "
            txt = label if label == "Full" else f"{label}{separator}{100*saving:.0f}%"
            ax.text(x, y, txt, ha="center", va="center", fontsize=7.3 if compact else 8.2,
                    color="white" if saving >= .62 else "#162d30", linespacing=1.1)
    ax.set(xlim=(-.5, len(rates)-.5), ylim=(len(ordered_rows)-.5, -.5))
    ax.set_xticks(range(len(rates)), [f"{100*r:g}%" for r in rates])
    ax.set_yticks(range(len(ordered_rows)), [r[1] for r in ordered_rows])
    ax.tick_params(length=0, pad=3 if compact else 5, labelsize=7.5 if compact else 9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    fig.tight_layout(pad=.24)
    save(fig, name)


def audit_floor():
    d = pd.read_csv(DATA / "audit-floor.csv")
    fig, ax = plt.subplots(figsize=(3.43, 1.98), layout="constrained")
    styles = [(.001, RUST, "s"), (.005, BLUE, "o"), (.01, "#42608b", "^"), (.05, "#767064", "D")]
    for rate, color, marker in styles:
        m = d[d.prevalence == rate].sort_values("n")
        ax.plot(m.n, 100*m.fraction_table, lw=1.8, ms=4.2, color=color,
                marker=marker, label=f"{100*rate:g}%")
    ax.set_xscale("log")
    ax.set_xticks([10000, 50000, 100000, 250000, 500000], ["10k", "50k", "100k", "250k", "500k"])
    ax.minorticks_off()
    ax.set(ylim=(-2, 84), yticks=[0, 20, 40, 60, 80])
    ax.set(xlabel="Table size (rows)", ylabel="Table audited (%)")
    ax.grid(axis="y", color="#e1e7e6", lw=.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=7.2,
              title="Positive prevalence", title_fontsize=7.2,
              handlelength=1.4, handletextpad=.4, columnspacing=.8)
    save(fig, "audit-floor")


def film_budget():
    d = pd.read_csv(DATA / "film-budget.csv").sort_values("training_budget")
    fig, (quality, cost) = plt.subplots(2, 1, figsize=(3.43, 3.25), sharex=True, layout="constrained")
    # At smaller budgets the historical study had undefined LR metrics for some runs.
    # Start this paired quality view at the first budget with all five fitted models.
    valid = d[d.fitted_models == 5]
    for col, label, color, dash in [
            ("mean_heldout_lr_precision", "LR precision", RUST, "-"),
            ("mean_heldout_lr_recall", "LR recall", BLUE, "-"),
            ("mean_final_all_precision", "Final precision", RUST, "--"),
            ("mean_final_all_recall", "Final recall", BLUE, "--")]:
        quality.plot(valid.training_budget, 100*valid[col], color=color, lw=1.5,
                     ls=dash, label=label)
    quality.set(ylim=(55, 103), yticks=[60, 70, 80, 90, 100])
    chart_axes(quality, "(a)  Quality at two stages", "", "Quality (%)")
    quality.legend(ncol=2, frameon=False, fontsize=7.1, loc="lower left",
                   columnspacing=.7, handlelength=1.6)
    cost.plot(d.training_budget, d.mean_api_cost_cny, color=BLUE, lw=1.8, marker="o", ms=3.1)
    best = d.loc[d.mean_api_cost_cny.idxmin()]
    cost.scatter(best.training_budget, best.mean_api_cost_cny, s=38, c=RUST, zorder=3)
    cost.annotate(f"{best.training_budget:,.0f} labels\nCNY {best.mean_api_cost_cny:.2f}",
                  (best.training_budget, best.mean_api_cost_cny), xytext=(13, 16),
                  textcoords="offset points", fontsize=8, color=RUST,
                  arrowprops=dict(arrowstyle="-", color=RUST, lw=.8))
    cost.set(ylim=(1.9, 6.35), yticks=[2, 3, 4, 5, 6])
    chart_axes(cost, "(b)  Complete query", "Training labels", "API cost (CNY)")
    for ax in (quality, cost):
        ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000], ["0", "1k", "2k", "3k", "4k", "5k"])
    save(fig, "film-budget")


def budget_heatmap():
    d = pd.read_csv(DATA / "film-budget-grid.csv").set_index(["training_budget", "prevalence"])
    rates = [.0005, .001, .002, .005, .01]
    budgets = [100, 200, 500, 1000, 1250, 2000, 3500, 5000]
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 1.65), layout="constrained")
    panels = [("mean_heldout_lr_f1", "(a)  Standalone LR F1 (%)"),
              ("mean_api_savings_fraction", "(b)  API cost saved (%)")]
    for ax, (metric, title) in zip(axes, panels):
        for y, rate in enumerate(rates):
            for x, budget in enumerate(budgets):
                row = d.loc[(budget, rate)]
                score = row[metric]
                partial = metric == "mean_heldout_lr_f1" and row.n_heldout_lr_f1 < row.model_attempts
                face = "#f4f3ef" if pd.isna(score) else SHADE(score)
                ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor=face, edgecolor="white", lw=1))
                label = "n/a" if pd.isna(score) else f"{100*score:.0f}" + ("*" if partial else "")
                ax.text(x, y, label, ha="center", va="center", fontsize=7.7,
                        color="white" if score >= .62 else INK)
        ax.set(xlim=(-.5, len(budgets)-.5), ylim=(len(rates)-.5, -.5))
        ax.set_title(title, loc="left", pad=4, fontsize=9)
        ax.set_xticks(range(len(budgets)), ["100", "200", "500", "1k", "1.25k", "2k", "3.5k", "5k"])
        ax.set_yticks(range(len(rates)), ["0.05", "0.1", "0.2", "0.5", "1"])
        ax.set_xlabel("Training labels", fontsize=8)
        ax.tick_params(length=0, pad=2, labelsize=7.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Prevalence (%)", fontsize=8)
    save(fig, "film-budget-map")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    acquisition()
    heatmap("subtype-map.csv", "subtype-map", "predicate",
            [("film", "Film (1)")] + [(f"{side}{n}", f"{side.capitalize()} {n}")
                                       for n in (3, 5, 7) for side in ("close", "far")],
            [.001, .0025, .005, .01, .025, .05, .1, .2],
            {"Full": "Full", "S2": "U", "S3": "U+A", "S4": "D", "S4-hybrid": "H"}, 1.82)
    heatmap("payoff-map.csv", "payoff-map", "task",
            [("film", "Film"), ("organism", "Organism"), ("threat", "Threat"), ("toxic", "Toxic")],
            [.001, .0025, .005, .01, .05, .1],
            {"S1": "Full", "S6-lean": "NN", "TAR-target": "TAR-t", "TAR-heuristic": "TAR-h"},
            1.74, missing=True)
    audit_floor()
    film_budget()
    budget_heatmap()
