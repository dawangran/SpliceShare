"""Plot the fixed-budget comparison from the report tables."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


LABELS = {
    "uniform": "Uniform",
    "additive": "Local additive",
    "unordered": "Unordered pool",
    "gru": "Ordered GRU",
    "gru_no_tissue": "GRU without tissue",
}


def plot(report: Path, split: str) -> Path:
    summary = pd.read_csv(report / f"{split}_model_summary.tsv", sep="\t").set_index("model")
    seeds = pd.read_csv(report / f"{split}_by_seed.tsv", sep="\t")
    contrasts = pd.read_csv(report / f"{split}_paired_jsd.tsv", sep="\t").set_index("comparator")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
    for row, model in enumerate(LABELS):
        raw = seeds.loc[seeds.model == model, "jsd"].to_numpy()
        offsets = np.linspace(-0.14, 0.14, len(raw)) if len(raw) > 1 else [0.]
        left.scatter(raw, row + np.asarray(offsets), color="#95a6ae", s=13,
                     label="Training seed" if row == 0 else None)
        left.scatter(summary.loc[model, "jsd"], row, marker="D", s=32,
                     color="#00736a" if model == "gru" else "#304858", zorder=3,
                     label="Seed mean" if row == 0 else None)
    left.set_yticks(range(len(LABELS)), LABELS.values())
    left.invert_yaxis()
    left.set_xlabel("JSD (lower is better)")
    left.set_title("Proportion error", loc="left")
    left.legend(loc="lower right", frameon=False, fontsize=8, markerscale=.9)
    comparators = ["additive", "unordered", "gru_no_tissue"]
    right.axvline(0, color="#596a74", linewidth=1, linestyle="--")
    for row, model in enumerate(comparators):
        result = contrasts.loc[model]
        right.hlines(row, result.ci_low, result.ci_high, color="#00736a", linewidth=2)
        right.scatter(result.delta_jsd, row, color="#00736a", s=35, zorder=3)
    right.set_yticks(range(len(comparators)), [LABELS[k] for k in comparators])
    right.set_ylim(len(comparators)-0.5, -0.5)
    right.xaxis.set_major_locator(MaxNLocator(nbins=4))
    right.set_xlabel("JSD difference (GRU − comparator)")
    right.set_title("Paired difference with 95% interval", loc="left")
    fig.suptitle(f"{split.capitalize()}   ·   {int(summary.donors.iloc[0])} donors, "
                 f"{int(summary.genes.iloc[0]):,} genes, {int(summary.tissues.iloc[0])} tissues",
                 fontsize=13)
    filename = report / f"{split}_comparison.png"
    fig.savefig(filename, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return filename


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("results/experiment/report"))
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    print(plot(args.report, args.split))
