"""Plot the manuscript's seed, paired-contrast and donor panels from a benchmark run."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd


INK = "#252a2c"
BLUE = "#286878"
GRAY = "#5c6568"
AXIS = "#939b9e"
MODELS = ["gru", "gru_shuffled"]
COHORTS = [("ENCODE", INK, "o"), ("GTEx lung", BLUE, "s")]


def load_results(results):
    internal = results / "order_control/report"
    external = results / "external_gtex_v9"
    seeds = [pd.read_csv(path, sep="\t") for path in (
        internal / "test_by_seed.tsv", external / "matched_seeds.tsv")]
    contrasts = [pd.read_csv(path, sep="\t").set_index("comparator") for path in (
        internal / "test_paired_jsd.tsv", external / "matched_paired_jsd.tsv")]

    keys = ["donor_id", "gene_id", "seed"]
    raw = pd.read_csv(external / "metrics.tsv.gz", sep="\t",
                      usecols=[*keys, "model", "tissue", "depth", "jsd"])
    lung = raw.loc[raw.tissue.eq("lung") & raw.model.isin(MODELS)]
    pairs = lung.pivot(index=keys, columns="model", values=["depth", "jsd"])
    if (set(lung.model) != set(MODELS) or pairs.isna().any().any()
            or not pairs.depth.gru.equals(pairs.depth.gru_shuffled)):
        raise ValueError("Each comparison requires two models evaluated on the same read counts")
    paired_delta = pairs.jsd.gru - pairs.jsd.gru_shuffled
    by_gene = paired_delta.groupby(level=["donor_id", "gene_id"])
    seed_ids = set(seeds[1].loc[seeds[1].model.eq("gru"), "seed"])
    if set(lung.seed) != seed_ids or not by_gene.size().eq(len(seed_ids)).all():
        raise ValueError("Each donor–gene comparison requires all paired training seeds")
    donor_genes = by_gene.mean()
    np.testing.assert_allclose(donor_genes.groupby(level="donor_id").mean().mean(),
                               contrasts[1].loc["gru_shuffled", "delta_jsd"], atol=1e-9)
    return seeds, contrasts, donor_genes


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.65)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(length=2.6, width=0.65, color=AXIS, labelcolor=INK, pad=3)


def fit_axis(axis, values):
    """Keep the manuscript scale when it fits and expand it for other benchmark runs."""
    lo, hi = axis.get_view_interval()
    data_lo, data_hi = min(values), max(values)
    if lo <= data_lo and data_hi <= hi:
        return
    lo, hi = min(lo, data_lo), max(hi, data_hi)
    padding = (hi - lo) * 0.04
    axis.set_view_interval(lo - padding, hi + padding, ignore=True)
    axis.set_major_locator(MaxNLocator(nbins=4))
    axis.set_major_formatter(ScalarFormatter())


def panel_title(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=13, weight="bold", va="baseline")
    fig.text(x + 0.034, y, title, fontsize=11.4, weight="semibold", va="baseline")


def seed_panel(fig, seeds):
    panel_title(fig, 0.018, 0.951, "a", "Error by training seed")
    ax = fig.add_axes([0.093, 0.613, 0.333, 0.239])
    style_axes(ax)
    ax.set(xlim=(-0.34, 3.49), ylim=(0.1835, 0.2325), ylabel="Mean JSD")
    ax.set_yticks([0.19, 0.20, 0.21, 0.22, 0.23])
    ax.set_xticks([0, 0.95, 2.21, 3.16], ["Shuffled", "Ordered"] * 2)
    ax.tick_params(axis="x", length=0, pad=5)
    points = []
    for group, (frame, (cohort, color, marker)) in enumerate(zip(seeds, COHORTS)):
        values = frame.loc[frame.model.isin(MODELS)].pivot(index="seed", columns="model", values="jsd")
        if set(values.columns) != set(MODELS) or values.isna().any().any():
            raise ValueError(f"Incomplete seed matches for {cohort}")
        points.extend(values.to_numpy().ravel())
        start = 2.21 * group
        for row in values.itertuples():
            ax.plot([start, start + 0.95], [row.gru_shuffled, row.gru],
                    color=color, lw=1.0, marker=marker, ms=3.6, mew=0, alpha=0.85)
        ax.text(start + 0.475, 1.05, cohort, transform=ax.get_xaxis_transform(),
                color=color, ha="center", va="bottom", fontsize=8.8)
    fit_axis(ax.yaxis, points)


def contrast_panel(fig, contrasts):
    panel_title(fig, 0.498, 0.951, "b", "Paired differences (95% intervals)")
    ax = fig.add_axes([0.645, 0.613, 0.325, 0.239])
    style_axes(ax)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(-0.031, 0.002), ylim=(-0.50, 1.50),
           xlabel="ΔJSD (ordered − comparator)")
    ax.set_xticks([-0.03, -0.02, -0.01, 0], ["−0.03", "−0.02", "−0.01", "0"])
    ax.set_yticks([1, 0], ["Shuffled GRU", "Unordered pooling"])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.axvline(0, color=AXIS, lw=0.8, dashes=(3, 2), zorder=0)
    legend_items = []
    interval_bounds = []
    for offset, frame, (cohort, color, marker) in zip([0.16, -0.16], contrasts, COHORTS):
        legend_items.append(Line2D([], [], ls="none", marker=marker, color=color, ms=4.2, label=cohort))
        for y, model in [(1, "gru_shuffled"), (0, "unordered")]:
            row = frame.loc[model]
            interval_bounds.extend((row.ci_low, row.ci_high))
            ax.errorbar(row.delta_jsd, y + offset,
                        xerr=[[row.delta_jsd - row.ci_low], [row.ci_high - row.delta_jsd]],
                        fmt=marker, ms=4.4, color=color, mew=0.9, elinewidth=1.2, capsize=2.4)
    fit_axis(ax.xaxis, interval_bounds)
    ax.legend(handles=legend_items, loc="lower left", bbox_to_anchor=(-0.02, 1.02),
              frameon=False, ncol=2, handlelength=0.8, columnspacing=1.35,
              handletextpad=0.3, borderpad=0, borderaxespad=0, fontsize=8.3)


def donor_panel(fig, donor_genes):
    panel_title(fig, 0.018, 0.448, "c", "Gene-level differences in adult lung")
    ax = fig.add_axes([0.188, 0.121, 0.466, 0.257])
    style_axes(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set(xlim=(-0.046, 0.028), xlabel="ΔJSD (ordered − shuffled)")
    ax.set_xticks([-0.04, -0.02, 0, 0.02], ["−0.04", "−0.02", "0", "0.02"])
    ax.axvline(0, color=GRAY, lw=0.8, dashes=(3, 2), zorder=0)

    summaries = []
    donor_labels = []
    whiskers = []
    for index, (donor, sample) in enumerate(donor_genes.groupby(level="donor_id", sort=True)):
        q10, q25, median, q75, q90 = sample.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        summaries.append(dict(whislo=q10, q1=q25, med=median, q3=q75, whishi=q90))
        whiskers.extend((q10, q90))
        donor_labels.append(donor)
        wins = int(sample.lt(0).sum())
        ax.text(1.13, index, f"{wins} / {len(sample)}", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=8.7)
        ax.text(1.52, index, f"{wins / len(sample):.1%}", transform=ax.get_yaxis_transform(),
                va="center", ha="right", fontsize=8.7)
    ax.bxp(summaries, positions=np.arange(len(summaries)), widths=0.44, vert=False,
           patch_artist=True, showfliers=False, manage_ticks=False,
           boxprops=dict(facecolor="#deebed", edgecolor=BLUE, linewidth=0.9),
           medianprops=dict(color=INK, linewidth=1.3),
           whiskerprops=dict(color=BLUE, linewidth=0.85),
           capprops=dict(color=BLUE, linewidth=0.85))
    ax.set_ylim(len(donor_labels) - 0.46, -0.54)
    fit_axis(ax.xaxis, whiskers)
    ax.set_yticks(np.arange(len(donor_labels)), donor_labels)
    ax.text(-0.225, 1.075, "GTEx donor", transform=ax.transAxes, fontsize=8.3,
            color=GRAY, va="bottom")
    ax.text(0.5, 1.075, "Box = IQR     Whiskers = 10th–90th percentiles",
            transform=ax.transAxes, fontsize=7.8, color=GRAY, va="bottom", ha="center")
    ax.text(1.13, 1.075, "Genes with lower JSD", transform=ax.transAxes, fontsize=8.3,
            color=GRAY, va="bottom")


def figure2(results, output):
    seeds, contrasts, donor_genes = load_results(results)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "text.color": INK, "axes.labelcolor": INK, "axes.labelpad": 4,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig = plt.figure(figsize=(7.1, 4.95), facecolor="white")
        seed_panel(fig, seeds)
        contrast_panel(fig, contrasts)
        donor_panel(fig, donor_genes)
        for extension in ("png", "pdf"):
            fig.savefig(output / f"figure2_performance.{extension}", dpi=400, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"),
                        help="Output directory of scripts/reproduce.sh (default: results)")
    parser.add_argument("--output", type=Path,
                        help="Directory for PNG and PDF (default: RESULTS/figures)")
    args = parser.parse_args()
    try:
        figure2(args.results, args.output or args.results / "figures")
    except FileNotFoundError as error:
        parser.exit(1, f"Missing benchmark output: {error.filename}. Run scripts/reproduce.sh first.\n")
