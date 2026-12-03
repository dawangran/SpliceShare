"""Draw the annotated HSPB6 locus, model calculation and held-out example."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.sparse import load_npz


ROOT = Path(__file__).resolve().parents[1]
INK, TEAL, SECONDARY = "#24313a", "#156877", "#54636b"
DONOR, TISSUE = "ENCDO014CNM", "renal pelvis"


def example():
    gene = json.loads((ROOT / "examples/hspb6.json").read_text())
    pred = pd.read_csv(ROOT / "examples/hspb6.expected.tsv", sep="\t").set_index("transcript_id")
    benchmark = ROOT / "benchmark/encode"
    candidates = pd.read_csv(benchmark / "candidates.tsv", sep="\t")
    ids = [row["transcript_id"] for row in gene["transcripts"]]
    genes = candidates[candidates.gene_id.eq(gene["gene_id"])]
    if set(genes.transcript_id) != set(ids) or set(pred.index) != set(ids) or gene["strand"] != "-":
        raise ValueError("The complete set of HSPB6 minus-strand paths is required")
    units = pd.read_csv(benchmark / "units.tsv", sep="\t")
    unit, = units.index[units.donor_id.eq(DONOR) & units.tissue.eq(TISSUE) & units.split.eq("test")]
    matrix = load_npz(benchmark / "counts.npz").tocsc()
    rows = candidates.reset_index().set_index("transcript_id").loc[ids, "index"].to_numpy()
    counts = matrix[rows, :][:, unit].toarray().ravel()
    probabilities = pred.loc[ids, ["seed_17", "seed_29", "seed_43"]].mean(axis=1).to_numpy()
    np.testing.assert_allclose(probabilities, pred.loc[ids, "mean_fraction"], atol=1e-7)
    return gene["transcripts"], counts, probabilities


def panel(fig, x, y, letter, title):
    fig.text(x, y, letter, size=12, weight="bold", color=INK, va="baseline")
    fig.text(x + .034, y, title, size=10, weight="semibold", color=INK, va="baseline")


def draw_locus(fig, transcripts):
    panel(fig, .018, .956, "a", "HSPB6 exon paths")
    ax = fig.add_axes([.148, .635, .565, .244])
    ax.set_xlim(35_758_150, 35_754_490)
    ax.set_ylim(-.5, 2.5)
    ax.set_yticks([2, 1, 0], [r["transcript_name"] for r in transcripts])
    ax.set_xticks([35_758_000, 35_757_000, 35_756_000, 35_755_000],
                  ["35,758,000", "35,757,000", "35,756,000", "35,755,000"])
    ax.set_xlabel("GRCh38 chr19 coordinate (bp)     ·     5′ → 3′ on the minus strand", labelpad=3)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(.6)
    ax.tick_params(axis="x", length=2.2, width=.6, pad=2)
    ax.tick_params(axis="y", length=0, pad=4)
    fig.text(.753, .885, "Junction order", size=8, color=SECONDARY, weight="semibold")
    orders = []
    for row in transcripts:
        exons = sorted(row["exons"], reverse=True)
        orders.append([(left[0], right[1]) for left, right in zip(exons, exons[1:])])
    common, = set.intersection(*(set(order) for order in orders))
    labels = {j: f"J{i}" for i, j in enumerate(dict.fromkeys(j for o in orders for j in o), start=1)}
    for row, order, y in zip(transcripts, orders, (2, 1, 0)):
        for left, right in order:
            color, width = (TEAL, 2.4) if (left, right) == common else (SECONDARY, .9)
            ax.plot([left, right], [y, y], color=color, lw=width, solid_capstyle="butt")
        for start, end in row["exons"]:
            ax.add_patch(Rectangle((start - .5, y - .14), end - start + 1, .28, color=INK, lw=0))
        fig.text(.753, .635 + .244 * (y + .5) / 3, " → ".join(labels[j] for j in order),
                 size=8.6, color=INK, va="center")
    fig.text(.754, .592, f"{labels[common]} shared by all paths", size=7.5, color=TEAL)


def draw_score(fig):
    panel(fig, .018, .439, "b", "Scoring one path")
    ax = fig.add_axes([.055, .040, .43, .35])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.02, .92, "Tissue-conditioned event vectors", va="center", weight="semibold")
    ax.plot([.035, .035, .082], [.83, .68, .68], color=SECONDARY, lw=.8)
    ax.plot([.035, .035, .082], [.68, .42, .42], color=SECONDARY, lw=.8)
    ax.text(.11, .68, "End scores + mean junction score", va="center")
    ax.text(.11, .42, "Linear readout of final GRU state", va="center")
    ax.plot([.92, .95, .95, .92], [.68, .68, .42, .42], color=SECONDARY, lw=.8)
    ax.text(.02, .12, "Sum per path  →  within-gene softmax", va="center", color=TEAL, weight="semibold")


def draw_fractions(fig, transcripts, counts, pred):
    panel(fig, .525, .439, "c", "Renal pelvis read fractions")
    ax = fig.add_axes([.57, .04, .405, .35])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, name in ((0, "Path"), (.55, "Predicted"), (1, "Observed")):
        ax.text(x, .91, name, ha="left" if x == 0 else "right", weight="semibold", color=SECONDARY)
    ax.plot([0, 1], [.83, .83], lw=.6, color="#9aa4a6")
    for row, count, probability, y in zip(transcripts, counts, pred, [.64, .40, .16]):
        ax.text(0, y, row["transcript_name"].split("-")[-1])
        ax.text(.55, y, f"{probability:.2%}", ha="right", color=TEAL, weight="semibold")
        ax.text(1, y, f"{count / counts.sum():.2%}", ha="right")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    transcripts, counts, pred = example()
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8.3, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.labelsize": 7.5, "xtick.labelsize": 7.5, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(7.1, 3.55), facecolor="white")
        draw_locus(fig, transcripts)
        draw_score(fig)
        draw_fractions(fig, transcripts, counts, pred)
        for ext in ("pdf", "png"):
            fig.savefig(args.output / f"figure1_model.{ext}", dpi=400, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
