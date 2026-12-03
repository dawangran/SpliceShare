"""Tabulate every prespecified map/seed comparison and export junction order indices."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from . import order_control, report
from .external import SEEDS
from .permutation_sensitivity import NAMESPACES
from .train import atomic_text, digest


MODELS = ("gru", "gru_shuffled")


def export_orders(benchmark, output):
    """Write one row per candidate; each index is relative to its own junction list."""
    names = pd.read_csv(benchmark / "encode/candidates.tsv", sep="\t").transcript_id
    with np.load(benchmark / "encode/paths.npz", allow_pickle=False) as data:
        counts = np.diff(data["offsets"]) - 2
    if len(names) != len(counts) or np.any(counts < 0):
        raise ValueError("Transcript identifiers and packed paths disagree")
    previous = order_control.PERMUTATION_NAMESPACE
    try:
        with tempfile.TemporaryDirectory(dir=output) as temp:
            target = Path(temp) / "orders.gz"
            with target.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
                    writer.writerow(["transcript_id", "junctions", *NAMESPACES])
                    for name, count in zip(names, counts):
                        permutations = []
                        for namespace in NAMESPACES.values():
                            order_control.PERMUTATION_NAMESPACE = namespace
                            order = order_control.junction_permutation(name, count)
                            permutations.append(",".join(str(i) for i in order))
                        writer.writerow([name, count, *permutations])
            target.replace(output / "permutation_orders.tsv.gz")
    finally:
        order_control.PERMUTATION_NAMESPACE = previous


def summarize_panel(name, panel, metrics):
    if set(metrics.seed.unique()) != set(SEEDS):
        raise ValueError(f"Unexpected seed panel for {name}, {panel}")
    model_table, seeds, _ = report.performance_tables(metrics, models=MODELS)
    seeds = seeds.pivot(index="seed", columns="model", values="jsd").rename(
        columns={"gru": "ordered_jsd", "gru_shuffled": "shuffled_jsd"}).reset_index()
    seeds.insert(0, "map", name)
    seeds.insert(1, "panel", panel)
    seeds["delta_jsd"] = seeds.ordered_jsd - seeds.shuffled_jsd
    means = model_table.set_index("model")
    ordered = means.at["gru", "jsd"]
    shuffled = means.at["gru_shuffled", "jsd"]
    row = dict(map=name, panel=panel, ordered_jsd=ordered, shuffled_jsd=shuffled,
               delta_jsd=ordered-shuffled, relative_reduction_pct=100*(shuffled-ordered)/shuffled)
    for field in ["seeds", "tissues", "donors", "genes", "groups"]:
        row[field] = int(means.at["gru", field])
    return seeds, row


def summarize(results, output):
    original = results / "experiment"
    expected_config = digest(original / "config.json")
    internal = pd.read_csv(original / "test_metrics.tsv.gz", sep="\t")
    ordered_internal = internal.loc[internal.model.eq("gru")]
    rows, by_seed, coverage = [], [], []
    baseline_external = None
    for name, namespace in NAMESPACES.items():
        root = results if name == "original" else output / name
        control = root / "order_control"
        config = json.loads((control / "config.json").read_text())
        if (config["permutation_namespace"] != namespace or config["seeds"] != list(SEEDS)
                or config["original_config_sha256"] != expected_config):
            raise ValueError(f"Unexpected namespace, training settings or seeds for {name}")
        c = pd.read_csv(control / "permutation_coverage.tsv", sep="\t")
        c.insert(0, "map", name)
        coverage.append(c)
        shuffled = pd.read_csv(control / "test_metrics.tsv.gz", sep="\t")
        lung = pd.read_csv(root / "external_gtex_v9/metrics.tsv.gz", sep="\t")
        lung = lung.loc[lung.tissue.eq("lung") & lung.model.isin(MODELS)]
        fixed = lung.loc[lung.model.eq("gru")].sort_values(report.GROUP + ["seed"]).reset_index(drop=True)
        if baseline_external is None:
            baseline_external = fixed
        else:
            pd.testing.assert_frame_equal(fixed, baseline_external, check_exact=True)
        for panel, metrics in (("ENCODE_test", pd.concat([ordered_internal, shuffled])),
                               ("GTEx_lung", lung)):
            seed_scores, summary = summarize_panel(name, panel, metrics)
            by_seed.append(seed_scores)
            rows.append(summary)
    for file, table in (("permutation_by_map.tsv", pd.DataFrame(rows)),
                        ("permutation_by_seed.tsv", pd.concat(by_seed)),
                        ("permutation_coverage.tsv", pd.concat(coverage))):
        atomic_text(output / file, table.to_csv(sep="\t", index=False, float_format="%.10g"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, default=Path("benchmark"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--output", type=Path, default=Path("results/revision_maps"))
    p.add_argument("--export-orders", action="store_true",
                   help="Export the four maps from annotations only, without loading fits")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.export_orders:
        export_orders(args.benchmark, args.output)
    else:
        summarize(args.results, args.output)


if __name__ == "__main__":
    main()
