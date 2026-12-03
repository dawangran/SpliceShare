"""Refit the three additional junction permutations fixed in the revision plan."""

import argparse
import fcntl
import json
from pathlib import Path
import tempfile

from . import external, order_control
from .train import digest


NAMESPACES = {
    "original": "isoform-junction-shuffle-v1/",
    "map01": "isoform-junction-shuffle-revision-v1/map01/",
    "map02": "isoform-junction-shuffle-revision-v1/map02/",
    "map03": "isoform-junction-shuffle-revision-v1/map03/",
}


def fit_and_evaluate(benchmark, results, destination, name):
    """Run the frozen control code with an independent stream for each transcript."""
    namespace = NAMESPACES[name]
    original = results / "experiment"
    destination.mkdir(parents=True, exist_ok=True)
    control = destination / "order_control"
    control.mkdir(exist_ok=True)
    panel = destination / "external_gtex_v9"
    args = argparse.Namespace(prepared=benchmark / "encode", experiment=original,
                              counts=benchmark / "gtex/counts.tsv.gz",
                              samples=benchmark / "gtex/samples.tsv", order_control=control)
    # The frozen module reads its namespace in both training and external
    # inference. This CLI runs one map per process and restores it on exit.
    previous = order_control.PERMUTATION_NAMESPACE
    with (destination / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        order_control.PERMUTATION_NAMESPACE = namespace
        try:
            order_control.run(args.prepared, original, control)
            if panel.exists():
                manifest = json.loads((panel / "manifest.json").read_text())
                inputs = (args.counts, args.samples, original / "config.json", original / "selected_genes.tsv")
                archived = {Path(path).name: value for path, value in manifest["inputs"].items()}
                if (len(manifest["inputs"]) != len(inputs)
                        or {path.name: digest(path) for path in inputs} != archived):
                    raise ValueError("GTEx inputs changed since evaluation; use a fresh output directory")
                models, weights = external.check_weights(args, {"lung"})
                expected = {f"{seed}/{variant}": digest(weights[variant, seed])
                            for variant in models if variant != "uniform" for seed in external.SEEDS}
                if expected != manifest["checkpoints_sha256"]:
                    raise ValueError("Model weights changed since external evaluation")
            else:
                with tempfile.TemporaryDirectory(dir=destination) as temp:
                    out = Path(temp) / "evaluation"
                    out.mkdir()
                    external.run(args, out)
                    out.rename(panel)
        finally:
            order_control.PERMUTATION_NAMESPACE = previous


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, default=Path("benchmark"))
    p.add_argument("--results", type=Path, default=Path("results"),
                   help="Root containing the completed original benchmark")
    p.add_argument("--output", type=Path, default=Path("results/revision_maps"))
    p.add_argument("--map", choices=tuple(NAMESPACES)[1:], required=True)
    args = p.parse_args()
    fit_and_evaluate(args.benchmark.resolve(), args.results.resolve(),
                     args.output.resolve() / args.map, args.map)


if __name__ == "__main__":
    main()
