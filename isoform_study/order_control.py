"""Refit the frozen GRU with a fixed within-transcript permutation of junctions."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .model import IsoformModel
from .train import Data, atomic_text, digest, evaluate, merge_outputs, train_model


CONTROL = "gru_shuffled"
PERMUTATION_NAMESPACE = "isoform-junction-shuffle-v1/"
SPLITS = ("validation", "test")


def junction_permutation(name, count):
    """Return a reproducible uniform permutation, independent of model seed and counts."""
    entropy = hashlib.sha256((PERMUTATION_NAMESPACE + name).encode()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(entropy, "big")))
    return rng.permutation(count)


def shuffle_junctions(features, types, offsets, names):
    starts, stops = offsets[:-1], offsets[1:]
    if not (np.all(types[starts] == 0) and np.all(types[stops - 1] == 2)
            and np.count_nonzero(types == 1) == len(types) - 2 * len(names)):
        raise ValueError("Expected a start, internal junctions and an end in every path")
    movable = stops - starts >= 4
    changed = np.zeros(len(names), dtype=bool)
    for row in np.flatnonzero(movable):
        left, right = starts[row] + 1, stops[row] - 1
        order = junction_permutation(names[row], right - left)
        if np.any(order != np.arange(len(order))):
            features[left:right] = features[left + order]
            changed[row] = True
    return movable, changed


def permutation_coverage(cells_by_split, movable, changed):
    records = []
    for split, cells in cells_by_split.items():
        genes = {(cell.start, cell.stop) for cell in cells}
        records.append({
            "split": split, "measured_genes": len(genes),
            "genes_with_changed_path": sum(changed[a:b].any() for a, b in genes),
            "candidate_paths": sum(b - a for a, b in genes),
            "paths_with_multiple_junctions": sum(movable[a:b].sum() for a, b in genes),
            "paths_with_changed_order": sum(changed[a:b].sum() for a, b in genes),
        })
    return pd.DataFrame.from_records(records)


def run(prepared, original, output):
    config_file = original / "config.json"
    config = json.loads(config_file.read_text())
    for name, expected in config["data_sha256"].items():
        if digest(prepared / name) != expected:
            raise ValueError(f"Frozen data checksum mismatch for {name}")
    for name, expected in config["code_sha256"].items():
        if digest(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Frozen training code checksum mismatch for {name}")
    if str(torch.__version__) != config["torch_version"]:
        raise ValueError(f"Expected the original PyTorch version {config['torch_version']}")
    fits = pd.read_csv(original / "fits.tsv", sep="\t")
    seeds = sorted(fits.loc[fits.model == "gru", "seed"].astype(int).tolist())
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Missing or repeated ordered GRU fit seeds")
    settings = dict(original_config_sha256=digest(config_file), control=CONTROL, seeds=seeds,
                    implementation_sha256=digest(Path(__file__)), numpy_version=np.__version__,
                    permutation_namespace=PERMUTATION_NAMESPACE,
                    permutation="Uniform PCG64 permutation per reference transcript, seeded by SHA256 "
                                "of namespace + representative transcript ID. First and final event fixed. "
                                "Identical map for training, evaluation and all model seeds.",
                    training=config)
    config_text = json.dumps(settings, sort_keys=True, indent=2) + "\n"
    out_config = output / "config.json"
    if out_config.exists() and out_config.read_text() != config_text:
        raise ValueError(f"Configuration differs from {out_config}; select a new output directory")
    atomic_text(out_config, config_text)

    args = argparse.Namespace(**config, evaluate_test=True)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    data = Data(prepared, args)
    selection = pd.DataFrame(data.selection, columns=["gene_id", "chromosome", "split", "n_candidates", "max_events"])
    if selection.to_csv(sep="\t", index=False) != (original / "selected_genes.tsv").read_text():
        raise ValueError("Gene panel differs from the frozen experiment")
    movable, changed = shuffle_junctions(data.features, data.types, data.offsets, data.names)
    coverage = permutation_coverage(data.cells, movable, changed)
    atomic_text(output / "permutation_coverage.tsv", coverage.to_csv(sep="\t", index=False))
    print(coverage.to_string(index=False), flush=True)
    fit_paths = []
    for seed in seeds:
        dest = output / "fits" / str(seed) / CONTROL
        dest.mkdir(parents=True, exist_ok=True)
        fit_paths.append((CONTROL, seed, dest))
        torch.manual_seed(seed)
        model = IsoformModel("gru", len(data.tissues))
        weights, record = dest / "weights.pt", dest / "fit.json"
        if weights.exists() and record.exists():
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        else:
            stats, history = train_model(model, data, args, seed)
            stats.update(model=CONTROL, epoch_loss=history)
            tmp = dest / "weights.tmp"
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, weights)
            atomic_text(record, json.dumps(stats, indent=2) + "\n")
        for split in SPLITS:
            evaluate(data, split, CONTROL, model, seed, args, dest)
    merge_outputs(fit_paths, output, SPLITS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("results/prepared"))
    parser.add_argument("--original", type=Path, default=Path("results/experiment"))
    parser.add_argument("--output", type=Path, default=Path("results/order_control"))
    args = parser.parse_args()
    if args.output.resolve() in {args.original.resolve(), args.prepared.resolve()}:
        parser.error("Use a separate output directory for this control")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.prepared, args.original, args.output)


if __name__ == "__main__":
    main()
