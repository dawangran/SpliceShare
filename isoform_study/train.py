"""Train and evaluate the registered structure-only isoform comparison."""

import argparse
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
from scipy import sparse, special
import torch

from .model import IsoformModel, MODELS


RENAL = {"renal pelvis", "renal cortex interstitium"}
METRICS = ("model", "seed", "gene_id", "donor_id", "tissue", "depth", "jsd", "mae", "top1")
RENAL_FIELDS = (*METRICS[:6], "transcript_id", "observed", "predicted")
FITS = ("model", "seed", "parameters", "epochs", "seconds", "last_train_loss", "training_groups", "training_units")
CHROMOSOMES = {"train": range(1, 17), "validation": range(17, 19), "test": range(19, 23)}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def atomic_text(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(value)
    os.replace(tmp, path)


@dataclass
class Cell:
    gene: str
    start: int
    stop: int
    tissue: int
    units: np.ndarray
    counts: np.ndarray
    depth: np.ndarray
    target: np.ndarray
    longest: int

    @property
    def size(self):
        return self.stop - self.start


class Data:
    def __init__(self, directory, args):
        genes = pd.read_csv(directory / "genes.tsv", sep="\t")
        self.units = pd.read_csv(directory / "units.tsv", sep="\t")
        self.names = pd.read_csv(directory / "candidates.tsv", sep="\t", usecols=["transcript_id"]).transcript_id.to_numpy()
        for table in (genes, self.units):
            table["split"] = table.split.replace({"val": "validation"})
            if not set(table.split) <= set(CHROMOSOMES):
                raise ValueError("Unexpected split name")
        if self.units.duplicated(["donor_id", "tissue"]).any() or self.units.groupby("donor_id").split.nunique().max() != 1:
            raise ValueError("Donor split or unit uniqueness violation")
        if genes.gene_id.duplicated().any() or self.units.isna().any()[["donor_id", "tissue", "split"]].any():
            raise ValueError("Missing unit metadata or duplicate gene ID")
        for split, chrs in CHROMOSOMES.items():
            if not genes.loc[genes.split == split, "chromosome"].isin([f"chr{n}" for n in chrs]).all():
                raise ValueError(f"Unexpected chromosome in {split}")
        self.tissues = sorted(set(self.units.loc[self.units.split == "train", "tissue"]))
        if not set(self.units.tissue) <= set(self.tissues):
            raise ValueError("Held-out tissue missing from training vocabulary")
        self.counts = sparse.load_npz(directory / "counts.npz").tocsr()
        with np.load(directory / "paths.npz", allow_pickle=False) as d:
            self.features = d["features"].astype(np.float32)
            # The fixed log-distance scale is independent of samples and chromosomes.
            self.features[:, 2:] /= 10
            self.types = d["types"].astype(np.int64)
            self.offsets = d["offsets"].astype(np.int64)
        self.lengths = np.diff(self.offsets)
        if (self.counts.shape != (len(self.names), len(self.units))
                or len(self.lengths) != len(self.names) or np.any(self.lengths < 2)
                or self.offsets[0] != 0 or self.offsets[-1] != len(self.types)
                or self.features.shape != (len(self.types), 4)
                or not np.isfinite(self.features).all() or not np.isin(self.types, [0, 1, 2]).all()
                or np.any(self.counts.data < 0)):
            raise ValueError("Invalid prepared matrix or geometry")
        self.cells = {}
        self.selection = []
        for split in CHROMOSOMES:
            subset = genes.loc[genes.split == split].copy()
            subset["size"] = subset.stop - subset.start
            subset = subset.loc[subset["size"] >= 2]
            if args.max_candidates:
                subset = subset.loc[subset["size"] <= args.max_candidates]
            subset["longest"] = [self.lengths[a:b].max() for a, b in zip(subset.start, subset.stop)]
            if args.max_events:
                subset = subset.loc[subset.longest <= args.max_events]
            subset["order"] = [hashlib.sha256(("isoform-structure-v1/" + g).encode()).hexdigest() for g in subset.gene_id]
            subset = subset.sort_values("order")
            cap = getattr(args, f"{split}_genes")
            if cap:
                subset = subset.head(cap)
            self.selection.extend((r.gene_id, r.chromosome, split, r.size, r.longest)
                                  for r in subset.itertuples(index=False))
            if split == "test" and not args.evaluate_test:
                continue
            use = self.units[self.units.split == split]
            by_tissue = {self.tissues.index(t): np.asarray(pos) for t, pos in use.groupby("tissue").groups.items()}
            self.cells[split] = self._cells(subset, by_tissue, args.min_depth)
            if not self.cells[split]:
                raise ValueError(f"No measurable {split} groups at the selected gene and depth settings")

    def _cells(self, subset, by_tissue, minimum):
        cells = []
        for r in subset.itertuples(index=False):
            matrix = self.counts[r.start:r.stop].toarray().T
            for tissue, units in by_tissue.items():
                counts = matrix[units]
                depth = counts.sum(1)
                keep = depth >= minimum
                if not keep.any():
                    continue
                counts, depth = counts[keep], depth[keep]
                # Sum unit-normalized counts. Weight by donor units when taking
                # batch means so collapsing equal-input rows is exact.
                target = (counts / depth[:, None]).sum(0).astype(np.float32)
                cells.append(Cell(r.gene_id, r.start, r.stop, tissue, units[keep],
                                  counts, depth, target, r.longest))
        return cells

    def inputs(self, cells):
        sizes = np.array([c.size for c in cells])
        rows = np.concatenate([np.arange(c.start, c.stop) for c in cells])
        lengths = self.lengths[rows]
        positions = np.arange(lengths.max())[None, :]
        indices = self.offsets[rows, None] + np.minimum(positions, lengths[:, None] - 1)
        return (torch.from_numpy(self.features[indices]), torch.from_numpy(self.types[indices]),
                torch.from_numpy(lengths), torch.tensor([c.tissue for c in cells]),
                torch.from_numpy(np.repeat(np.arange(len(cells)), sizes)),
                torch.from_numpy(np.concatenate([np.arange(k) for k in sizes])), len(cells), int(sizes.max()))


def batches(cells, order, size, token_budget):
    # Sort small windows by length to bound padding, retaining stochastic order
    # at the window level. Every requested cell occurs once.
    for start in range(0, len(order), 8 * size):
        block = sorted(order[start:start + 8 * size], key=lambda i: cells[i].longest)
        batch, width, paths = [], 0, 0
        for index in block:
            c = cells[index]
            longest = max(width, c.longest)
            if batch and (len(batch) >= size or longest * (paths + c.size) > token_budget):
                yield batch
                batch, width, paths = [], 0, 0
            batch.append(c)
            width, paths = max(width, c.longest), paths + c.size
        if batch:
            yield batch


def train_model(model, data, args, seed):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    cells = data.cells["train"]
    start = time.monotonic()
    history = []
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(cells))
        if args.groups_per_epoch:
            order = order[:args.groups_per_epoch]
        loss_sum = 0.
        unit_count = 0
        for batch in batches(cells, order, args.batch_size, args.token_budget):
            logp = model(*data.inputs(batch))
            target = torch.from_numpy(np.concatenate([c.target for c in batch]))
            n = sum(len(c.units) for c in batch)
            loss = -(logp * target).sum() / n
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * n
            unit_count += n
        history.append(loss_sum / unit_count)
        print(f"{model.variant} seed={seed} epoch={epoch+1}/{args.epochs} loss={history[-1]:.5f}", flush=True)
    stats = dict(model=model.variant, seed=seed, parameters=sum(x.numel() for x in model.parameters()),
                 epochs=args.epochs, seconds=time.monotonic() - start, last_train_loss=history[-1],
                 training_groups=len(cells), training_units=sum(len(c.units) for c in cells))
    return stats, history


def scores(obs, prediction):
    middle = (obs + prediction) / 2
    jsd = (special.rel_entr(obs, middle) + special.rel_entr(prediction, middle)).sum(axis=1) / 2
    mae = np.abs(obs - prediction).mean(axis=1)
    winners = prediction == prediction.max()
    top1 = ((obs == obs.max(axis=1, keepdims=True)) & winners).sum(1) / winners.sum()
    return jsd, mae, top1


def evaluate(data, split, name, model, seed, args, dest):
    targets = [dest / f"{split}_{kind}.tsv.gz" for kind in ("metrics", "renal")]
    if all(p.is_file() for p in targets):
        return
    cells = data.cells[split]
    if model is not None:
        model.eval()
    donors = data.units.donor_id.to_numpy()
    tmps = [p.with_name(p.name + ".tmp") for p in targets]
    with torch.inference_mode(), ExitStack() as stack:
        writers = []
        for path, fields in zip(tmps, (METRICS, RENAL_FIELDS)):
            handle = stack.enter_context(gzip.open(path, "wt", compresslevel=2, newline=""))
            writers.append(csv.writer(handle, delimiter="\t", lineterminator="\n"))
            writers[-1].writerow(fields)
        for batch in batches(cells, range(len(cells)), args.batch_size, args.token_budget):
            if model is None:
                ps = [np.full(c.size, 1. / c.size) for c in batch]
            else:
                logp = model(*data.inputs(batch)).numpy().astype(np.float64)
                ps = np.split(np.exp(logp), np.cumsum([c.size for c in batch[:-1]]))
            for c, p in zip(batch, ps):
                p = p / p.sum()
                obs = c.counts / c.depth[:, None]
                jsd, mae, top1 = scores(obs, p)
                tissue = data.tissues[c.tissue]
                for i, unit in enumerate(c.units):
                    prefix = (name, seed, c.gene, donors[unit], tissue, int(c.depth[i]))
                    writers[0].writerow((*prefix, jsd[i], mae[i], top1[i]))
                    if tissue in RENAL:
                        writers[1].writerows((*prefix, tx, fraction, y)
                                             for tx, fraction, y in zip(data.names[c.start:c.stop], obs[i], p))
    for tmp, path in zip(tmps, targets):
        os.replace(tmp, path)


def merge_outputs(fit_paths, output, splits):
    stats = []
    for name, seed, path in fit_paths:
        if name != "uniform":
            record = json.loads((path / "fit.json").read_text())
            if (record["model"], record["seed"]) != (name, seed):
                raise ValueError(f"Mismatched fit metadata at {path}")
            stats.append(record)
    frame = pd.DataFrame(stats, columns=FITS)
    atomic_text(output / "fits.tsv", frame.to_csv(sep="\t", index=False))
    for split in splits:
        for kind in ("metrics", "renal"):
            filename = f"{split}_{kind}.tsv.gz"
            destination = output / filename
            tmp = output / (filename + ".tmp")
            with gzip.open(tmp, "wb", compresslevel=2) as out:
                expected = None
                for _, _, path in fit_paths:
                    with gzip.open(path / filename, "rb") as inp:
                        header = inp.readline()
                        if expected is None:
                            expected = header
                            out.write(header)
                        elif expected != header:
                            raise ValueError(f"Inconsistent columns in {path / filename}")
                        shutil.copyfileobj(inp, out, length=2**20)
            os.replace(tmp, destination)


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    splits = ["validation", "test"] if args.evaluate_test else ["validation"]
    all_models = ("uniform", *MODELS)
    if args.merge_only:
        if not args.merge_roots:
            raise ValueError("--merge-only requires --merge-roots")
        roots = {}
        config = (args.merge_roots[0] / "config.json").read_text()
        for root in args.merge_roots:
            if (root / "config.json").read_text() != config:
                raise ValueError("Cannot merge outputs with different data or training configurations")
            for seed in args.seeds:
                if (root / "fits" / str(seed)).is_dir():
                    if seed in roots:
                        raise ValueError(f"Multiple outputs contain seed {seed}")
                    roots[seed] = root
        if set(roots) != set(args.seeds):
            raise ValueError(f"Missing seed outputs for {set(args.seeds) - set(roots)}")
        for filename in ("config.json", "selected_genes.tsv"):
            src = args.merge_roots[0] / filename
            dst = output / filename
            if src.resolve() != dst.resolve():
                atomic_text(dst, src.read_text())
        paths = [(name, s, roots[s] / "fits" / str(s) / name) for s in args.seeds for name in all_models]
        merge_outputs(paths, output, splits)
        return

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    files = ("genes.tsv", "units.tsv", "candidates.tsv", "paths.npz", "counts.npz")
    options = ("train_genes", "validation_genes", "test_genes", "max_candidates", "max_events",
               "epochs", "groups_per_epoch", "min_depth", "learning_rate", "batch_size", "token_budget", "threads")
    config = {key: getattr(args, key) for key in options}
    config.update(data_sha256={f: digest(args.prepared / f) for f in files},
                  code_sha256={name: digest(Path(__file__).with_name(name)) for name in ("train.py", "model.py")},
                  torch_version=str(torch.__version__), tissue_vocabulary="sorted training tissue labels",
                  loss="per donor-tissue-gene multinomial cross-entropy per read, averaged across eligible units",
                  selection="ascending SHA256(isoform-structure-v1/ + gene_id); no outcome inputs",
                  device="cpu", checkpoint="final fixed epoch")
    config_text = json.dumps(config, indent=2, sort_keys=True) + "\n"
    config_path = output / "config.json"
    if config_path.exists() and config_path.read_text() != config_text:
        raise ValueError(f"Configuration differs from {config_path}; select a new output directory")
    atomic_text(config_path, config_text)
    data = Data(args.prepared, args)
    selection = pd.DataFrame(data.selection, columns=["gene_id", "chromosome", "split", "n_candidates", "max_events"])
    atomic_text(output / "selected_genes.tsv", selection.to_csv(sep="\t", index=False))
    for split, cells in data.cells.items():
        print(f"{split}: {len(cells):,} gene/tissues, {sum(len(c.units) for c in cells):,} donor/tissue/genes", flush=True)

    fit_paths = []
    for seed in args.seeds:
        for name in all_models:
            dest = output / "fits" / str(seed) / name
            dest.mkdir(parents=True, exist_ok=True)
            fit_paths.append((name, seed, dest))
            model = None
            if name != "uniform":
                torch.manual_seed(seed)
                model = IsoformModel(name, len(data.tissues))
                ckpt = dest / "weights.pt"
                if ckpt.exists() and (dest / "fit.json").exists():
                    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
                else:
                    stats, history = train_model(model, data, args, seed)
                    tmp = dest / "weights.tmp"
                    torch.save(model.state_dict(), tmp)
                    os.replace(tmp, ckpt)
                    atomic_text(dest / "fit.json", json.dumps(dict(stats, epoch_loss=history), indent=2))
            for split in splits:
                evaluate(data, split, name, model, seed, args, dest)
    merge_outputs(fit_paths, output, splits)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--prepared", type=Path, default=Path("results/prepared"))
    p.add_argument("--output", type=Path, default=Path("results/experiment"))
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--learning-rate", type=float, default=.002)
    p.add_argument("--batch-size", type=int, default=24, help="maximum gene×tissue cells per step")
    p.add_argument("--token-budget", type=int, default=8192, help="target padded tokens per minibatch")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--groups-per-epoch", type=int, default=2048, help="random training cells per epoch; 0 uses all")
    p.add_argument("--train-genes", type=int, default=512, help="structure-only subsample; 0 uses all")
    p.add_argument("--validation-genes", type=int, default=128, help="structure-only subsample; 0 uses all")
    p.add_argument("--test-genes", type=int, default=128, help="structure-only subsample; 0 uses all")
    p.add_argument("--max-candidates", type=int, default=0, help="structural candidate-count cap; 0 disables")
    p.add_argument("--max-events", type=int, default=0, help="structural maximum path length per gene; 0 disables")
    p.add_argument("--min-depth", type=int, default=20, help="minimum total reads per gene×donor×tissue")
    p.add_argument("--evaluate-test", action="store_true", help="evaluate the locked test split")
    p.add_argument("--merge-only", action="store_true", help="merge independent seed runs with identical settings")
    p.add_argument("--merge-roots", type=Path, nargs="+")
    a = p.parse_args()
    if (min(a.epochs, a.min_depth, a.threads, a.token_budget, a.batch_size) < 1
            or not np.isfinite(a.learning_rate) or a.learning_rate <= 0
            or min(a.train_genes, a.validation_genes, a.test_genes, a.max_events, a.max_candidates, a.groups_per_epoch) < 0
            or len(set(a.seeds)) != len(a.seeds) or min(a.seeds) < 0):
        p.error("Invalid budget, seed, depth or optimizer setting")
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a)


if __name__ == "__main__":
    main()
