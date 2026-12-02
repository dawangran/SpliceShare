"""Prepare an immutable reference-isoform cohort from IsoQuant counts and QC."""

from __future__ import annotations

import argparse
from array import array
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


REF = "data/raw/encode_long_read_rna/ref/gencode.v29.primary_assembly.annotation_UCSC_names.gtf.gz"
OUT = "data/interim/isoquant/all_samples/OUT"
PREFIX = f"{OUT}/OUT.transcript_grouped_file_name_counts"
INPUTS = {
    "reference": REF,
    "qc": "artifacts/qc/sample_qc.tsv",
    "totals": f"{OUT}/OUT.transcript_counts.tsv",
    "features": f"{PREFIX}.features.tsv",
    "barcodes": f"{PREFIX}.barcodes.tsv",
    "matrix": f"{PREFIX}.matrix.mtx",
}
CHROMOSOMES = {f"chr{i}": ("train" if i <= 16 else "val" if i <= 18 else "test")
               for i in range(1, 23)}
ATTRIBUTES = re.compile(r'\b(gene_id|transcript_id) "([^"]+)"')
RENAL = ("renal pelvis", "renal cortex interstitium")
SCHEMA_VERSION = 1


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def donor_splits(units, seed):
    """Search label-only partitions; prefer tissue coverage then balance."""
    incidence = pd.crosstab(units.donor_id, units.tissue).sort_index()
    values = incidence.gt(0).to_numpy(dtype=np.int16)
    n = len(incidence)
    n_eval = max(1, round(n * .15))
    if 2 * n_eval >= n:
        raise ValueError("Need train, validation and test donors")
    n_train = n - 2 * n_eval
    total = values.sum(0)
    paired = np.zeros(n, dtype=bool)
    if set(RENAL).issubset(incidence.columns):
        paired = incidence[list(RENAL)].gt(0).all(axis=1).to_numpy()
    min_pairs = min(2, max(0, (int(paired.sum()) - 1) // 2), n_eval)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(50):
        # Sort independent uniforms per donor to sample uniform partitions.
        order = rng.random((1000, n)).argsort(axis=1)
        val, test = order[:, :n_eval], order[:, n_eval:2 * n_eval]
        v, t = values[val].sum(1), values[test].sum(1)
        train = total - v - t
        admissible = (train > 0).all(1)
        if min_pairs:
            pv, pt = paired[val].sum(1), paired[test].sum(1)
            admissible &= (pv >= min_pairs) & (pt >= min_pairs) & (pv + pt < paired.sum())
        pos = np.flatnonzero(admissible)
        if not len(pos):
            continue
        missing = (v == 0).sum(1) + (t == 0).sum(1)
        expected = total * (n_eval / n)
        imbalance = (((v - expected)**2 + (t - expected)**2) / expected).sum(1)
        pick = pos[np.lexsort((imbalance[pos], missing[pos]))[0]]
        score = (missing[pick], imbalance[pick])
        if best is None or score < best[0]:
            best = score, order[pick].copy()
    if best is None:
        raise ValueError("No donor partition meeting training-tissue and kidney-pair constraints")
    order = best[1]
    labels = np.full(n, "train", dtype=object)
    labels[order[:n_eval]], labels[order[n_eval:2 * n_eval]] = "val", "test"
    assert np.count_nonzero(labels == "train") == n_train
    return dict(zip(incidence.index, labels))


def load_units(qc_path, seed):
    qc = pd.read_csv(qc_path, sep="\t", dtype=str)
    if not qc.sample_id.is_unique or qc.sample_id.isna().any():
        raise ValueError("QC sample IDs must be distinct")
    cohort = qc.loc[qc.qc_decision == "pass", ["sample_id", "donor_id", "tissue_group"]]
    cohort = cohort.rename(columns={"tissue_group": "tissue"}).sort_values("sample_id")
    if cohort.isna().any().any():
        raise ValueError("Pass sample is missing tissue or donor")
    units = (cohort.groupby(["donor_id", "tissue"], sort=True).sample_id
             .agg(list).reset_index(name="library_ids"))
    assignment = donor_splits(units, seed)
    units["split"] = units.donor_id.map(assignment)
    units["n_libraries"] = units.library_ids.str.len()
    units["sample_ids"] = units.library_ids.str.join(",")
    units = units.drop(columns="library_ids")
    return qc, cohort, units


def read_reference(reference):
    genes = defaultdict(dict)
    loci = {}
    with gzip.open(reference, "rt") as handle:
        for line in handle:
            if "\texon\t" not in line:
                continue
            chrom, _, feature, start, end, _, strand, _, attrs = line.rstrip().split("\t", 8)
            if feature != "exon" or chrom not in CHROMOSOMES:
                continue
            ids = dict(ATTRIBUTES.findall(attrs))
            gene, tx = ids["gene_id"], ids["transcript_id"]
            if loci.setdefault(gene, (chrom, strand)) != (chrom, strand) or strand not in ("+", "-"):
                raise ValueError(f"Inconsistent gene locus {gene}")
            genes[gene].setdefault(tx, []).append((int(start), int(end)))
    if not genes:
        raise ValueError("Reference contains no autosomal exon chains")
    return genes, loci


def normalized_exons(exons):
    """A pair of directly adjacent exon records describes continuous sequence."""
    merged = []
    for lo, hi in sorted(exons):
        if lo <= 0 or hi < lo or (merged and lo <= merged[-1][1]):
            raise ValueError(f"Invalid or overlapping reference exons {exons}")
        if merged and lo == merged[-1][1] + 1:
            merged[-1] = merged[-1][0], hi
        else:
            merged.append((lo, hi))
    return tuple(merged)


def events(exons, strand):
    if strand == "+":
        yield 0, exons[0][0], exons[0][0]
        for left, right in zip(exons, exons[1:]):
            yield 1, left[1], right[0]
        yield 2, exons[-1][1], exons[-1][1]
    else:
        yield 0, exons[-1][1], exons[-1][1]
        for i in range(len(exons) - 1, 0, -1):
            yield 1, exons[i][0], exons[i - 1][1]
        yield 2, exons[0][0], exons[0][0]


def encode_reference(reference, destination, totals):
    genes, loci = read_reference(reference)
    token_features, types, offsets = array("f"), array("b"), [0]
    row_for_alias = {}
    stats = {"reference_autosomal_transcripts": 0, "adjacent_exon_paths": 0,
             "structurally_single_path_genes": 0, "merged_aliases": 0}
    candidate_path = destination / "candidates.tsv"
    with (destination / "genes.tsv").open("w") as gf, candidate_path.open("w") as cf:
        gene_table, candidates = (csv.writer(f, delimiter="\t", lineterminator="\n") for f in (gf, cf))
        gene_table.writerow(["gene_id", "chromosome", "split", "start", "stop"])
        candidates.writerow(["transcript_id", "gene_id", "aliases"])
        for gene in sorted(genes):
            chrom, strand = loci[gene]
            aliases = defaultdict(list)
            for tx, raw_exons in genes.pop(gene).items():
                if tx not in totals:
                    raise ValueError(f"Reference candidate has no verified IsoQuant total: {tx}")
                exons = normalized_exons(raw_exons)
                stats["adjacent_exon_paths"] += len(exons) < len(raw_exons)
                stats["reference_autosomal_transcripts"] += 1
                aliases[exons].append(tx)
            if len(aliases) < 2:
                stats["structurally_single_path_genes"] += 1
                continue
            start = len(offsets) - 1
            lower = min(path[0][0] for path in aliases)
            upper = max(path[-1][1] for path in aliases)
            denom, span_log = max(upper - lower, 1), np.log1p(upper - lower + 1)
            for path, ids in sorted(aliases.items(), key=lambda item: min(item[1])):
                ids = sorted(ids)
                row = len(offsets) - 1
                for tx in ids:
                    if tx in row_for_alias:
                        raise ValueError(f"Duplicate GTF identifier {tx}")
                    row_for_alias[tx] = row
                stats["merged_aliases"] += len(ids) - 1
                candidates.writerow([ids[0], gene, ",".join(ids)])
                for kind, a, b in events(path, strand):
                    x = (a - lower if strand == "+" else upper - a) / denom
                    y = (b - lower if strand == "+" else upper - b) / denom
                    types.append(kind)
                    token_features.extend((x, y, np.log1p(abs(a - b)), span_log))
                offsets.append(len(types))
            gene_table.writerow([gene, chrom, CHROMOSOMES[chrom], start, len(offsets) - 1])
    np.savez_compressed(destination / "paths.npz",
                        features=np.asarray(token_features, dtype=np.float32).reshape(-1, 4),
                        types=np.asarray(types, dtype=np.int8), offsets=np.asarray(offsets, dtype=np.int64))
    stats["candidates"], stats["tokens"] = len(offsets) - 1, len(types)
    return row_for_alias, stats


def verify_and_pool(files, totals, row_for_alias, n_paths, qc, units):
    features = pd.read_csv(files["features"], sep="\t", header=None, dtype=str)[0]
    samples = pd.read_csv(files["barcodes"], header=None, dtype=str)[0]
    if not features.is_unique or not samples.is_unique or set(samples) != set(qc.sample_id):
        raise ValueError("Count matrix IDs are not unique or do not match QC")
    if len(set(features) - set(totals.index)) or len(set(totals[totals > 0].index) - set(features)):
        raise ValueError("Features with measured counts are missing from a count table")
    raw = mmread(files["matrix"]).tocsr()
    if raw.shape != (len(features), len(samples)):
        raise ValueError("Count matrix dimensions do not match feature/barcode order")
    if not np.all(np.isfinite(raw.data) & (raw.data >= 0) & (raw.data == np.floor(raw.data))):
        raise ValueError("IsoQuant reference matrix must contain nonnegative integer-valued counts")
    if not np.array_equal(np.asarray(raw.sum(axis=1)).ravel(), totals.loc[features].to_numpy()):
        raise ValueError("Sample-level reference counts disagree with IsoQuant aggregate totals")
    sample_to_unit = {sid: i for i, unit in units.iterrows() for sid in unit.sample_ids.split(",")}
    sample_cols = np.array([i for i, sid in enumerate(samples) if sid in sample_to_unit])
    unit_cols = [sample_to_unit[samples[i]] for i in sample_cols]
    units_map = sparse.csr_matrix((np.ones(len(unit_cols), dtype=np.int64), (sample_cols, unit_cols)),
                                  shape=(len(samples), len(units)))
    feature_ids = features.map(row_for_alias)
    assigned = np.flatnonzero(feature_ids.notna())
    alias_map = sparse.csr_matrix((np.ones(len(assigned), dtype=np.int64),
                                   (feature_ids.iloc[assigned].to_numpy(dtype=np.int64), assigned)),
                                  shape=(n_paths, len(features)))
    raw = raw.astype(np.int64)
    pooled = (alias_map @ raw @ units_map).tocsr()
    retained_source = int(raw[assigned][:, sample_cols].sum())
    if int(pooled.sum()) != retained_source:
        raise ValueError("Alias and donor×tissue pooling changed the retained count mass")
    return pooled, {"n_reference_matrix_features": len(features),
                    "all_reference_reads_pass": int(raw[:, sample_cols].sum()),
                    "retained_reads_pass": retained_source}


def prepare(root, output, seed=17):
    files = {key: root / path for key, path in INPUTS.items()}
    fingerprints = {name: {"path": INPUTS[name], "sha256": sha256(path)} for name, path in files.items()}
    definition = {"schema_version": SCHEMA_VERSION, "split_seed": seed, "inputs": fingerprints,
                  "prepare_sha256": sha256(Path(__file__))}
    if output.exists():
        manifest = json.loads((output / "manifest.json").read_text())
        if any(manifest.get(k) != v for k, v in definition.items()):
            raise ValueError(f"Different preparation exists at {output}; use a new --output path")
        for name, expected in manifest["output_sha256"].items():
            if sha256(output / name) != expected:
                raise ValueError(f"Prepared artifact changed: {name}")
        return manifest
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".reference-prepare-", dir=output.parent) as temporary:
        staging = Path(temporary)
        qc, cohort, units = load_units(files["qc"], seed)
        units.to_csv(staging / "units.tsv", sep="\t", index=False)
        cohorts = cohort.merge(units[["donor_id", "tissue", "split"]], on=["donor_id", "tissue"],
                               validate="many_to_one")
        cohorts.to_csv(staging / "samples.tsv", sep="\t", index=False)
        print("Donor and tissue splits fixed. Encoding reference paths.", flush=True)
        totals = pd.read_csv(files["totals"], sep="\t", index_col="feature_id")["count"]
        totals = totals[~totals.index.str.startswith("__")]
        if not totals.index.is_unique or not np.all(np.isfinite(totals) & (totals >= 0) & (totals == np.floor(totals))):
            raise ValueError("Invalid aggregate reference transcript counts")
        mapping, structural = encode_reference(files["reference"], staging, totals.index)
        print(f"Encoded {structural['candidates']} reference paths. Verifying counts.", flush=True)
        pooled, counts_stats = verify_and_pool(files, totals, mapping, structural["candidates"], qc, units)
        sparse.save_npz(staging / "counts.npz", pooled)
        genes = pd.read_csv(staging / "genes.tsv", sep="\t")
        paired = units[units.tissue.isin(RENAL)].groupby(["split", "donor_id"]).size().eq(2)
        manifest = dict(definition, **structural, **counts_stats,
                        genes=len(genes), pass_libraries=len(cohort), units=len(units),
                        donors_by_split=units.groupby("split").donor_id.nunique().to_dict(),
                        tissues_by_split=units.groupby("split").tissue.nunique().to_dict(),
                        kidney_pairs_by_split=paired.groupby(level="split").sum().to_dict(),
                        genes_by_split=genes.groupby("split").size().to_dict(),
                        units_by_split=units.groupby("split").size().to_dict(),
                        min_distinct_reference_paths=2,
                        chromosome_splits=CHROMOSOMES,
                        output_sha256={p.name: sha256(p) for p in sorted(staging.iterdir())})
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staging.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/prepared"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    manifest = prepare(args.root, args.output, args.seed)
    print(json.dumps({k: manifest[k] for k in ("genes", "candidates", "units", "donors_by_split",
                                               "tissues_by_split", "kidney_pairs_by_split")}, indent=2))
