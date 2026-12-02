"""Prepare native bulk GTEx v9 cDNA counts for frozen-model evaluation."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import tempfile

import pandas as pd

from .prepare import ATTRIBUTES, REF, normalized_exons, sha256


COUNTS = "quantification_gencode.counts.txt.gz"
METADATA = "sample_attributes_v8.txt"
REFERENCE = "gencode.v26.annotation.gtf.gz"
SOURCES = {
    COUNTS: "https://storage.googleapis.com/adult-gtex/long-read-data/v9/long-read-RNA-seq/" + COUNTS,
    METADATA: "https://storage.googleapis.com/adult-gtex/annotations/v8/metadata-files/"
              "GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt",
    REFERENCE: "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_26/" + REFERENCE,
}
TEST_CHROMS = {"chr19", "chr20", "chr21", "chr22"}


def sample_panel(names, annotations):
    """Match each library to one anatomical tissue, prioritizing exact aliquot ID."""
    meta = annotations.copy()
    meta["aliquot"] = meta.SAMPID.str.upper()
    meta["specimen"] = meta.aliquot.str.split("-SM-").str[0]
    aliquots = meta.groupby("aliquot").SMTSD.agg(set).to_dict()
    specimens = meta.groupby("specimen").SMTSD.agg(set).to_dict()
    rows = []
    for name in names:
        base = name.split("_")[0].upper()
        tissues = aliquots.get(base) or specimens.get(base.split("-SM-")[0], set())
        match = "aliquot" if base in aliquots else "specimen" if tissues else "none"
        tissue = next(iter(tissues)) if len(tissues) == 1 else ""
        if not re.fullmatch(r"GTEX-[A-Za-z0-9-]+(?:_rep2?)?", name):
            status = "outside_native_cdna_panel"
        elif not tissue:
            status = "unresolved_tissue"
        elif tissue.startswith("Cells -"):
            status = "cell_culture"
        else:
            status = "included"
        rows.append((name, "-".join(base.split("-")[:2]), tissue.lower(), match, status))
    return pd.DataFrame(rows, columns=["sample_id", "donor_id", "tissue", "tissue_match", "status"])


def reference_paths(gtf, eligible):
    genes = defaultdict(lambda: defaultdict(list))
    loci = {}
    with gzip.open(gtf, "rt") as handle:
        for line in handle:
            if "\texon\t" not in line:
                continue
            chrom, _, kind, start, end, _, strand, _, attrs = line.rstrip().split("\t", 8)
            if chrom not in TEST_CHROMS or kind != "exon":
                continue
            ids = dict(ATTRIBUTES.findall(attrs))
            gene, tx = ids["gene_id"].split(".")[0], ids["transcript_id"]
            if gene in eligible:
                if loci.setdefault(gene, (chrom, strand)) != (chrom, strand):
                    raise ValueError(f"Inconsistent locus for {gene}")
                genes[gene][tx].append((int(start), int(end)))
    return {g: {tx: (loci[g], normalized_exons(exons)) for tx, exons in txs.items()}
            for g, txs in genes.items()}


def prepare(source, frozen, original_ref, dest):
    counts = pd.read_csv(source / COUNTS, sep="\t", index_col="transcript")
    if not counts.index.is_unique or not counts.columns.is_unique:
        raise ValueError("Repeated GTEx transcript or library")
    meta = pd.read_csv(source / METADATA, sep="\t", usecols=["SAMPID", "SMTSD"], dtype=str)
    audit = sample_panel(counts.columns, meta)
    samples = audit.loc[audit.status == "included", ["sample_id", "donor_id", "tissue"]]
    genes = pd.read_csv(frozen, sep="\t")
    panel = set(genes.loc[genes.split == "test", "gene_id"].str.split(".").str[0])
    old = reference_paths(source / REFERENCE, panel)
    new = reference_paths(original_ref, panel)
    if set(new) != panel:
        raise ValueError("Original annotation is missing frozen test genes")
    published = set(counts.index)
    tx_to_gene, gene_records = {}, []
    for gene in sorted(panel):
        v26, v29 = old.get(gene, {}), new[gene]
        shared = v26.keys() & v29.keys()
        missing_counts = len(v26.keys() - published)
        different_paths = sum(v26[tx] != v29[tx] for tx in shared)
        keep = bool(v26) and v26.keys() == v29.keys() and not different_paths and not missing_counts
        gene_records.append((gene, len(v26), len(v29), len(shared), missing_counts, different_paths, keep))
        if keep:
            tx_to_gene.update(dict.fromkeys(v26, gene))
    if not tx_to_gene or samples.empty:
        raise ValueError("No catalogue-complete genes or native tissue samples")
    output = counts.loc[sorted(tx_to_gene), samples.sample_id.tolist()].copy()
    output.index.name = "transcript_id"
    output.insert(0, "gene_id", output.index.map(tx_to_gene))
    output.reset_index().to_csv(dest / "counts.tsv.gz", sep="\t", index=False,
                                compression={"method": "gzip", "mtime": 0})
    samples.to_csv(dest / "samples.tsv", sep="\t", index=False)
    audit.to_csv(dest / "library_audit.tsv", sep="\t", index=False)
    gene_audit = pd.DataFrame(gene_records, columns=[
        "gene_id", "v26_transcripts", "v29_transcripts", "shared_versioned_ids",
        "v26_ids_absent_from_counts", "shared_ids_with_different_geometry", "eligible",
    ])
    gene_audit.to_csv(dest / "reference_audit.tsv", sep="\t", index=False)
    manifest = dict(source_urls=SOURCES, source_sha256={name: sha256(source / name) for name in SOURCES},
                    original_reference_sha256=sha256(original_ref), locked_panel_sha256=sha256(frozen),
                    raw_libraries=len(audit), included_libraries=len(samples), count_matrix_rows=len(counts),
                    locked_test_genes=len(panel), catalogue_complete_genes=int(gene_audit.eligible.sum()),
                    retained_transcripts=len(output))
    (dest / "preparation.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/external/gtex_v9"))
    parser.add_argument("--selected", type=Path, default=Path("results/experiment/selected_genes.tsv"))
    parser.add_argument("--original-reference", type=Path, default=Path(REF))
    parser.add_argument("--output", type=Path, default=Path("data/external/gtex_v9/harmonized"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Use a new preparation directory, already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "harmonized"
        dest.mkdir()
        prepare(args.source, args.selected, args.original_reference, dest)
        dest.rename(args.output)


if __name__ == "__main__":
    main()
