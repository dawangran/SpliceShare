"""Predict within-gene isoform fractions on CPU with three trained ordered GRUs."""

import argparse
import csv
import hashlib
from importlib.resources import files
import io
import json
import math
from pathlib import Path
import sys

import torch

from .model import IsoformModel
from .prepare import events, normalized_exons


ASSETS = files("isoform_study").joinpath("assets")
DEMO_TISSUE = "renal pelvis"


def _identifier(record, field):
    value = record.get(field)
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"{field} must be a nonempty printable string")
    return value


def _read_paths(gene, manifest):
    if not isinstance(gene, dict):
        raise ValueError("Expected a JSON object describing one gene")
    gene_id = _identifier(gene, "gene_id")
    strand = gene.get("strand")
    if strand not in ("+", "-"):
        raise ValueError("strand must be '+' or '-'")
    records = gene.get("transcripts")
    if not isinstance(records, list) or not 2 <= len(records) <= manifest["max_candidates"]:
        raise ValueError(f"Provide 2 to {manifest['max_candidates']} distinct transcripts for one gene")

    paths = {}
    canonical_ids = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each transcript must be an object with transcript_id and exons")
        identifier = _identifier(record, "transcript_id")
        if identifier in paths:
            raise ValueError(f"Repeated transcript_id {identifier}")
        exons = record.get("exons")
        if not isinstance(exons, list) or not exons:
            raise ValueError(f"{identifier} requires a nonempty list of exon intervals")
        for pair in exons:
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(coordinate) is not int for coordinate in pair)):
                raise ValueError(f"{identifier} exons must be [start, end] integer pairs (1-based, inclusive)")
        try:
            path = normalized_exons(exons)
        except ValueError as error:
            raise ValueError(f"{identifier}: {error}") from error
        if path in canonical_ids:
            raise ValueError(f"{identifier} and {canonical_ids[path]} describe the same exon path. "
                             "Keep one transcript_id per distinct exon path.")
        if len(path) + 1 > manifest["max_events"]:
            raise ValueError(f"{identifier} exceeds the study limit of {manifest['max_events']} events")
        canonical_ids[path] = identifier
        paths[identifier] = path
    return gene_id, strand, paths


def _inputs(paths, strand, tissue_id):
    """Match prepare.encode_reference and train.Data.inputs for one gene and tissue."""
    lower = min(path[0][0] for path in paths)
    upper = max(path[-1][1] for path in paths)
    denom = max(upper - lower, 1)
    log_span = math.log1p(upper - lower + 1)
    features, types, lengths = [], [], []
    max_events = max(len(path) + 1 for path in paths)
    for path in paths:
        coords, kinds = [], []
        for kind, a, b in events(path, strand):
            x = (a - lower if strand == "+" else upper - a) / denom
            y = (b - lower if strand == "+" else upper - b) / denom
            coords.append([x, y, math.log1p(abs(a - b)), log_span])
            kinds.append(kind)
        lengths.append(len(kinds))
        padding = max_events - len(kinds)
        features.append(coords + [coords[-1]] * padding)
        types.append(kinds + [kinds[-1]] * padding)

    features = torch.tensor(features, dtype=torch.float32)
    features[:, :, 2:] /= 10  # The training loader scales after conversion to float32.
    n = len(paths)
    return (features, torch.tensor(types), torch.tensor(lengths), torch.tensor([tissue_id]),
            torch.zeros(n, dtype=torch.long), torch.arange(n), 1, n)


def _manifest():
    return json.loads(ASSETS.joinpath("manifest.json").read_text(encoding="utf-8"))


@torch.inference_mode()
def predict_gene(gene, tissue):
    """Return one record per input path, with seed probabilities and their arithmetic mean."""
    manifest = _manifest()
    if tissue not in manifest["tissues"]:
        raise ValueError(f"Unknown tissue {tissue!r}. Use --list-tissues for the training labels.")
    gene_id, strand, paths = _read_paths(gene, manifest)
    inputs = _inputs(paths.values(), strand, manifest["tissues"].index(tissue))
    model = IsoformModel(manifest["model"], len(manifest["tissues"]), manifest["width"]).eval()
    rows = [{"gene_id": gene_id, "transcript_id": identifier, "tissue": tissue} for identifier in paths]
    columns = []
    for checkpoint in manifest["checkpoints"]:
        payload = ASSETS.joinpath(checkpoint["file"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != checkpoint["sha256"]:
            raise RuntimeError(f"Checksum mismatch for bundled checkpoint {checkpoint['file']}")
        model.load_state_dict(torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True))
        fractions = model(*inputs).exp().tolist()
        column = f"seed_{checkpoint['seed']}"
        for row, fraction in zip(rows, fractions):
            row[column] = fraction
        columns.append(column)
    for row in rows:
        row["mean_fraction"] = sum(row[column] for column in columns) / len(columns)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, metavar="GENE.json", help="one gene and its candidate exon chains")
    source.add_argument("--demo", action="store_true", help="use the bundled HSPB6 exon chains")
    source.add_argument("--list-tissues", action="store_true", help="print supported tissue labels and exit")
    parser.add_argument("--tissue", help="training tissue label (demo default: renal pelvis)")
    args = parser.parse_args(argv)
    if args.list_tissues:
        if args.tissue is not None:
            parser.error("--tissue is used with --input or --demo")
        print("\n".join(_manifest()["tissues"]))
        return
    if args.input is not None and args.tissue is None:
        parser.error("--input requires --tissue")
    input_file = ASSETS.joinpath("hspb6.json") if args.demo else args.input
    try:
        gene = json.loads(input_file.read_text(encoding="utf-8"))
        rows = predict_gene(gene, DEMO_TISSUE if args.tissue is None else args.tissue)
    except (ValueError, OSError, OverflowError, RuntimeError) as error:
        parser.error(str(error))

    fields = list(rows[0])
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(fields)
    for row in rows:
        writer.writerow(f"{row[key]:.8f}" if isinstance(row[key], float) else row[key] for key in fields)


if __name__ == "__main__":
    main()
