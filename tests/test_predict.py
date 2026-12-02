import csv
import io
import json
from pathlib import Path

import pytest

from isoform_study.predict import ASSETS, main, predict_gene


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("mode", ["demo", "input"])
def test_cli_reproduces_archived_hspb6_predictions(mode, tmp_path, monkeypatch, capsys):
    # Values exported from the held-out renal pelvis prediction tables for
    # ENCDO014CNM, independently of this JSON inference implementation.
    with (EXAMPLES / "hspb6.expected.tsv").open() as handle:
        reference = list(csv.DictReader(handle, delimiter="\t"))
    args = ["--demo"] if mode == "demo" else ["--input", str(EXAMPLES / "hspb6.json"), "--tissue", "renal pelvis"]
    monkeypatch.chdir(tmp_path)
    main(args)
    predictions = list(csv.DictReader(io.StringIO(capsys.readouterr().out), delimiter="\t"))
    assert len(reference) == len(predictions) == 3
    fields = ["seed_17", "seed_29", "seed_43", "mean_fraction"]
    for actual, expected in zip(predictions, reference):
        for key in ("gene_id", "transcript_id", "tissue"):
            assert actual[key] == expected[key]
        for key in fields:
            assert float(actual[key]) == pytest.approx(float(expected[key]), rel=0, abs=1e-6)
        assert float(actual["mean_fraction"]) == pytest.approx(sum(float(actual[k]) for k in fields[:3]) / 3)
    for key in fields:
        assert sum(float(row[key]) for row in predictions) == pytest.approx(1.)


def test_opposite_strand_and_reordered_exons_produce_identical_geometry():
    negative = json.loads(ASSETS.joinpath("hspb6.json").read_text())
    positive = json.loads(ASSETS.joinpath("hspb6.json").read_text())
    positive["strand"] = "+"
    for record in positive["transcripts"]:
        record["exons"] = [[40_000_000 - hi, 40_000_000 - lo] for lo, hi in record["exons"]]
    for original, reflected in zip(predict_gene(negative, "brain"), predict_gene(positive, "brain")):
        assert original == reflected


def test_tissue_vocabulary_and_error_messages(capsys):
    main(["--list-tissues"])
    tissues = capsys.readouterr().out.splitlines()
    assert tissues == sorted(set(tissues))
    assert len(tissues) == 21 and tissues.index("renal pelvis") == 14
    with pytest.raises(SystemExit):
        main(["--demo", "--tissue", "not a training tissue"])
    assert "--list-tissues" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--input", str(EXAMPLES / "hspb6.json")])
    assert "--input requires --tissue" in capsys.readouterr().err


@pytest.mark.parametrize(("exons", "message"), [
    ([[1, 2], [3, 4]], "same exon path"),  # Adjacent intervals merge to the first transcript.
    ([[1, 2], [2, 3]], "overlapping"),
    ([[0, 2]], "Invalid"),
    ([[3, 1]], "Invalid"),
    ([[True, 3]], "integer pairs"),
    ([], "nonempty"),
    ([[n, n] for n in range(1, 129, 2)], "64 events"),
])
def test_invalid_exon_chains(exons, message):
    gene = {"gene_id": "gene", "strand": "+", "transcripts": [
        {"transcript_id": "first", "exons": [[1, 4]]}, {"transcript_id": "second", "exons": exons}]}
    with pytest.raises(ValueError, match=message):
        predict_gene(gene, "renal pelvis")
