import gzip

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.io import mmwrite

from isoform_study.prepare import INPUTS, events, prepare


def make_inputs(root):
    paths = {key: root / val for key, val in INPUTS.items()}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    samples = ["s0", "s1", "s2", "s3", "s4"]
    pd.DataFrame({"sample_id": samples, "donor_id": ["a", "a", "b", "c", "d"],
                  "tissue_group": ["organ"] * 5, "qc_decision": ["pass"] * 4 + ["exclude"]}).to_csv(
        paths["qc"], sep="\t", index=False)
    exons = {"a": [(10, 12), (20, 23)], "b": [(10, 12), (20, 23)],
             "c": [(10, 12)], "d": [(20, 23)]}
    with gzip.open(paths["reference"], "wt") as handle:
        for tx, chain in exons.items():
            for lo, hi in chain:
                handle.write(f'chr1\ttest\texon\t{lo}\t{hi}\t.\t+\t.\tgene_id "g"; transcript_id "{tx}";\n')
    mat = np.array([[1, 2, 3, 4, 5], [5, 4, 0, 0, 1], [2, 0, 1, 2, 3]])
    pd.DataFrame({"feature_id": list(exons), "count": [*mat.sum(1), 0]}).to_csv(
        paths["totals"], sep="\t", index=False)
    paths["features"].write_text("a\ta\nb\tb\nc\tc\n")
    paths["barcodes"].write_text("\n".join(samples) + "\n")
    mmwrite(paths["matrix"], sparse.coo_matrix(mat))
    return paths


def test_alias_zeros_replicates_and_count_alignment(tmp_path):
    files = make_inputs(tmp_path)
    dest = tmp_path / "prepared"
    manifest = prepare(tmp_path, dest)
    assert manifest["merged_aliases"] == 1
    assert manifest["pass_libraries"] == 4
    assert manifest["units"] == 3
    units = pd.read_csv(dest / "units.tsv", sep="\t")
    assert units.sample_ids.tolist() == ["s0,s1", "s2", "s3"]
    assert set(units.split) == {"train", "test", "val"}
    assert sparse.load_npz(dest / "counts.npz").toarray().tolist() == [[12, 3, 4], [2, 1, 2], [0, 0, 0]]
    with np.load(dest / "paths.npz") as arrays:
        assert arrays["offsets"].tolist() == [0, 3, 5, 7]
    assert prepare(tmp_path, dest) == manifest
    files["totals"].write_text("feature_id\tcount\na\t15\nb\t10\nc\t8\nd\t1\n")
    with pytest.raises(ValueError, match="missing from a count table"):
        prepare(tmp_path, tmp_path / "another")
    assert not (tmp_path / "another").exists()


def test_negative_strand_has_transcriptional_order():
    assert list(events(((10, 12), (20, 23)), "-")) == [(0, 23, 23), (1, 20, 12), (2, 10, 10)]
