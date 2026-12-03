import gzip
import hashlib

import numpy as np
import pandas as pd
import pytest

from isoform_study import order_control
from isoform_study.permutation_sensitivity import NAMESPACES
from isoform_study.permutation_summary import export_orders, summarize_panel


def test_export_all_maps_matches_seed_spec_and_fitted_feature_order(tmp_path):
    encode = tmp_path / "encode"
    encode.mkdir()
    names = ["no_junction", "one_junction", "many_junctions"]
    pd.DataFrame({"transcript_id": names}).to_csv(encode / "candidates.tsv", sep="\t", index=False)
    offsets = np.array([0, 2, 5, 15])
    np.savez(encode / "paths.npz", offsets=offsets)
    export_orders(tmp_path, tmp_path)
    with gzip.open(tmp_path / "permutation_orders.tsv.gz", "rt") as stream:
        table = pd.read_csv(stream, sep="\t", keep_default_na=False, dtype=str)
    assert list(table.transcript_id) == names
    previous = order_control.PERMUTATION_NAMESPACE
    try:
        permutations = []
        for label, ns in NAMESPACES.items():
            assert table.loc[0, label] == "" and table.loc[1, label] == "0"
            seed = int.from_bytes(hashlib.sha256((ns + names[2]).encode()).digest(), "big")
            expected = np.random.Generator(np.random.PCG64(seed)).permutation(8)
            assert table.loc[2, label] == ",".join(map(str, expected))
            order_control.PERMUTATION_NAMESPACE = ns
            features = np.arange(15)
            kinds = np.array([0, 2, 0, 1, 2, 0, *([1] * 8), 2])
            order_control.shuffle_junctions(features, kinds, offsets, names)
            np.testing.assert_array_equal(features[6:14], 6 + expected)
            np.testing.assert_array_equal(features[[0, 1, 2, 3, 4, 5, 14]], [0, 1, 2, 3, 4, 5, 14])
            permutations.append(tuple(expected))
        assert len(set(permutations)) == 4
    finally:
        order_control.PERMUTATION_NAMESPACE = previous


def test_map_summary_uses_tissue_macro_average_and_requires_paired_units():
    rows = []
    for seed in [17, 29, 43]:
        for model in ["gru", "gru_shuffled"]:
            for tissue, genes in [("a", ["x", "y"]), ("b", ["z"])]:
                for gene in genes:
                    jsd = 0.2 if model == "gru" or tissue == "a" else 0.4
                    rows.append(dict(model=model, seed=seed, tissue=tissue, donor_id="d", gene_id=gene,
                                     depth=30, jsd=jsd, mae=0.0, top1=1.0))
    frame = pd.DataFrame(rows)
    seed_values, means = summarize_panel("map01", "test", frame)
    np.testing.assert_allclose(seed_values.delta_jsd, [-0.1] * 3)
    assert means["delta_jsd"] == pytest.approx(-0.1)
    assert (means["groups"], means["genes"], means["tissues"]) == (3, 3, 2)
    with pytest.raises(ValueError, match="incomplete paired predictions"):
        summarize_panel("map01", "test", frame.iloc[1:])
