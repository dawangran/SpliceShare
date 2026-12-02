from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from isoform_study.report import MODELS, REGIONS, generate, paired_jsd, performance_tables, renal_tables


def predictions():
    # Four observations across different unit sizes so macro averages matter.
    observed = [
        ("d1", REGIONS[0], "g1", (0.5, 0.5), 0.3),
        ("d1", REGIONS[1], "g1", (0.6, 0.4), 0.4),
        ("d1", REGIONS[1], "g2", (0.3, 0.7), 0.5),
        ("d2", REGIONS[1], "g1", (0.6, 0.4), 0.2),
    ]
    metrics = []
    renal = []
    for model in MODELS:
        for seed in [2, 3]:
            for donor, tissue, gene, p, jsd in observed:
                prediction = (0.6, 0.4) if model == "gru" and tissue == REGIONS[1] else (0.5, 0.5)
                keys = dict(model=model, seed=seed, tissue=tissue, donor_id=donor, gene_id=gene, depth=20)
                metrics.append(dict(keys, jsd=jsd - 0.1 * (model == "gru"), mae=0.2, top1=0.5))
                for idx in range(2):
                    renal.append(dict(keys, transcript_id=f"t{idx}", observed=p[idx], predicted=prediction[idx]))
    return pd.DataFrame(metrics), pd.DataFrame(renal)


def test_equal_tissue_donor_then_gene_weighting():
    groups, _ = predictions()
    summary, _, _ = performance_tables(groups)
    expected = (0.3 + ((0.4 + 0.5) / 2 + 0.2) / 2) / 2
    uniform = summary.set_index("model").loc["uniform"]
    assert uniform.jsd == pytest.approx(expected)
    assert uniform.jsd_seed_sd == 0
    assert uniform.groups == 4
    contrasts = paired_jsd(groups, 40, 3)
    np.testing.assert_allclose(contrasts[["delta_jsd", "ci_low", "ci_high"]], -0.1)
    with pytest.raises(ValueError, match="incomplete"):
        performance_tables(groups.iloc[:-1])


def test_renal_pairing_direction_and_ties():
    groups, renal = predictions()
    kidney = renal_tables(renal, groups)
    actual = kidney.set_index(["model", "seed", "min_abs_observed_change"])
    assert actual.loc["gru", 2, 0.0].scored_candidates == 2
    assert actual.loc["gru", 3, 0.1].direction_agreement == 1
    assert actual.loc["uniform", 2, 0.0].direction_agreement == 0
    assert actual.loc["uniform", 2, 0.0].predicted_tie_rate == 1
    renal["observed"] = 0.5
    summary = renal_tables(renal, groups)
    assert summary.scored_candidates.sum() == 0
    assert summary.direction_agreement.isna().all()
    assert summary.observed_ties.eq(2).all()


def test_end_to_end_and_no_paired_obs(tmp_path: Path):
    groups, renal = predictions()
    groups = groups.loc[groups.tissue == REGIONS[0]]
    renal = renal.loc[renal.tissue == REGIONS[0]]
    groups.to_csv(tmp_path / "validation_metrics.tsv.gz", sep="\t", index=False)
    renal.to_csv(tmp_path / "validation_renal.tsv.gz", sep="\t", index=False)
    folder = tmp_path / "report"
    generate(tmp_path, folder, ["validation"], 20, 123)
    summary = pd.read_csv(folder / "validation_renal_direction.tsv", sep="\t")
    assert summary.scored_candidates.eq(0).all()
    assert "方向一致率为 NA" in (folder / "summary.md").read_text()
    assert pd.read_csv(folder / "validation_paired_jsd.tsv", sep="\t").ci_low.isna().all()
    kidney = renal_tables(renal.iloc[:0], groups.assign(tissue="kidney"))
    assert kidney.paired_donors_all.sum() == 0


def test_invariant_control_discards_only_roundoff():
    groups, renal = predictions()
    cortex = (renal.model == "gru_no_tissue") & (renal.tissue == REGIONS[1])
    signs = np.where(renal.loc[cortex, "transcript_id"] == "t0", 1, -1)
    renal.loc[cortex, "predicted"] += 2e-7 * signs
    scores = renal_tables(renal, groups)
    control = scores[scores.model == "gru_no_tissue"]
    assert control.predicted_tie_rate.eq(1).all()
    assert control.direction_agreement.eq(0).all()
    renal.loc[cortex, "predicted"] += .0001 * signs
    with pytest.raises(ValueError, match="tissue-invariant control"):
        renal_tables(renal, groups)
