"""Summarize generalization to held-out donors and genes on a fixed tissue panel."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("uniform", "additive", "unordered", "gru", "gru_no_tissue")
METRICS = ["jsd", "mae", "top1"]
UNIT = ["tissue", "donor_id"]
GROUP = [*UNIT, "gene_id"]
RUN = ["model", "seed"]
REGIONS = ["renal pelvis", "renal cortex interstitium"]
RENAL_COLUMNS = [*RUN, "tissue", "donor_id", "gene_id", "transcript_id", "depth", "observed", "predicted"]
TIE_EPSILON = 1e-7  # Probability differences below float32 resolution are treated as ties.
CONTROL_ROUNDOFF = 8 * np.finfo(np.float32).eps


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", usecols=columns, keep_default_na=False)
    if frame.isna().any().any() or any(frame[c].eq("").any() for c in columns):
        raise ValueError(f"{path} contains empty fields")
    return frame


def _check_balanced(frame: pd.DataFrame, keys: list[str], observations: list[str], models=MODELS) -> None:
    """Validate exact group and measurement alignment before seed/model comparisons."""
    if frame.empty or set(frame["model"]) != set(models):
        raise ValueError("expected completed results for all specified models")
    if frame.duplicated(RUN + keys).any():
        raise ValueError("duplicate prediction keys")
    panel = frame[RUN].drop_duplicates()
    n_runs = len(models) * frame["seed"].nunique()
    if len(panel) != n_runs:
        raise ValueError("different seed panels across models")
    rows = frame.groupby(keys, sort=False, observed=True)
    if rows.size().ne(n_runs).any():
        raise ValueError("incomplete paired predictions across models or seeds")
    for col in observations:
        if not np.allclose(rows[col].max(), rows[col].min(), rtol=0, atol=1e-10):
            raise ValueError(f"observed {col} disagrees across paired runs")


def performance_tables(groups: pd.DataFrame, models=MODELS) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    _check_balanced(groups, GROUP, ["depth"], models)
    measures = groups[METRICS].to_numpy()
    if (not np.isfinite(measures).all() or (measures < -1e-6).any() or
            (measures > 1 + 1e-6).any() or (groups["depth"] <= 0).any()):
        raise ValueError("invalid metrics or depth")
    by_unit = groups.groupby(RUN + UNIT, observed=True)[METRICS].mean()
    by_tissue = by_unit.groupby(RUN + ["tissue"], observed=True).mean()
    by_seed = by_tissue.groupby(RUN, observed=True).mean()
    by_model = by_seed.groupby("model", observed=True).mean()
    by_model = by_model.join(by_seed.groupby("model", observed=True).std().add_suffix("_seed_sd"))
    by_model["seeds"] = groups["seed"].nunique()
    representative = groups.loc[(groups.model == models[0]) & (groups.seed == groups.seed.min())]
    by_model["tissues"] = representative.tissue.nunique()
    by_model["donors"] = representative.donor_id.nunique()
    by_model["genes"] = representative.gene_id.nunique()
    by_model["groups"] = len(representative)
    support = representative.groupby("tissue", observed=True).agg(
        donors=("donor_id", "nunique"), genes=("gene_id", "nunique"), groups=("gene_id", "size"))
    tissues = by_tissue.groupby(["model", "tissue"], observed=True).mean().join(support, on="tissue")
    return by_model.loc[list(models)].reset_index(), by_seed.reset_index(), tissues.reset_index()


def paired_jsd(groups: pd.DataFrame, replicates: int, seed: int, models=MODELS) -> pd.DataFrame:
    """Crossed donor/gene exponential-weight bootstrap, preserving equal tissue weights."""
    if replicates < 2:
        raise ValueError("bootstrap requires at least two replicates")
    # Equal seed weights, with the same observed groups in each run.
    mean_jsd = groups.groupby(GROUP + ["model"], observed=True).jsd.mean().unstack("model")
    contrasts = [model for model in models if model != "gru"]
    diff = mean_jsd[contrasts].rsub(mean_jsd.gru, axis=0)
    fixed = diff.groupby(UNIT, observed=True).mean().groupby("tissue", observed=True).mean().mean()
    units = diff.index.droplevel("gene_id").unique()
    i_unit = units.get_indexer(diff.index.droplevel("gene_id"))
    i_gene, genes = pd.factorize(diff.index.get_level_values("gene_id"))
    unit_donor, donors = pd.factorize(units.get_level_values("donor_id"))
    unit_tissue, tissues = pd.factorize(units.get_level_values("tissue"))
    ng, nu, nm = len(genes), len(units), len(contrasts)
    present = np.zeros((ng, nu), dtype=np.float64)
    present[i_gene, i_unit] = 1
    values = np.zeros((ng, nu, nm), dtype=np.float64)
    values[i_gene, i_unit] = diff.to_numpy()
    ci = np.full((2, nm), np.nan)
    if ng > 1 and len(donors) > 1:
        rng = np.random.default_rng(seed)
        draws = np.zeros((replicates, nm))
        for start in range(0, replicates, 64):
            n = min(64, replicates - start)
            genes_w = rng.exponential(size=(n, ng))
            donors_w = rng.exponential(size=(n, len(donors)))[:, unit_donor]
            observed_w = genes_w @ present
            unit_sum = (genes_w @ values.reshape(ng, -1)).reshape(n, nu, nm)
            unit_means = unit_sum / observed_w[:, :, None]
            for t in range(len(tissues)):
                mask = unit_tissue == t
                w = donors_w[:, mask]
                draws[start:start+n] += (
                    (unit_means[:, mask] * w[:, :, None]).sum(axis=1) / w.sum(axis=1)[:, None]
                ) / len(tissues)
        ci = np.quantile(draws, [0.025, 0.975], axis=0)
    return pd.DataFrame({"model": "gru", "comparator": contrasts,
                         "delta_jsd": fixed[contrasts].to_numpy(), "ci_low": ci[0],
                         "ci_high": ci[1], "replicates": replicates, "bootstrap_seed": seed,
                         "donors": len(donors), "genes": ng, "tissues": len(tissues)})


def renal_tables(renal: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Average transcript signs per gene, genes per donor, then donors with equal weights."""
    panel = groups[RUN].drop_duplicates().sort_values(RUN)
    eligible = groups[groups.tissue.isin(REGIONS)]
    renal_keys = RUN + GROUP
    have = renal.set_index(renal_keys).index.unique()
    need = eligible.set_index(renal_keys).index
    if len(have.symmetric_difference(need)):
        raise ValueError("renal predictions must cover exactly the evaluated renal groups")
    if not renal.empty:
        _check_balanced(renal, GROUP + ["transcript_id"], ["observed", "depth"])
        p = renal[["observed", "predicted"]]
        if not np.isfinite(p.to_numpy()).all() or ((p < -1e-7) | (p > 1 + 1e-7)).any().any():
            raise ValueError("invalid renal probabilities")
        sums = renal.groupby(renal_keys, observed=True)[["observed", "predicted"]].sum()
        if not np.allclose(sums.to_numpy(), 1, atol=1e-5, rtol=0):
            raise ValueError("renal candidate probabilities must sum to 1")
        if not np.array_equal(renal.groupby(renal_keys, observed=True).depth.first().sort_index(),
                              eligible.set_index(renal_keys).depth.sort_index()):
            raise ValueError("renal evaluation depths disagree")

    # Keep only donor/gene combinations passing the depth gate in both regions.
    pair_key = RUN + ["donor_id", "gene_id"]
    covered = eligible.groupby(pair_key, observed=True).size()
    paired = covered.index[covered == 2]
    full = renal[renal.set_index(pair_key).index.isin(paired)]
    cols = ["observed", "predicted"]
    if not full.empty:
        index = [*pair_key, "transcript_id"]
        changes = full.pivot(index=index, columns="tissue", values=cols)
        if changes.isna().any().any():
            raise ValueError("paired renal regions have different candidate lists")
        delta = (changes.xs(REGIONS[1], level="tissue", axis=1) -
                 changes.xs(REGIONS[0], level="tissue", axis=1)).reset_index()
        # Both controls return the same distribution for both regions by construction.
        # Batched float32 evaluation can change the last few bits of that distribution.
        controls = delta.model.isin(["uniform", "gru_no_tissue"])
        if (delta.loc[controls, "predicted"].abs() > CONTROL_ROUNDOFF).any():
            raise ValueError("tissue-invariant control changed by more than float32 roundoff")
        delta.loc[controls, "predicted"] = 0.0
    else:
        delta = pd.DataFrame(columns=[*pair_key, "transcript_id", *cols])

    records = []
    indexed = {run: frame for run, frame in delta.groupby(RUN, observed=True, sort=False)}
    for run in panel.itertuples(index=False, name=None):
        all_rows = indexed.get(run, delta.iloc[:0])
        for cutoff in (0.0, 0.10):
            obs = all_rows.observed.astype(float).abs()
            keep = (obs > TIE_EPSILON) if cutoff == 0 else (obs >= cutoff - 1e-12)
            kept = all_rows.loc[keep].copy()
            pred = kept.predicted.astype(float)
            predicted_tie = pred.abs() <= TIE_EPSILON
            kept["correct"] = (~predicted_tie) & (np.sign(pred) == np.sign(kept.observed.astype(float)))
            kept["tie"] = predicted_tie
            if len(kept):
                gene_mean = kept.groupby(["donor_id", "gene_id"], observed=True)[["correct", "tie"]].mean()
                scores = gene_mean.groupby("donor_id", observed=True).mean().mean()
                agreement, tie_rate = scores["correct"], scores["tie"]
            else:
                agreement = tie_rate = np.nan
            records.append(dict(model=run[0], seed=run[1], min_abs_observed_change=cutoff,
                                paired_donors_all=all_rows.donor_id.nunique(),
                                paired_gene_donor_all=len(all_rows[["gene_id", "donor_id"]].drop_duplicates()),
                                total_candidates=len(all_rows), observed_ties=int((obs <= TIE_EPSILON).sum()),
                                scored_candidates=len(kept), scored_donors=kept.donor_id.nunique(),
                                scored_genes=kept.gene_id.nunique(), direction_agreement=agreement,
                                predicted_tie_rate=tie_rate))
    return pd.DataFrame(records)


def _fmt(value: float) -> str:
    return f"{value:.4f}" if np.isfinite(value) else "NA"


def generate(source: Path, output: Path, splits: list[str], bootstrap: int, seed: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    text = ["# 转录本使用比例预测结果", "",
            "以下误差先在每个供者和组织内对可测基因取平均，再在每个组织内对供者取平均，最后给每个组织相同权重。模型分数对训练种子取平均。", ""]
    for split in splits:
        groups = _read(source / f"{split}_metrics.tsv.gz", RUN + GROUP + ["depth"] + METRICS)
        renal = _read(source / f"{split}_renal.tsv.gz", RENAL_COLUMNS)
        summary, by_seed, by_tissue = performance_tables(groups)
        differences = paired_jsd(groups, bootstrap, seed)
        kidney = renal_tables(renal, groups)
        for name, frame in [("model_summary", summary), ("by_seed", by_seed), ("by_tissue", by_tissue),
                            ("paired_jsd", differences), ("renal_direction", kidney)]:
            frame.to_csv(output / f"{split}_{name}.tsv", sep="\t", index=False, na_rep="NA",
                         float_format="%.9g")
        first = summary.iloc[0]
        label = {"validation": "验证集", "test": "测试集"}[split]
        text.extend([f"## {label}", "",
                     f"覆盖 {first.donors} 位供者、{first.tissues} 种组织、{first.genes} 个基因，"
                     f"共有 {first.groups} 组供者×组织×基因观测，训练种子数为 {first.seeds}。", "",
                     "| 模型 | JSD（越低越好） | 比例 MAE | 主转录本准确率 | JSD 种子间标准差 |",
                     "| --- | ---: | ---: | ---: | ---: |"])
        for row in summary.itertuples(index=False):
            text.append(f"| {row.model} | {_fmt(row.jsd)} | {_fmt(row.mae)} | {_fmt(row.top1)} | {_fmt(row.jsd_seed_sd)} |")
        text.extend(["", "下表以有序 GRU 的 JSD 减去对照模型的 JSD。负值代表有序 GRU 误差更低。"
                     "先对训练种子取平均，再对供者和基因各自独立抽取指数权重，同一个供者跨组织共享权重，"
                     f"每次重新计算组织等权均值。表中区间取 {bootstrap} 次配对重采样的 2.5% 和 97.5% 分位数。", "",
                     "| 对照模型 | JSD 差 | 95% 区间 |", "| --- | ---: | --- |"])
        for row in differences.itertuples(index=False):
            text.append(f"| {row.comparator} | {_fmt(row.delta_jsd)} | [{_fmt(row.ci_low)}, {_fmt(row.ci_high)}] |")
        text.append("")
        subgroup = kidney[(kidney.model == "gru") & (kidney.min_abs_observed_change == 0)]
        k = subgroup.iloc[0]
        if k.scored_candidates:
            text.append(f"肾皮质间质相对肾盂的变化方向，在 {k.scored_donors} 位配对供者的 "
                        f"{k.scored_genes} 个基因上可评分。GRU 在这些观测上的平均方向一致率为 "
                        f"{subgroup.direction_agreement.mean():.1%}。先在基因内对转录本平均，再对基因和供者逐层平均，"
                        f"最后对种子平均。观察到的零差异排除，预测为零变化计入分母。")
        else:
            text.append("本分区可用的肾组织配对变化不足，方向一致率为 NA。")
        text.extend(["", "肾组织方向表另列实测比例相差至少 10 个百分点时的结果。"
                     f"均匀分布和无组织标签 GRU 对两种组织给出相同预测，两处比例差的绝对值需在 "
                     f"{CONTROL_ROUNDOFF:.2g} 的单精度舍入容差内，方向记为并列。"
                     "解读时应同时考虑配对供者数、测序抽样波动和方向并列比例。", ""])
    (output / "summary.md").write_text("\n".join(text), encoding="utf-8")


def order_tables(original, control, output, splits, bootstrap, seed):
    models = ("gru", "gru_shuffled", "unordered")
    columns = RUN + GROUP + ["depth"] + METRICS
    output.mkdir(parents=True, exist_ok=True)
    for split in splits:
        name = f"{split}_metrics.tsv.gz"
        baseline = _read(original / name, columns)
        combined = pd.concat([baseline.loc[baseline.model.isin(("gru", "unordered"))],
                              _read(control / name, columns)], ignore_index=True)
        summary, by_seed, by_tissue = performance_tables(combined, models)
        pairs = paired_jsd(combined, bootstrap, seed, models)
        for label, frame in (("model_summary", summary), ("by_seed", by_seed),
                             ("by_tissue", by_tissue), ("paired_jsd", pairs)):
            frame.to_csv(output / f"{split}_{label}.tsv", sep="\t", index=False, float_format="%.9g")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/experiment"))
    parser.add_argument("--output", type=Path, help="Defaults to INPUT/report")
    parser.add_argument("--order-control", type=Path, help="Compare completed shuffled fits to original fits")
    parser.add_argument("--split", choices=["validation", "test", "both"], default="validation")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261201, help="Resampling seed")
    args = parser.parse_args()
    splits = ["validation", "test"] if args.split == "both" else [args.split]
    if args.order_control:
        order_tables(args.input, args.order_control, args.output or args.order_control / "report",
                     splits, args.bootstrap, args.seed)
    else:
        generate(args.input, args.output or args.input / "report", splits, args.bootstrap, args.seed)


if __name__ == "__main__":
    main()
