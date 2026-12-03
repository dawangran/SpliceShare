"""Reconstruct donor-level renal changes and locus-level order contrasts from held-out predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .report import GROUP, REGIONS, RUN, TIE_EPSILON, _check_balanced


SEEDS = {17, 29, 43}
ORDERED, SHUFFLED = 'gru', 'gru_shuffled'


def renal_changes(rows):
    """Match both measured regions of a donor and gene before computing cortex minus pelvis."""
    keys = ['donor_id', 'gene_id', 'transcript_id']
    _check_balanced(rows, [*keys, 'tissue'], ['observed', 'depth'], models=['gru', 'additive'])
    if set(rows.seed) != SEEDS or set(rows.tissue) != set(REGIONS) or rows.depth.min() < 20:
        raise ValueError('Unexpected renal test panel, depth or fit seeds')
    if not np.isfinite(rows[['observed', 'predicted']]).all().all():
        raise ValueError('Invalid renal fractions')
    eligible = rows.groupby(['donor_id', 'gene_id']).tissue.transform('nunique').eq(2)
    paired = rows.loc[eligible].pivot(index=[*RUN, *keys], columns='tissue', values=['observed', 'predicted'])
    if paired.empty or paired.isna().any().any():
        raise ValueError('Each paired donor–gene needs matching candidate paths in both regions')
    return (paired.xs(REGIONS[1], level='tissue', axis=1) - paired.xs(REGIONS[0], level='tissue', axis=1)).reset_index()


def score_renal_changes(changes):
    records = []
    for (model, seed, donor), pairs in changes.groupby([*RUN, 'donor_id']):
        obs, pred = pairs.observed, pairs.predicted
        observed_tie = obs.abs().le(TIE_EPSILON)
        variants = [model] if model != ORDERED else [model, 'zero_change', 'random_orientation']
        for variant in variants:
            predicted = pred * 0 if variant == 'zero_change' else pred
            tie = predicted.abs().le(TIE_EPSILON)
            correct = (~tie & (np.sign(predicted) == np.sign(obs))).astype(float)
            abs_error = (predicted - obs).abs()
            if variant == 'random_orientation':
                # Exact expectation for assigning the whole predicted gene-change vector either sign.
                correct = (~tie).astype(float) / 2
                abs_error = (abs_error + (-predicted - obs).abs()) / 2
            values = pd.DataFrame({'gene_id': pairs.gene_id, 'direction_agreement': correct,
                                   'predicted_tie_rate': tie, 'mae_change': abs_error})
            subsets = {'all': obs.notna(), 'non_tie': ~observed_tie, 'abs_ge_0.10': obs.abs().ge(0.10 - 1e-12)}
            for label, keep in subsets.items():
                selected = values.loc[keep]
                # Within donor: equal candidate weight in a gene, equal weight to retained genes.
                macro = selected.groupby('gene_id')[['direction_agreement', 'predicted_tie_rate', 'mae_change']].mean().mean()
                records.append(dict(model=variant, seed=seed, donor_id=donor, subset=label,
                                    genes=selected.gene_id.nunique(), candidates=len(selected),
                                    observed_positive=int((keep & (obs > TIE_EPSILON)).sum()),
                                    observed_negative=int((keep & (obs < -TIE_EPSILON)).sum()),
                                    observed_ties=int((keep & observed_tie).sum()),
                                    predicted_ties=int((keep & tie).sum()),
                                    direction_agreement=macro.direction_agreement if label != 'all' else np.nan,
                                    predicted_tie_rate=macro.predicted_tie_rate, mae_change=macro.mae_change))
    return pd.DataFrame(records)


def order_diagnostics(rows, panel):
    _check_balanced(rows, GROUP, ['depth'], models=[ORDERED, SHUFFLED])
    if set(rows.seed) != SEEDS or not np.isfinite(rows.jsd).all():
        raise ValueError('Incomplete fit seeds or nonfinite JSD')
    paired = rows.pivot(index=[*GROUP, 'seed'], columns='model', values='jsd')
    per_unit = (paired[ORDERED] - paired[SHUFFLED]).groupby(level=GROUP).mean()
    per_locus = per_unit.groupby(level=['gene_id', 'tissue']).mean().groupby(level='gene_id').mean()
    def tally(values, donor, observations):
        return dict(panel=panel, donor_id=donor, genes=len(values), gene_donor_tissue=observations,
                    ordered_lower=int((values < 0).sum()), tied=int((values == 0).sum()),
                    ordered_higher=int((values > 0).sum()), median_gene_delta_jsd=values.median())
    records = [tally(per_locus, 'all_donors', len(per_unit))]
    if panel == 'GTEx_lung':
        for donor, a in per_unit.groupby(level='donor_id'):
            records.append(tally(a, donor, len(a)))
    locus_rows = per_locus.rename('mean_delta_jsd').to_frame()
    locus_rows.insert(0, 'panel', panel)
    locus_rows['gene_donor_tissue'] = per_unit.groupby(level='gene_id').size()
    locus_rows['tissues'] = per_unit.reset_index().groupby('gene_id').tissue.nunique()
    return records, locus_rows.reset_index()


def write_diagnostics(results, output):
    base, control, external = (results / name for name in ['experiment', 'order_control', 'external_gtex_v9'])
    renal = pd.read_csv(base / 'test_renal.tsv.gz', sep='\t')
    scored = score_renal_changes(renal_changes(renal.loc[renal.model.isin(['gru', 'additive'])]))
    columns = [*RUN, *GROUP, 'depth', 'jsd']
    ordered = pd.read_csv(base / 'test_metrics.tsv.gz', sep='\t', usecols=columns)
    shuffled = pd.read_csv(control / 'test_metrics.tsv.gz', sep='\t', usecols=columns)
    internal = pd.concat([ordered.loc[ordered.model.eq(ORDERED)], shuffled], ignore_index=True)
    lung = pd.read_csv(external / 'metrics.tsv.gz', sep='\t', usecols=columns)
    external_rows = lung.loc[lung.tissue.eq('lung') & lung.model.isin([ORDERED, SHUFFLED])]
    intr, internal_genes = order_diagnostics(internal, 'ENCODE_test')
    ext, external_genes = order_diagnostics(external_rows, 'GTEx_lung')
    shared = set(internal_genes.gene_id) & set(external_genes.gene_id)
    gene_table = pd.concat([internal_genes, external_genes], ignore_index=True)
    gene_table['measured_in_both_panels'] = gene_table.gene_id.isin(shared)
    loci = pd.DataFrame(intr + ext)
    loci['genes_measured_in_both_panels'] = pd.array(
        [len(shared) if d == 'all_donors' else None for d in loci.donor_id], dtype='Int64')
    output.mkdir(parents=True, exist_ok=True)
    for filename, frame in [('renal_donor_diagnostics.tsv', scored), ('order_locus_diagnostics.tsv', loci),
                            ('order_gene_deltas.tsv', gene_table)]:
        frame.to_csv(output / filename, sep='\t', index=False, float_format='%.12g')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--output', type=Path, default=Path('results/diagnostics'))
    args = parser.parse_args()
    write_diagnostics(args.results, args.output)
