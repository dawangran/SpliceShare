import pandas as pd
import pytest

from isoform_study.revision_diagnostics import SEEDS, order_diagnostics, score_renal_changes


def test_renal_direction_ties_boundary_and_equal_gene_weights():
    # Non-ties: gene A is 1/2 correct, gene B is entirely wrong with a tied prediction.
    data = pd.DataFrame({'gene_id': ['A', 'A', 'A', 'B'],
                         'observed': [0.10 - 1e-14, -0.10, 1e-7, 0.01],
                         'predicted': [0.20, 0.20, 0.0, 1e-7]})
    data = data.assign(seed=17, model='gru', donor_id='donor')
    result = score_renal_changes(data).set_index(['model', 'subset'])
    main = result.loc[('gru', 'non_tie')]
    assert (main.genes, main.candidates, main.predicted_ties) == (2, 3, 1)
    assert main.direction_agreement == pytest.approx(0.25)
    assert result.loc[('gru', 'abs_ge_0.10'), 'direction_agreement'] == pytest.approx(0.5)
    assert pd.isna(result.loc[('gru', 'all'), 'direction_agreement'])
    assert result.loc[('gru', 'all'), 'observed_ties'] == 1
    assert result.loc[('random_orientation', 'non_tie'), 'direction_agreement'] == pytest.approx(0.25)
    assert result.loc[('zero_change', 'non_tie'), 'direction_agreement'] == 0
    assert result.loc[('zero_change', 'non_tie'), 'mae_change'] == pytest.approx((0.10 + 0.01) / 2)


def test_gene_direction_averages_donors_within_tissue_and_counts_exact_ties():
    records = []
    for gene, runs in {'a': [('brain', 'd1', .25), ('brain', 'd2', .25), ('lung', 'd3', -.375)],
                       'b': [('brain', 'd1', 0.)], 'c': [('lung', 'd3', .125)]}.items():
        for tissue, donor, delta in runs:
            for seed in SEEDS:
                for model, value in [('gru', .5 + delta), ('gru_shuffled', .5)]:
                    records.append((gene, tissue, donor, seed, model, 50, value))
    data = pd.DataFrame(records, columns=['gene_id','tissue','donor_id','seed','model','depth','jsd'])
    summaries, genes = order_diagnostics(data, 'ENCODE_test')
    assert genes.set_index('gene_id').loc['a', 'mean_delta_jsd'] == pytest.approx(-.0625)
    assert [summaries[0][k] for k in ('ordered_lower', 'tied', 'ordered_higher')] == [1, 1, 1]
    with pytest.raises(ValueError, match='incomplete paired'):
        order_diagnostics(data.iloc[:-1], 'ENCODE_test')
