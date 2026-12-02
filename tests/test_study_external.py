import pandas as pd
import numpy as np
import pytest
from types import SimpleNamespace

from isoform_study.external import check_weights, match_catalogue, pool_counts, read_counts


def test_whole_gene_catalogue_match_requires_versions_aliases_and_no_extras(tmp_path):
    genes = pd.DataFrame({'gene_id': ['g1.2', 'g2', 'g3', 'g4'], 'chromosome': ['chr22'] * 4,
                          'start': [0, 2, 4, 6], 'stop': [2, 4, 6, 8]})
    panel = pd.DataFrame({'aliases': ['a.1,b.1', 'c.1', 'd.1', 'e.1', 'f.1', 'g.1', 'h.1', 'i.1']})
    outside = pd.DataFrame({'gene_id': ['g1.1'] * 3 + ['g2'] * 3 + ['g3'] * 2 + ['g4'],
                            'transcript_id': ['a.1', 'b.1', 'c.1', 'd.1', 'e.1', 'x.1', 'f.1', 'g.2', 'h.1'],
                            's1': [2, 3, 0, 1, 1, 0, 0, 0, 1], 's2': [3, 0, 4, 0, 0, 0, 0, 0, 1],
                            's3': [1, 2, 3, 0, 0, 0, 0, 0, 1]})
    path = tmp_path / 'counts.tsv'
    outside.to_csv(path, sep='\t', index=False)
    outside = read_counts(path, ['s1', 's2', 's3'], {'g1', 'g2', 'g3', 'g4'})
    matched, audit = match_catalogue(genes, panel, outside)
    assert matched.gene_id.tolist() == ['g1.2']
    assert audit.missing_transcripts.tolist() == [0, 0, 1, 1]
    assert audit.extra_transcripts.tolist() == [0, 1, 1, 0]
    samples = pd.DataFrame({'sample_id': ['s1', 's2', 's3'], 'donor_id': ['P', 'P', 'Q'],
                            'tissue': ['liver', 'liver', 'unknown']})
    counts, units = pool_counts(panel, outside, samples)
    assert units.donor_id.tolist() == ['P', 'Q']
    np.testing.assert_array_equal(counts[:2].toarray(), [[8, 3], [4, 3]])


@pytest.mark.parametrize('counts', [[1, 0.1], [1, None], [1, -1]])
def test_reject_invalid_raw_counts(tmp_path, counts):
    path = tmp_path / 'counts.tsv'
    pd.DataFrame({'gene_id': ['g', 'g'], 'transcript_id': ['x.1', 'y.1'],
                  'library': counts}).to_csv(path, sep='\t', index=False)
    with pytest.raises(ValueError, match='finite nonnegative integers'):
        read_counts(path, ['library'], {'g'})


def test_preflight_identifies_missing_seed_before_loading_counts(tmp_path):
    args = SimpleNamespace(experiment=tmp_path, order_control=None)
    path = tmp_path / 'fits' / '17' / 'gru_no_tissue' / 'weights.pt'
    path.parent.mkdir(parents=True)
    path.touch()
    with pytest.raises(FileNotFoundError, match=r'gru_no_tissue, seed 29'):
        check_weights(args, matched_labels=False)
