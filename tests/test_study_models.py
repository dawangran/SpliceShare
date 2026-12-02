import numpy as np
import pytest
import torch

from isoform_study.model import IsoformModel, MODELS
from isoform_study.train import scores


def inputs():
    features = torch.tensor([
        [[.1, .1, 0, .5], [.2, .3, .4, .5], [.6, .65, .3, .5], [.9, .9, 0, .5]],
        [[.15, .15, 0, .5], [.7, .7, 0, .5], [0, 0, 0, 0], [0, 0, 0, 0]],
        [[.1, .1, 0, .8], [.5, .6, .3, .8], [.9, .9, 0, .8], [0, 0, 0, 0]],
        [[.05, .05, 0, .8], [.25, .27, .2, .8], [.8, .8, 0, .8], [0, 0, 0, 0]]])
    types = torch.tensor([[0, 1, 1, 2], [0, 2, 0, 0], [0, 1, 2, 0], [0, 1, 2, 0]])
    return [features, types, torch.tensor([4, 2, 3, 3]), torch.tensor([0, 1]),
            torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1]), 2, 2]


@pytest.mark.parametrize("variant", MODELS)
def test_paths_normalize_within_gene_and_padding_is_ignored(variant):
    torch.manual_seed(17)
    model = IsoformModel(variant, 21)
    x = inputs()
    y = model(*x)
    torch.testing.assert_close(y.exp().view(2, 2).sum(dim=1), torch.ones(2))
    x[0][1, 2:] = -999
    x[1][1, 2:] = 1
    torch.testing.assert_close(y, model(*x))
    (-model(*x).sum()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


@pytest.mark.parametrize("variant", ["additive", "unordered"])
def test_order_free_heads_are_invariant_to_reordered_junctions(variant):
    m = IsoformModel(variant, 21)
    x = inputs()
    before = m(*x)
    x[0][0, [1, 2]] = x[0][0, [2, 1]]
    torch.testing.assert_close(m(*x), before)


def test_tissue_free_model_and_capacity_control():
    m = IsoformModel("gru_no_tissue", 21)
    x = inputs()
    before = m(*x)
    x[3] = 20 - x[3]
    torch.testing.assert_close(m(*x), before)
    parameters = lambda name: sum(p.numel() for p in IsoformModel(name, 21).parameters())
    assert parameters("gru") == 9507
    assert abs(parameters("gru") - parameters("unordered")) < 100


def test_metrics_handle_empirical_zeros_and_ties():
    jsd, mae, top = scores(np.array([[0., 1.], [.5, .5]]), np.array([.5, .5]))
    assert jsd[0] > 0
    np.testing.assert_allclose(jsd[1], 0)
    np.testing.assert_allclose(mae, [.5, 0])
    np.testing.assert_allclose(top, [.5, 1.])
