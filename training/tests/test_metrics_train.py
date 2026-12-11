import math

import pytest
import torch

from toymodel.metrics import dimensionality, norm_weighted_dimensionality, regime_metric
from toymodel.train import TrainConfig, lr_at, train


def polygon(k, r=1.0):
    a = torch.arange(k) * 2 * math.pi / k
    return r * torch.stack([a.cos(), a.sin()], dim=1)


@pytest.mark.parametrize("k", [3, 5, 8])
def test_regular_polygon_dimensionality_is_2_over_k(k):
    D = dimensionality(polygon(k))
    assert torch.allclose(D, torch.full((k,), 2 / k), atol=1e-5)


def test_orthogonal_vectors_have_dimension_one_and_antipodal_pair_half():
    assert torch.allclose(dimensionality(torch.eye(2)), torch.ones(2))
    assert torch.allclose(dimensionality(torch.tensor([[1.0, 0.0], [-1.0, 0.0]])), torch.full((2,), 0.5))


def test_zero_vectors_get_zero_dimension():
    V = torch.cat([polygon(4), torch.zeros(3, 2)])
    assert torch.all(dimensionality(V)[4:] == 0)


def test_regime_metric_separates_shape_from_cloud():
    shape = polygon(5)
    cloud = torch.randn(2_000, 2, generator=torch.Generator().manual_seed(0)) * 0.1
    assert norm_weighted_dimensionality(shape) == pytest.approx(0.4, abs=1e-5)
    assert norm_weighted_dimensionality(cloud) < 0.01
    assert regime_metric(shape, cloud)["frac_features"] > 0.95  # features form the shape
    assert regime_metric(cloud, shape)["frac_features"] < 0.05  # data points form the shape


def test_lr_schedule_warmup_then_cosine():
    cfg = TrainConfig(T=10, steps=1000, lr=1e-3, warmup_frac=0.05)
    assert lr_at(0, cfg) == pytest.approx(1e-3 / 50)
    assert lr_at(49, cfg) == pytest.approx(1e-3)
    assert lr_at(50, cfg) == pytest.approx(1e-3)
    assert lr_at(525, cfg) == pytest.approx(0.5e-3, rel=1e-3)
    assert lr_at(999, cfg) < 1e-6


def test_small_training_run_memorizes_and_reports_frames():
    cfg = TrainConfig(T=3, n=200, m=2, S=0.95, steps=1500, snapshot_every=500, n_test=200)
    result = train(cfg)
    assert result["train_loss"] < 0.2 < result["test_loss"]
    assert [f["step"] for f in result["frames"]] == [0, 500, 1000, 1500]
    assert len(result["W"]) == 2 and len(result["W"][0]) == 200
    assert len(result["H"]) == 2 and len(result["H"][0]) == 3
    assert result["frames"][-1]["train_loss"] == result["train_loss"]
