import pytest
import torch

from toymodel import kernel
from toymodel.data import generate
from toymodel.model import ToyModel

PATHS = [False] + ([True] if kernel.AVAILABLE else [])


def _model(n, m, seed=0):
    model = ToyModel(n, m, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    # Move away from init so that ReLU is active on a mix of entries.
    model.W += 0.3 * torch.randn(m, n, generator=g)
    model.b += 0.05 * torch.randn(n, generator=g) - 0.05
    return model


def test_init_matches_linear_default():
    model = ToyModel(10_000, 2)
    assert model.W.shape == (2, 10_000) and model.b.shape == (10_000,)
    assert model.W.abs().max() <= 1 / 100 and torch.all(model.b == 0)


def test_forward_dense_matches_formula():
    torch.manual_seed(0)
    W, b, x = torch.randn(2, 7), torch.randn(7), torch.rand(4, 7)
    h, x_hat = ToyModel.forward_dense(W, b, x)
    for i in range(4):
        hi = W @ x[i]
        assert torch.allclose(h[i], hi, atol=1e-6)
        assert torch.allclose(x_hat[i], torch.clamp(W.T @ hi + b, min=0), atol=1e-6)
    assert torch.all(x_hat >= 0)


def test_loss_is_sum_over_features_mean_over_examples():
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    x_hat = torch.tensor([[0.5, 0.5], [0.0, 0.0]])
    assert ToyModel.loss_dense(x, x_hat).item() == pytest.approx(((0.25 + 0.25) + 1.0) / 2)


def test_zero_model_loss_is_one_on_unit_norm_data():
    b = generate(100, 300, 0.95, seed=0)
    model = ToyModel(300, 2)
    model.W.zero_()
    loss, *_ = model.loss_and_grads(b, use_kernel=False)
    assert loss == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("use_kernel", PATHS)
@pytest.mark.parametrize("m", [2, 3])
def test_hidden_matches_dense(use_kernel, m):
    b = generate(30, 200, 0.95, seed=1)
    model = _model(200, m)
    _, _, _, h = model.loss_and_grads(b, use_kernel=use_kernel)
    assert torch.allclose(h, b.to_dense() @ model.W.T, atol=1e-5)


@pytest.mark.parametrize("use_kernel", PATHS)
@pytest.mark.parametrize("m", [2, 3])
@pytest.mark.parametrize("chunk_rows", [1, 7, 1000])
def test_loss_and_grads_match_autograd(use_kernel, m, chunk_rows):
    b = generate(53, 300, 0.95, seed=2)
    model = _model(300, m)
    W = model.W.clone().requires_grad_(True)
    bias = model.b.clone().requires_grad_(True)
    x = b.to_dense()
    _, x_hat = ToyModel.forward_dense(W, bias, x)
    ref = ToyModel.loss_dense(x, x_hat)
    ref.backward()
    loss, gW, gb, _ = model.loss_and_grads(b, chunk_rows=chunk_rows, use_kernel=use_kernel)
    assert loss == pytest.approx(ref.item(), rel=1e-5)
    assert torch.allclose(gW, W.grad, atol=1e-6)
    assert torch.allclose(gb, bias.grad, atol=1e-6)


@pytest.mark.parametrize("use_kernel", PATHS)
def test_eval_mode_returns_no_grads(use_kernel):
    b = generate(10, 100, 0.9, seed=3)
    loss, gW, gb, h = _model(100, 2).loss_and_grads(b, need_grads=False, use_kernel=use_kernel)
    assert gW is None and gb is None and h.shape == (10, 2) and loss > 0
