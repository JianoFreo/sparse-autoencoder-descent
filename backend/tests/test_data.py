import pytest
import torch

from toymodel.data import generate


def test_shapes_and_sorted_rows():
    b = generate(200, 500, 0.98, seed=0)
    assert b.num == 200 and b.n == 500
    assert b.rows.shape == b.cols.shape == b.vals.shape
    assert torch.all(b.rows[1:] >= b.rows[:-1])
    assert b.cols.min() >= 0 and b.cols.max() < 500


def test_unit_norm_and_positive_values():
    x = generate(300, 400, 0.97, seed=1).to_dense()
    assert torch.allclose(x.norm(dim=1), torch.ones(300), atol=1e-5)
    assert torch.all(x >= 0)


def test_no_empty_examples_even_when_very_sparse():
    # With n * (1 - S) = 0.1 expected active features, ~90% of first draws are empty.
    b = generate(500, 100, 0.999, seed=2)
    assert torch.bincount(b.rows, minlength=500).min() >= 1


def test_sparsity_matches_S():
    n, S = 10_000, 0.999
    b = generate(2_000, n, S, seed=3)
    mean_active = b.nnz / b.num
    assert mean_active == pytest.approx(n * (1 - S), rel=0.05)


def test_values_before_normalization_are_uniform():
    # A single active feature normalizes to exactly 1; with two, the ratio of the
    # smaller to the larger value should be uniform-like (mean of min/max of 2 U(0,1) = 1/2).
    b = generate(20_000, 2, 0.5, seed=4)
    x = b.to_dense()
    both = x[(x > 0).all(dim=1)]
    ratio = both.min(dim=1).values / both.max(dim=1).values
    assert ratio.mean().item() == pytest.approx(0.5, abs=0.02)


def test_deterministic_given_seed():
    a, b = generate(50, 300, 0.95, seed=7), generate(50, 300, 0.95, seed=7)
    c = generate(50, 300, 0.95, seed=8)
    assert torch.equal(a.to_dense(), b.to_dense())
    assert not torch.equal(a.to_dense(), c.to_dense())


def test_row_ptr():
    b = generate(40, 100, 0.9, seed=5)
    ptr = b.row_ptr()
    assert ptr[0] == 0 and ptr[-1] == b.nnz
    for i in range(b.num):
        assert torch.all(b.rows[ptr[i]:ptr[i + 1]] == i)


@pytest.mark.parametrize("S", [-0.1, 1.0])
def test_rejects_bad_sparsity(S):
    with pytest.raises(ValueError):
        generate(10, 10, S)
