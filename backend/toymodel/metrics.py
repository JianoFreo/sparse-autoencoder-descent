"""Geometry metrics for feature vectors (columns of W) and data point vectors (h_i = W x_i)."""

from __future__ import annotations

import torch


def dimensionality(V: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-vector fractional dimensionality from the paper.

        D_i = ||v_i||^2 / sum_j (v_hat_i . v_j)^2

    V has shape (N, m). Because sum_j (v_hat_i . v_j)^2 = v_hat_i^T G v_hat_i with the m x m
    Gram matrix G = V^T V, this costs O(N m^2). Zero vectors get D = 0. Each D_i is in [0, 1].
    """
    V = V.double()
    sq = (V * V).sum(dim=1)
    G = V.T @ V
    quad = ((V @ G) * V).sum(dim=1)  # v_i^T G v_i = ||v_i||^2 * v_hat_i^T G v_hat_i
    D = torch.where(quad > eps, sq * sq / quad.clamp_min(eps), torch.zeros_like(sq))
    return D.float()


def norm_weighted_dimensionality(V: torch.Tensor) -> float:
    """Q = sum_i D_i ||v_i||^2 / sum_i ||v_i||^2, in [0, 1].

    The share of a set's squared norm held by vectors that own a direction of their own.
    A regular k-gon gives 2/k; a cloud of many small vectors, or a few large bundles of
    collinear vectors that share one direction, gives a value near 0.
    """
    V = V.double()
    sq = (V * V).sum(dim=1)
    tot = float(sq.sum())
    if tot <= 0:
        return 0.0
    return float((dimensionality(V).double() * sq).sum()) / tot


def regime_metric(features: torch.Tensor, data: torch.Tensor) -> dict:
    """How much of the model's geometry lives in features versus in training data points.

    features: (n, m) columns of W.  data: (T, m) hidden vectors h_i.
    frac_features = Q_f / (Q_f + Q_d): near 0 when the training points form the shape
    (memorization), near 1 when W's columns form it (generalization).

    Note: the plain sums of D_i are not used because each one comes out near m in both
    regimes, so their ratio says nothing.
    """
    qf = norm_weighted_dimensionality(features)
    qd = norm_weighted_dimensionality(data)
    return {
        "frac_features": qf / (qf + qd) if qf + qd > 0 else 0.5,
        "dim_features": qf,
        "dim_data": qd,
    }
