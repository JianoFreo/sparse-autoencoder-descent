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


def _stats(V: torch.Tensor, prefix: str) -> dict:
    V = V.double()
    sq = (V * V).sum(dim=1)
    D = dimensionality(V).double()
    tot = sq.sum().clamp_min(1e-30)
    return {
        f"dim_{prefix}_sum": float(D.sum()),
        f"dim_{prefix}_wmean": float((D * sq).sum() / tot),
        f"dim_{prefix}_max": float(D.max()),
        f"dim_{prefix}_pr": float(tot ** 2 / (sq * sq).sum().clamp_min(1e-30)),
        f"dim_{prefix}_maxnorm": float(sq.max().sqrt()),
    }


def regime_metric(features: torch.Tensor, data: torch.Tensor) -> dict:
    out = _stats(features, "f") | _stats(data, "d")
    out["frac_features"] = out["dim_f_sum"] / max(1e-12, out["dim_f_sum"] + out["dim_d_sum"])
    return out
