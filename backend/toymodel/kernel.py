"""Fused CPU kernel for the decoder half of the loss and its gradients (optional, needs numba).

For every example i and feature j it forms z_ij = b_j + sum_k h_ik W_kj once, and in the
same pass accumulates the loss, dL/dW (decoder path), dL/db and dL/dh. The T x n matrix is
never stored, which makes a full-batch step at T = n = 10,000 several times faster than the
blocked PyTorch path in model.py. Both paths compute exactly the same function; the tests
check them against each other.
"""

from __future__ import annotations

import numpy as np

try:
    import numba
    from numba import njit, prange

    AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when numba is missing
    AVAILABLE = False


if AVAILABLE:

    @njit(parallel=True, fastmath=True, cache=True)
    def _decoder_pass(h, W, b, ptr, cols, vals, scale, nblocks, need_grads):
        T, m = h.shape
        n = W.shape[1]
        accW = np.zeros((nblocks, m, n), dtype=np.float32)
        accb = np.zeros((nblocks, n), dtype=np.float32)
        gh = np.zeros((T, m), dtype=np.float32)
        loss_parts = np.zeros(nblocks, dtype=np.float64)
        for blk in prange(nblocks):
            r0 = blk * T // nblocks
            r1 = (blk + 1) * T // nblocks
            aW = accW[blk]
            ab = accb[blk]
            L = 0.0
            for i in range(r0, r1):
                # Dense pass: treat x_i as zero everywhere.
                if m == 2:
                    h0 = h[i, 0]
                    h1 = h[i, 1]
                    s0 = np.float32(0.0)
                    s1 = np.float32(0.0)
                    for j in range(n):
                        z = b[j] + h0 * W[0, j] + h1 * W[1, j]
                        zp = z if z > 0 else np.float32(0.0)
                        L += zp * zp
                        if need_grads:
                            g = scale * zp
                            ab[j] += g
                            aW[0, j] += h0 * g
                            aW[1, j] += h1 * g
                            s0 += g * W[0, j]
                            s1 += g * W[1, j]
                    gh[i, 0] = s0
                    gh[i, 1] = s1
                elif m == 3:
                    # Same as m == 2, unrolled by hand: the generic loop below is ~5x slower.
                    h0 = h[i, 0]
                    h1 = h[i, 1]
                    h2 = h[i, 2]
                    s0 = np.float32(0.0)
                    s1 = np.float32(0.0)
                    s2 = np.float32(0.0)
                    for j in range(n):
                        z = b[j] + h0 * W[0, j] + h1 * W[1, j] + h2 * W[2, j]
                        zp = z if z > 0 else np.float32(0.0)
                        L += zp * zp
                        if need_grads:
                            g = scale * zp
                            ab[j] += g
                            aW[0, j] += h0 * g
                            aW[1, j] += h1 * g
                            aW[2, j] += h2 * g
                            s0 += g * W[0, j]
                            s1 += g * W[1, j]
                            s2 += g * W[2, j]
                    gh[i, 0] = s0
                    gh[i, 1] = s1
                    gh[i, 2] = s2
                else:
                    for j in range(n):
                        z = b[j]
                        for k in range(m):
                            z += h[i, k] * W[k, j]
                        zp = z if z > 0 else np.float32(0.0)
                        L += zp * zp
                        if need_grads:
                            g = scale * zp
                            ab[j] += g
                            for k in range(m):
                                aW[k, j] += h[i, k] * g
                                gh[i, k] += g * W[k, j]
                # Correction at the few entries where x_ij != 0:
                # loss term (v - r)^2 instead of r^2, gradient scale*(r - v) instead of scale*r.
                for p in range(ptr[i], ptr[i + 1]):
                    j = cols[p]
                    v = vals[p]
                    z = b[j]
                    for k in range(m):
                        z += h[i, k] * W[k, j]
                    r = z if z > 0 else np.float32(0.0)
                    L += (v - r) * (v - r) - r * r
                    if need_grads and r > 0:
                        g = -scale * v
                        ab[j] += g
                        for k in range(m):
                            aW[k, j] += h[i, k] * g
                            gh[i, k] += g * W[k, j]
            loss_parts[blk] = L
        gW = np.zeros((m, n), dtype=np.float32)
        gb = np.zeros(n, dtype=np.float32)
        if need_grads:
            for blk in range(nblocks):
                gW += accW[blk]
                gb += accb[blk]
        return loss_parts.sum(), gW, gb, gh

    def decoder_pass(h, W, b, ptr, cols, vals, scale, need_grads=True):
        # One block per thread for large T; fewer for tiny T so we don't zero idle accumulators.
        nblocks = max(1, min((h.shape[0] + 15) // 16, numba.get_num_threads()))
        return _decoder_pass(h, W, b, ptr, cols, vals, np.float32(scale), nblocks, need_grads)
