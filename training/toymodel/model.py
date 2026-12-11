"""The toy ReLU autoencoder.

    h  = W x                 W in R^(m x n)
    x' = ReLU(W^T h + b)     b in R^n
    L  = (1/T) sum_i || x_i - x'_i ||^2      (sum over features, mean over examples)

Only W and b are learned (the encoder and decoder share W).

Full-batch training at T = 10,000 and n = 10,000 needs every entry of the T x n
reconstruction in every step, because ReLU(W^T h + b) can be positive where x is zero.
That matrix is 400 MB in float32, so `loss_and_grads` walks over it in row blocks that
fit in cache and computes the gradients by hand in the same pass. `forward_dense` is the
plain reference implementation, and the unit tests check the two against each other and
against autograd.
"""

from __future__ import annotations

import math

import torch

from . import kernel
from .data import SparseBatch


class ToyModel:
    def __init__(self, n: int, m: int, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        bound = 1.0 / math.sqrt(n)  # same as nn.Linear(n, m)'s default weight init
        self.W = ((torch.rand(m, n, generator=g) * 2 - 1) * bound).requires_grad_(False)
        self.b = torch.zeros(n)
        self.n, self.m = n, m

    def parameters(self):
        return [self.W, self.b]

    # ----- reference implementation (dense, autograd-friendly) -----
    @staticmethod
    def forward_dense(W: torch.Tensor, b: torch.Tensor, x: torch.Tensor):
        """x: (T, n) -> (h: (T, m), x_hat: (T, n))."""
        h = x @ W.T
        x_hat = torch.relu(h @ W + b)
        return h, x_hat

    @staticmethod
    def loss_dense(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        return ((x - x_hat) ** 2).sum(dim=1).mean()

    # ----- fast sparse/chunked implementation -----
    def hidden(self, batch: SparseBatch) -> torch.Tensor:
        """h_i = W x_i for every example, shape (T, m)."""
        h = torch.zeros(batch.num, self.m)
        h.index_add_(0, batch.rows, batch.vals[:, None] * self.W.T[batch.cols])
        return h

    @torch.no_grad()
    def loss_and_grads(self, batch: SparseBatch, need_grads: bool = True, chunk_rows: int = 256,
                       ptr: torch.Tensor | None = None, use_kernel: bool | None = None):
        """Return (loss, gW, gb, h). Gradients are None when need_grads is False.

        Uses the fused numba kernel when available (use_kernel=None), else blocked PyTorch.
        """
        if ptr is None:
            ptr = batch.row_ptr()
        if use_kernel is None:
            use_kernel = kernel.AVAILABLE
        if use_kernel:
            return self._loss_and_grads_kernel(batch, need_grads, ptr)
        return self._loss_and_grads_torch(batch, need_grads, chunk_rows, ptr)

    def _loss_and_grads_kernel(self, batch: SparseBatch, need_grads: bool, ptr: torch.Tensor):
        h = self.hidden(batch)
        loss, gW_dec, gb, gh = kernel.decoder_pass(
            h.numpy(), self.W.numpy(), self.b.numpy(), ptr.numpy(), batch.cols.numpy(),
            batch.vals.numpy(), 2.0 / batch.num, need_grads)
        loss = float(loss / batch.num)
        if not need_grads:
            return loss, None, None, h
        gh = torch.from_numpy(gh)
        gWT_enc = torch.zeros(batch.n, self.m)
        gWT_enc.index_add_(0, batch.cols, batch.vals[:, None] * gh[batch.rows])
        return loss, torch.from_numpy(gW_dec) + gWT_enc.T, torch.from_numpy(gb), h

    def _loss_and_grads_torch(self, batch: SparseBatch, need_grads: bool, chunk_rows: int,
                              ptr: torch.Tensor):
        T, n = batch.num, batch.n
        W, b = self.W, self.b
        h = self.hidden(batch)
        scale = 2.0 / T
        loss = torch.zeros((), dtype=torch.float64)
        if need_grads:
            gW_dec = torch.zeros_like(W)
            gb = torch.zeros_like(b)
            gh = torch.empty_like(h)
        for a in range(0, T, chunk_rows):
            e = min(a + chunk_rows, T)
            lo, hi = int(ptr[a]), int(ptr[e])
            rr = batch.rows[lo:hi] - a
            cc = batch.cols[lo:hi]
            v = batch.vals[lo:hi]
            hc = h[a:e]
            z = torch.addmm(b, hc, W)  # (c, n) pre-activations
            z.relu_()  # now x_hat for this block
            # Loss: sum of x_hat^2 everywhere, then fix the entries where x != 0.
            flat = z.view(-1)
            r_nz = z[rr, cc]
            loss += torch.dot(flat, flat).double()
            loss += ((v - r_nz) ** 2 - r_nz ** 2).sum().double()
            if need_grads:
                # dL/dz = (2/T) (x_hat - x) * 1[z > 0]; x_hat = 0 wherever z <= 0.
                z.mul_(scale)
                z[rr, cc] = scale * (r_nz - v) * (r_nz > 0)
                gW_dec.addmm_(hc.T, z)
                gb += z.sum(dim=0)
                torch.mm(z, W.T, out=gh[a:e])
        loss = float(loss / T)
        if not need_grads:
            return loss, None, None, h
        # Encoder path: h = W x  =>  dL/dW[:, j] += sum_i x_ij * dL/dh_i
        gWT_enc = torch.zeros(n, self.m)
        gWT_enc.index_add_(0, batch.cols, batch.vals[:, None] * gh[batch.rows])
        gW = gW_dec + gWT_enc.T
        return loss, gW, gb, h
