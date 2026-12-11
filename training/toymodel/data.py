"""Sparse synthetic data.

Each example x in R^n has every feature independently nonzero with probability (1 - S);
nonzero values are uniform on (0, 1]. Each example is then scaled to unit L2 norm.
An example with no active features cannot be normalized, so it is redrawn.

Examples are stored sparsely (COO, sorted by row) because with n = 10,000 and
S = 0.999 only about 10 of the 10,000 entries of an example are nonzero.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SparseBatch:
    rows: torch.Tensor  # (nnz,) int64, sorted ascending
    cols: torch.Tensor  # (nnz,) int64
    vals: torch.Tensor  # (nnz,) float32
    num: int  # number of examples
    n: int  # number of features

    @property
    def nnz(self) -> int:
        return int(self.vals.numel())

    def row_ptr(self) -> torch.Tensor:
        """CSR-style offsets: entries of row i are [ptr[i], ptr[i+1])."""
        counts = torch.bincount(self.rows, minlength=self.num)
        ptr = torch.zeros(self.num + 1, dtype=torch.int64)
        ptr[1:] = torch.cumsum(counts, 0)
        return ptr

    def to_dense(self) -> torch.Tensor:
        x = torch.zeros(self.num, self.n, dtype=self.vals.dtype)
        x[self.rows, self.cols] = self.vals
        return x


def generate(num: int, n: int, S: float, seed: int = 0, chunk: int = 1024) -> SparseBatch:
    """Draw `num` unit-norm examples with feature sparsity S."""
    if not 0.0 <= S < 1.0:
        raise ValueError("S must be in [0, 1)")
    if num < 1 or n < 1:
        raise ValueError("num and n must be positive")
    p = 1.0 - S
    g = torch.Generator().manual_seed(seed)
    rows_l, cols_l = [], []
    for start in range(0, num, chunk):
        c = min(chunk, num - start)
        mask = torch.rand(c, n, generator=g) < p
        empty = (~mask.any(dim=1)).nonzero().flatten()
        while empty.numel() > 0:  # redraw examples with no active feature
            mask[empty] = torch.rand(empty.numel(), n, generator=g) < p
            empty = empty[~mask[empty].any(dim=1)]
        r, cidx = mask.nonzero(as_tuple=True)  # row-major, so rows stay sorted
        rows_l.append(r + start)
        cols_l.append(cidx)
    rows = torch.cat(rows_l)
    cols = torch.cat(cols_l)
    vals = 1.0 - torch.rand(rows.numel(), generator=g)  # uniform on (0, 1]
    sq = torch.zeros(num).index_add_(0, rows, vals * vals)
    vals = vals / sq.sqrt()[rows]
    return SparseBatch(rows=rows, cols=cols, vals=vals.float(), num=num, n=n)
