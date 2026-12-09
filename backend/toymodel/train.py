"""Full-batch AdamW training of the toy model on a fixed training set of T examples."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Callable

import torch

from .data import SparseBatch, generate
from .metrics import regime_metric
from .model import ToyModel


@dataclass
class TrainConfig:
    T: int
    n: int = 10_000
    m: int = 2
    S: float = 0.999
    steps: int = 50_000
    lr: float = 1e-3
    weight_decay: float = 1e-2
    warmup_frac: float = 0.05
    snapshot_every: int = 1_000
    n_test: int = 10_000
    seed: int = 0
    frame_top_k: int = 256  # feature columns kept per animation frame
    frame_max_points: int = 2_000  # data points kept per animation frame

    def key(self) -> str:
        return sweep_key(self.n, self.S, self.m, self.steps)


def sweep_key(n: int, S: float, m: int, steps: int) -> str:
    return f"n{n}_S{S:g}_m{m}_steps{steps}"


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup over warmup_frac of the steps, then cosine decay to zero."""
    warm = max(1, int(round(cfg.warmup_frac * cfg.steps)))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    progress = (step - warm) / max(1, cfg.steps - warm)
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def train_data_seed(cfg: TrainConfig) -> int:
    return cfg.seed * 1_000_003 + cfg.T


def test_data_seed(cfg: TrainConfig) -> int:
    return cfg.seed * 1_000_003 + 999_999_937  # the same test set for every T


def make_test_batch(cfg: TrainConfig) -> SparseBatch:
    return generate(cfg.n_test, cfg.n, cfg.S, seed=test_data_seed(cfg))


def _sig(t: torch.Tensor, digits: int = 4) -> list:
    """Round to `digits` significant figures and return nested Python lists (compact JSON)."""
    fmt = f"{{:.{digits}g}}"
    flat = [float(fmt.format(v)) for v in t.flatten().tolist()]
    if t.dim() == 1:
        return flat
    cols = t.shape[-1]
    return [flat[i * cols:(i + 1) * cols] for i in range(t.shape[0])]


class Stopped(Exception):
    pass


def train(cfg: TrainConfig, test_batch: SparseBatch | None = None,
          progress: Callable[[dict], None] | None = None,
          should_stop: Callable[[], bool] | None = None) -> dict:
    """Train one model and return a JSON-ready result (final geometry + animation frames)."""
    t0 = time.time()
    batch = generate(cfg.T, cfg.n, cfg.S, seed=train_data_seed(cfg))
    if test_batch is None:
        test_batch = make_test_batch(cfg)
    ptr, test_ptr = batch.row_ptr(), test_batch.row_ptr()
    model = ToyModel(cfg.n, cfg.m, seed=cfg.seed)
    W, b = model.W, model.b
    opt = torch.optim.AdamW([
        {"params": [W], "weight_decay": cfg.weight_decay},
        {"params": [b], "weight_decay": 0.0},  # no decay on the bias
    ], lr=cfg.lr, fused=True)

    g = torch.Generator().manual_seed(cfg.seed)
    frame_h_idx = torch.randperm(cfg.T, generator=g)[: cfg.frame_max_points].sort().values
    frames = []

    def snapshot(step: int, train_loss: float, h: torch.Tensor) -> dict:
        test_loss, _, _, _ = model.loss_and_grads(test_batch, need_grads=False, ptr=test_ptr)
        metric = regime_metric(W.T, h)
        norms = W.norm(dim=0)
        top = torch.argsort(norms, descending=True)[: cfg.frame_top_k]
        frame = {
            "step": step,
            "train_loss": train_loss,
            "test_loss": test_loss,
            **metric,
            "feat_idx": top.tolist(),
            "W": _sig(W[:, top]),
            "H": _sig(h[frame_h_idx].T),
        }
        frames.append(frame)
        if progress is not None:
            progress({k: frame[k] for k in ("step", "train_loss", "test_loss", "frac_features")}
                     | {"total_steps": cfg.steps, "elapsed": time.time() - t0})
        return frame

    for step in range(cfg.steps):
        if should_stop is not None and step % 100 == 0 and should_stop():
            raise Stopped()
        loss, gW, gb, h = model.loss_and_grads(batch, ptr=ptr)
        if step % cfg.snapshot_every == 0:
            snapshot(step, loss, h)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg)
        W.grad, b.grad = gW, gb
        opt.step()

    train_loss, _, _, h = model.loss_and_grads(batch, need_grads=False, ptr=ptr)
    last = snapshot(cfg.steps, train_loss, h)

    return {
        "config": asdict(cfg),
        "T": cfg.T,
        "train_loss": train_loss,
        "test_loss": last["test_loss"],
        **{k: last[k] for k in last if k.startswith(("frac_", "dim_"))},
        "W": _sig(W),  # m lists of n numbers
        "b": _sig(b),
        "H": _sig(h.T),  # m lists of T numbers
        "frame_h_idx": frame_h_idx.tolist(),
        "frames": frames,
        "seconds": time.time() - t0,
    }
