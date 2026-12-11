"""Writes fixture_m2.txt and fixture_m3.txt: reference values from the Python model for parity.rs.

    training/.venv/Scripts/python trainer/tests/make_fixture.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "training"))

import toymodel  # noqa: E402, F401
import torch  # noqa: E402
from toymodel.data import generate  # noqa: E402
from toymodel.metrics import regime_metric  # noqa: E402
from toymodel.model import ToyModel  # noqa: E402
from toymodel.train import TrainConfig, lr_at  # noqa: E402

# n is above the tile size (512) and not a multiple of 4, so every code path runs.
T, N, S, STEPS, TRAIN = 24, 1030, 0.99, 400, 100

for m in (2, 3):
    batch = generate(T, N, S, seed=5)
    model = ToyModel(N, m, seed=1)
    with torch.no_grad():
        model.W *= 20  # large enough that the ReLU and the interference terms matter
    cfg = TrainConfig(T=T, n=N, m=m, S=S, steps=STEPS)
    lines = []

    def put(name, t):
        t = torch.as_tensor(t).flatten()
        fmt = "{:d}" if not t.is_floating_point() else "{:.9g}"
        lines.append(name + " " + " ".join(fmt.format(v) for v in t.tolist()))

    put("ptr", batch.row_ptr())
    put("cols", batch.cols)
    put("vals", batch.vals)
    put("w0", model.W)
    loss, gW, gb, h = model.loss_and_grads(batch, use_kernel=False)
    put("loss0", torch.tensor([loss], dtype=torch.float64))
    put("gw0", gW)
    put("gb0", gb)
    metric = regime_metric(model.W.T, h)
    put("metric0", torch.tensor([metric["frac_features"], metric["dim_features"], metric["dim_data"]]))
    opt = torch.optim.AdamW([{"params": [model.W], "weight_decay": cfg.weight_decay},
                             {"params": [model.b], "weight_decay": 0.0}], lr=cfg.lr, fused=True)
    for step in range(TRAIN):
        _, gW, gb, _ = model.loss_and_grads(batch, use_kernel=False)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg)
        model.W.grad, model.b.grad = gW, gb
        opt.step()
    put("w1", model.W)
    put("b1", model.b)
    put("loss1", torch.tensor([model.loss_and_grads(batch, need_grads=False, use_kernel=False)[0]],
                              dtype=torch.float64))
    (HERE / f"fixture_m{m}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
