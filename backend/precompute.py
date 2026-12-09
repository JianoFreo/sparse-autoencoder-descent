"""Precompute the training-set-size sweep and cache it as JSON for the web app.

    python precompute.py --n 10000 --S 0.999            # the default sweep (m = 2)
    python precompute.py --n 10000 --S 0.999 --m 3      # same sweep with a 3D hidden space
    python precompute.py --grid                          # S in {0.99, 0.999, 0.9999} x m in {2, 3}
    python precompute.py --steps 5000                    # quick, rougher version for testing

Results already on disk are skipped, so an interrupted run can be restarted.
Use --force to retrain them.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import toymodel  # noqa: F401  (sets the OpenMP workaround before torch loads)
from toymodel import storage
from toymodel.train import TrainConfig, make_test_batch, sweep_key, train

GRID_S = (0.99, 0.999, 0.9999)
GRID_M = (2, 3)


def t_values(t_min: int, t_max: int, num: int) -> list[int]:
    return sorted({int(round(v)) for v in np.geomspace(t_min, t_max, num)})


def run_sweep(args, S: float, m: int) -> None:
    key = sweep_key(args.n, S, m, args.steps)
    sweep_dir = storage.SWEEPS_DIR / key
    Ts = t_values(args.T_min, args.T_max, args.num_T)
    meta = {"key": key, "n": args.n, "S": S, "m": m, "steps": args.steps, "T_values": Ts,
            "n_test": args.n_test, "seed": args.seed}
    done = {r["T"] for r in (storage.load_index(sweep_dir) or {}).get("results", [])}
    print(f"== sweep {key}: T = {Ts}", flush=True)
    base = TrainConfig(T=Ts[0], n=args.n, m=m, S=S, steps=args.steps, seed=args.seed,
                       n_test=args.n_test, snapshot_every=args.snapshot_every)
    test_batch = make_test_batch(base)
    for T in Ts:
        if T in done and not args.force:
            print(f"   T={T:>6}: cached, skipping", flush=True)
            continue
        cfg = TrainConfig(**{**base.__dict__, "T": T})
        t0 = time.time()
        result = train(cfg, test_batch=test_batch)
        storage.save_sweep_result(sweep_dir, meta, result)
        print(f"   T={T:>6}: train {result['train_loss']:.4f}  test {result['test_loss']:.4f}  "
              f"feature share {result['frac_features']:.2f}  ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=10_000, help="number of features")
    p.add_argument("--S", type=float, default=0.999, help="sparsity: P(feature is zero)")
    p.add_argument("--m", type=int, default=2, choices=(2, 3), help="hidden dimensions")
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--snapshot-every", type=int, default=1_000)
    p.add_argument("--T-min", type=int, default=3)
    p.add_argument("--T-max", type=int, default=10_000)
    p.add_argument("--num-T", type=int, default=15)
    p.add_argument("--n-test", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grid", action="store_true", help="run every S in %s for every m in %s" % (GRID_S, GRID_M))
    p.add_argument("--force", action="store_true", help="retrain results that are already cached")
    args = p.parse_args()
    if args.grid:
        for m in GRID_M:
            for S in GRID_S:
                run_sweep(args, S, m)
    else:
        run_sweep(args, args.S, args.m)


if __name__ == "__main__":
    main()
