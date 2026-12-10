"""Cache layout for precomputed sweeps. The web app fetches these files directly.

    data/sweeps.json                      every sweep's index.json, in one list
    data/sweeps/<key>/index.json          sweep config + one summary row per T
    data/sweeps/<key>/T<T>.json           final geometry for one T (W columns, hidden vectors)
    data/sweeps/<key>/T<T>_frames.json    training snapshots for the "Animate training" view

key = n<n>_S<S>_m<m>_steps<steps>, for example n10000_S0.999_m2_steps50000.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("TOYMODEL_DATA_DIR", REPO_DIR / "frontend" / "public" / "data"))
SWEEPS_DIR = DATA_DIR / "sweeps"

SUMMARY_KEYS = ("T", "train_loss", "test_loss", "frac_features", "dim_features", "dim_data", "seconds")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)  # atomic, so an interrupted run never leaves a half-written file


def split_result(result: dict) -> tuple[dict, dict]:
    """Split a train() result into (final geometry, animation frames)."""
    final = {k: v for k, v in result.items() if k not in ("frames", "frame_h_idx", "b")}
    frames = {"T": result["T"], "frame_h_idx": result["frame_h_idx"], "frames": result["frames"]}
    return final, frames


def save_sweep_result(sweep_dir: Path, sweep_meta: dict, result: dict) -> None:
    final, frames = split_result(result)
    T = result["T"]
    _write_json(sweep_dir / f"T{T}.json", final)
    _write_json(sweep_dir / f"T{T}_frames.json", frames)
    index = load_index(sweep_dir) or {**sweep_meta, "results": []}
    rows = [r for r in index["results"] if r["T"] != T]
    rows.append({k: result[k] for k in SUMMARY_KEYS})
    index["results"] = sorted(rows, key=lambda r: r["T"])
    _write_json(sweep_dir / "index.json", index)
    write_sweep_list()


def load_index(sweep_dir: Path) -> dict | None:
    p = sweep_dir / "index.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write_sweep_list() -> None:
    """Collect every sweep index into sweeps.json, which the web app loads first."""
    indexes = [load_index(d) for d in sorted(SWEEPS_DIR.iterdir())]
    _write_json(DATA_DIR / "sweeps.json", [i for i in indexes if i and i.get("results")])
