"""FastAPI backend: serves the precomputed sweeps and trains custom configurations on request.

    uvicorn server:app --port 8000

Endpoints
    GET    /api/sweeps                        list of precomputed sweeps (with summary rows)
    GET    /api/sweeps/{key}                  one sweep's index
    GET    /api/sweeps/{key}/T/{T}            final geometry for one T
    GET    /api/sweeps/{key}/T/{T}/frames     training snapshots for one T
    POST   /api/train                         start a custom run {T, S, m, n?, steps?, seed?}
    GET    /api/train/{job_id}                job status
    GET    /api/train/{job_id}/events         progress as Server-Sent Events
    DELETE /api/train/{job_id}                cancel a queued or running job
    GET    /api/custom/{key}[/frames]         result of a finished custom run
If ../frontend/dist exists it is served at /, so the built app and API share one port.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import toymodel  # noqa: F401  (sets the OpenMP workaround before torch loads)
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from toymodel import storage
from toymodel.train import Stopped, TrainConfig, train

app = FastAPI(title="Memorize or Generalize? backend")
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

KEY_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def _safe_path(base: Path, name: str) -> Path:
    if not KEY_RE.match(name):
        raise HTTPException(400, "invalid key")
    return base / name


def _json_file(path: Path) -> FileResponse:
    if not path.exists():
        raise HTTPException(404, f"not found: {path.name}")
    return FileResponse(path, media_type="application/json")


# ---------------------------------------------------------------- precomputed sweeps

@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/sweeps")
def list_sweeps():
    out = []
    if storage.SWEEPS_DIR.exists():
        for d in sorted(storage.SWEEPS_DIR.iterdir()):
            idx = storage.load_index(d)
            if idx and idx.get("results"):
                out.append(idx)
    return out


@app.get("/api/sweeps/{key}")
def get_sweep(key: str):
    idx = storage.load_index(_safe_path(storage.SWEEPS_DIR, key))
    if idx is None:
        raise HTTPException(404, "sweep not found")
    return idx


@app.get("/api/sweeps/{key}/T/{T}")
def get_sweep_T(key: str, T: int):
    return _json_file(_safe_path(storage.SWEEPS_DIR, key) / f"T{T}.json")


@app.get("/api/sweeps/{key}/T/{T}/frames")
def get_sweep_T_frames(key: str, T: int):
    return _json_file(_safe_path(storage.SWEEPS_DIR, key) / f"T{T}_frames.json")


# ---------------------------------------------------------------- custom training jobs

class TrainRequest(BaseModel):
    T: int = Field(ge=1, le=20_000)
    S: float = Field(ge=0.9, le=0.99999)
    m: int = Field(ge=2, le=3)
    n: int = Field(default=10_000, ge=10, le=20_000)
    steps: int = Field(default=50_000, ge=100, le=50_000)
    seed: int = Field(default=0, ge=0, le=10_000)


@dataclass
class Job:
    id: str
    key: str
    cfg: TrainConfig
    status: str = "queued"  # queued | running | done | error | cancelled
    events: list = field(default_factory=list)
    error: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    created: float = field(default_factory=time.time)

    def public(self) -> dict:
        return {"job_id": self.id, "key": self.key, "status": self.status, "error": self.error,
                "result_url": f"/api/custom/{self.key}" if self.status == "done" else None,
                "last": self.events[-1] if self.events else None}


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()
# One job at a time: a run already uses every core, and runs in parallel would only slow each other down.
EXECUTOR = ThreadPoolExecutor(max_workers=1)


def custom_key(cfg: TrainConfig) -> str:
    return f"{cfg.key()}_T{cfg.T}_seed{cfg.seed}"


def _run_job(job: Job) -> None:
    if job.cancel.is_set():
        job.status = "cancelled"
        return
    job.status = "running"
    try:
        result = train(job.cfg, progress=job.events.append, should_stop=job.cancel.is_set)
        storage.save_custom_result(job.key, result)
        job.status = "done"
    except Stopped:
        job.status = "cancelled"
    except Exception as exc:  # surfaced to the client over SSE
        traceback.print_exc()
        job.error = f"{type(exc).__name__}: {exc}"
        job.status = "error"


@app.post("/api/train")
def start_training(req: TrainRequest):
    cfg = TrainConfig(T=req.T, n=req.n, m=req.m, S=req.S, steps=req.steps, seed=req.seed,
                      snapshot_every=max(1, req.steps // 50))
    key = custom_key(cfg)
    with JOBS_LOCK:
        # Reuse an identical job that is still alive, or a result already on disk.
        for job in JOBS.values():
            if job.key == key and job.status in ("queued", "running", "done"):
                return job.public()
        job = Job(id=uuid.uuid4().hex[:12], key=key, cfg=cfg)
        if (storage.CUSTOM_DIR / f"{key}.json").exists():
            job.status = "done"
        JOBS[job.id] = job
    if job.status != "done":
        EXECUTOR.submit(_run_job, job)
    return job.public()


def _job(job_id: str) -> Job:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job


@app.get("/api/train/{job_id}")
def job_status(job_id: str):
    return _job(job_id).public()


@app.delete("/api/train/{job_id}")
def cancel_job(job_id: str):
    job = _job(job_id)
    job.cancel.set()
    return job.public()


def _sse(event: str, data: dict, event_id: int | None = None) -> str:
    head = f"id: {event_id}\n" if event_id is not None else ""
    return f"{head}event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/api/train/{job_id}/events")
async def job_events(job_id: str):
    job = _job(job_id)

    async def stream():
        sent = 0
        last_beat = time.time()
        yield "retry: 2000\n\n"
        while True:
            events = job.events
            while sent < len(events):
                yield _sse("progress", events[sent], sent)
                sent += 1
            if job.status in ("done", "error", "cancelled"):
                yield _sse(job.status, job.public())
                return
            if time.time() - last_beat > 15:
                yield ": keep-alive\n\n"
                last_beat = time.time()
            await asyncio.sleep(0.25)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/custom/{key}")
def get_custom(key: str):
    return _json_file(_safe_path(storage.CUSTOM_DIR, key + ".json"))


@app.get("/api/custom/{key}/frames")
def get_custom_frames(key: str):
    return _json_file(_safe_path(storage.CUSTOM_DIR, key + "_frames.json"))


# ---------------------------------------------------------------- built frontend (optional)

DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
