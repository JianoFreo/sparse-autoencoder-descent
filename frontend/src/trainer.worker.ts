// Trains one model in a Web Worker, using the Rust code in ../../trainer compiled to WebAssembly.

import wasmUrl from './trainer.wasm?url';
import type { Frame, FramesFile, ProgressEvent, RunResult } from './api';

export interface TrainRequest {
  T: number;
  n: number;
  m: number;
  S: number;
  steps: number;
  seed: number;
}

export type TrainMessage =
  | { type: 'progress'; progress: ProgressEvent }
  | { type: 'done'; result: RunResult; frames: FramesFile };

interface TrainerExports {
  memory: WebAssembly.Memory;
  init(T: number, n: number, m: number, S: number, steps: number, seed: number): void;
  advance(count: number): void;
  stats(): number;
  w_ptr(): number;
  h_ptr(): number;
}

const SNAPSHOTS = 50;
const FRAME_TOP_K = 256; // feature columns kept per animation frame
const FRAME_MAX_POINTS = 2_000; // data points kept per animation frame

const send = (message: TrainMessage) => self.postMessage(message);

async function train({ T, n, m, S, steps, seed }: TrainRequest) {
  const { instance } = await WebAssembly.instantiateStreaming(fetch(wasmUrl));
  const trainer = instance.exports as unknown as TrainerExports;
  const t0 = performance.now();
  trainer.init(T, n, m, S, steps, seed);

  const shown = Math.min(T, FRAME_MAX_POINTS);
  const hIdx = Array.from({ length: shown }, (_, i) => Math.floor((i * T) / shown));
  const dims = Array.from({ length: m }, (_, k) => k);
  const frames: Frame[] = [];

  const readStats = () => {
    const [train_loss, test_loss, frac_features, dim_features, dim_data] =
      new Float64Array(trainer.memory.buffer, trainer.stats(), 5);
    return { train_loss, test_loss, frac_features, dim_features, dim_data };
  };
  // These views are only valid until the next call into the module, which may grow its memory.
  const readW = () => new Float32Array(trainer.memory.buffer, trainer.w_ptr(), m * n); // m rows of n
  const readH = () => new Float32Array(trainer.memory.buffer, trainer.h_ptr(), T * m); // T rows of m

  const snapshot = (step: number) => {
    const stats = readStats();
    const W = readW();
    const H = readH();
    const sq = new Float64Array(n);
    for (const k of dims) for (let j = 0; j < n; j++) sq[j] += W[k * n + j] ** 2;
    const top = Array.from(sq.keys()).sort((a, b) => sq[b] - sq[a]).slice(0, FRAME_TOP_K);
    frames.push({
      step,
      ...stats,
      feat_idx: top,
      W: dims.map((k) => top.map((j) => W[k * n + j])),
      H: dims.map((k) => hIdx.map((i) => H[i * m + k])),
    });
    const { train_loss, test_loss, frac_features } = stats;
    const elapsed = (performance.now() - t0) / 1000;
    send({ type: 'progress', progress: { step, total_steps: steps, train_loss, test_loss, frac_features, elapsed } });
    return stats;
  };

  const every = Math.max(1, Math.floor(steps / SNAPSHOTS));
  let last = snapshot(0);
  for (let step = 0; step < steps; ) {
    const count = Math.min(every, steps - step);
    trainer.advance(count);
    step += count;
    last = snapshot(step);
  }

  const W = readW();
  const H = readH();
  send({
    type: 'done',
    result: {
      config: { T, n, m, S, steps },
      T,
      ...last,
      W: dims.map((k) => Array.from(W.subarray(k * n, (k + 1) * n))),
      H: dims.map((k) => Array.from({ length: T }, (_, i) => H[i * m + k])),
    },
    frames: { T, frame_h_idx: hIdx, frames },
  });
}

self.onmessage = (ev: MessageEvent<TrainRequest>) => {
  // Rethrow outside the promise, so the page's worker.onerror sees it.
  train(ev.data).catch((e) => setTimeout(() => { throw e; }));
};
