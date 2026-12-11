// Types, and fetch helpers for the precomputed results, served by the backend in server/.

export interface SummaryRow {
  T: number;
  train_loss: number;
  test_loss: number;
  frac_features: number;
  dim_features: number;
  dim_data: number;
  seconds: number;
}

export interface SweepIndex {
  key: string;
  n: number;
  S: number;
  m: number;
  steps: number;
  T_values: number[];
  n_test: number;
  seed: number;
  results: SummaryRow[];
}

/** Final geometry for one trained model. W and H are stored column-wise: m arrays. */
export interface RunResult {
  config: { T: number; n: number; m: number; S: number; steps: number };
  T: number;
  train_loss: number;
  test_loss: number;
  frac_features: number;
  dim_features: number;
  dim_data: number;
  W: number[][]; // m x n
  H: number[][]; // m x T
}

export interface Frame {
  step: number;
  train_loss: number;
  test_loss: number;
  frac_features: number;
  dim_features: number;
  dim_data: number;
  feat_idx: number[]; // which columns of W are in this frame (largest norms)
  W: number[][]; // m x k
  H: number[][]; // m x p (a fixed subsample of the training points)
}

export interface FramesFile {
  T: number;
  frame_h_idx: number[];
  frames: Frame[];
}

export interface ProgressEvent {
  step: number;
  total_steps: number;
  train_loss: number;
  test_loss: number;
  frac_features: number;
  elapsed: number;
}

const cache = new Map<string, Promise<unknown>>();

async function getJSON<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
  return res.json() as Promise<T>;
}

/** GET with an in-memory cache. Failed requests are evicted so they can be retried. */
function cached<T>(url: string): Promise<T> {
  let p = cache.get(url) as Promise<T> | undefined;
  if (!p) {
    p = getJSON<T>(url);
    cache.set(url, p);
    p.catch(() => cache.delete(url));
  }
  return p;
}

/** Runs trained in this tab. They last until the page is reloaded. */
const customRuns = new Map<string, { result: RunResult; frames: FramesFile }>();

async function customRun(key: string) {
  const run = customRuns.get(key);
  if (!run) throw new Error(`No trained run ${key} in this tab`);
  return run;
}

/** Empty in dev, where Vite proxies /api to the local backend. */
const API_URL = (import.meta.env.VITE_API_URL ?? '').replace(/\/+$/, '');

const sweepUrl = (key: string, file: string) => `${API_URL}/api/sweeps/${key}/${file}.json`;

export const api = {
  sweeps: () => getJSON<SweepIndex[]>(`${API_URL}/api/sweeps.json`),
  result: (key: string, T: number) => cached<RunResult>(sweepUrl(key, `T${T}`)),
  frames: (key: string, T: number) => cached<FramesFile>(sweepUrl(key, `T${T}_frames`)),
  saveCustom: (key: string, result: RunResult, frames: FramesFile) => void customRuns.set(key, { result, frames }),
  customResult: async (key: string) => (await customRun(key)).result,
  customFrames: async (key: string) => (await customRun(key)).frames,
};
