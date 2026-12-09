// Types and fetch helpers for the FastAPI backend.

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

export interface JobInfo {
  job_id: string;
  key: string;
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled';
  error: string | null;
  result_url: string | null;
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

export const api = {
  sweeps: () => getJSON<SweepIndex[]>('/api/sweeps'),
  result: (key: string, T: number) => cached<RunResult>(`/api/sweeps/${key}/T/${T}`),
  frames: (key: string, T: number) => cached<FramesFile>(`/api/sweeps/${key}/T/${T}/frames`),
  customResult: (key: string) => cached<RunResult>(`/api/custom/${key}`),
  customFrames: (key: string) => cached<FramesFile>(`/api/custom/${key}/frames`),
  async startTraining(body: { T: number; S: number; m: number; n?: number; steps?: number }): Promise<JobInfo> {
    const res = await fetch('/api/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(`Training request failed: ${res.status} ${await res.text()}`);
    return res.json();
  },
  cancel: (jobId: string) => fetch(`/api/train/${jobId}`, { method: 'DELETE' }),
  events: (jobId: string) => new EventSource(`/api/train/${jobId}/events`),
};
