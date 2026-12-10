import { useCallback, useEffect, useRef, useState } from 'react';
import { api, type ProgressEvent } from './api';
import type { TrainMessage, TrainRequest } from './trainer.worker';

const N_FEATURES = 10_000;
const SEED = 0;

export interface LiveRun {
  key: string;
  T: number;
  S: number;
  m: number;
  steps: number;
  status: 'running' | 'done' | 'error' | 'cancelled';
  progress: ProgressEvent | null;
  error: string | null;
}

/** Trains a model in a Web Worker, so the page stays responsive. One run at a time. */
export function useLiveTraining(onDone: (run: LiveRun) => void) {
  const [run, setRun] = useState<LiveRun | null>(null);
  const workerRef = useRef<Worker | null>(null);
  const doneRef = useRef(onDone);
  doneRef.current = onDone;

  const stop = useCallback(() => {
    workerRef.current?.terminate();
    workerRef.current = null;
  }, []);
  useEffect(() => stop, [stop]);

  const start = useCallback((p: { T: number; S: number; m: number; steps: number }) => {
    stop();
    const req: TrainRequest = { ...p, n: N_FEATURES, seed: SEED };
    const key = `n${req.n}_S${p.S}_m${p.m}_steps${p.steps}_T${p.T}_seed${SEED}`;
    const base: LiveRun = { key, ...p, status: 'running', progress: null, error: null };
    setRun(base);

    const worker = new Worker(new URL('./trainer.worker.ts', import.meta.url), { type: 'module' });
    workerRef.current = worker;
    worker.onmessage = (ev: MessageEvent<TrainMessage>) => {
      const msg = ev.data;
      if (msg.type === 'progress') {
        setRun({ ...base, progress: msg.progress });
        return;
      }
      stop();
      api.saveCustom(key, msg.result, msg.frames);
      const finished: LiveRun = { ...base, status: 'done' };
      setRun(finished);
      doneRef.current(finished);
    };
    worker.onerror = (ev) => {
      stop();
      setRun({ ...base, status: 'error', error: ev.message || 'The trainer could not start in this browser.' });
    };
    worker.postMessage(req);
  }, [stop]);

  const cancel = useCallback(() => {
    stop();
    setRun((r) => r && { ...r, status: 'cancelled' });
  }, [stop]);

  return { run, start, cancel };
}
