import { useCallback, useEffect, useRef, useState } from 'react';
import { api, type JobInfo, type ProgressEvent } from './api';

export interface LiveRun {
  jobId: string;
  key: string;
  T: number;
  S: number;
  m: number;
  steps: number;
  status: JobInfo['status'] | 'connecting';
  progress: ProgressEvent | null;
  error: string | null;
}

/** Starts a custom training run on the backend and follows its progress over SSE. */
export function useLiveTraining(onDone: (run: LiveRun) => void) {
  const [run, setRun] = useState<LiveRun | null>(null);
  const esRef = useRef<EventSource | null>(null);
  const doneRef = useRef(onDone);
  doneRef.current = onDone;

  const close = () => {
    esRef.current?.close();
    esRef.current = null;
  };
  useEffect(() => close, []);

  const start = useCallback(async (p: { T: number; S: number; m: number; steps: number }) => {
    close();
    setRun({ jobId: '', key: '', ...p, status: 'connecting', progress: null, error: null });
    let job: JobInfo;
    try {
      job = await api.startTraining(p);
    } catch (e) {
      setRun((r) => r && { ...r, status: 'error', error: (e as Error).message });
      return;
    }
    const base: LiveRun = { jobId: job.job_id, key: job.key, ...p, status: job.status, progress: null, error: null };
    setRun(base);
    if (job.status === 'done') {
      doneRef.current(base);
      return;
    }
    const es = api.events(job.job_id);
    esRef.current = es;
    es.addEventListener('progress', (ev) => {
      const progress = JSON.parse((ev as MessageEvent).data) as ProgressEvent;
      setRun((r) => r && r.jobId === job.job_id ? { ...r, status: 'running', progress } : r);
    });
    es.addEventListener('done', () => {
      close();
      setRun((r) => {
        if (!r || r.jobId !== job.job_id) return r;
        const finished = { ...r, status: 'done' as const };
        queueMicrotask(() => doneRef.current(finished));
        return finished;
      });
    });
    es.addEventListener('cancelled', () => {
      close();
      setRun((r) => r && r.jobId === job.job_id ? { ...r, status: 'cancelled' } : r);
    });
    es.addEventListener('error', (ev) => {
      const data = (ev as MessageEvent).data as string | undefined;
      if (data) {
        // A job error sent by the server.
        close();
        const info = JSON.parse(data) as JobInfo;
        setRun((r) => r && r.jobId === job.job_id ? { ...r, status: 'error', error: info.error } : r);
      } else if (es.readyState === EventSource.CLOSED) {
        setRun((r) => r && r.jobId === job.job_id
          ? { ...r, status: 'error', error: 'Lost the connection to the backend.' } : r);
      }
      // Otherwise the browser is reconnecting on its own; the server replays progress.
    });
  }, []);

  const cancel = useCallback(() => {
    if (run?.jobId) void api.cancel(run.jobId);
  }, [run?.jobId]);

  const dismiss = useCallback(() => {
    close();
    setRun(null);
  }, []);

  return { run, start, cancel, dismiss };
}
