import { useState } from 'react';
import type { useLiveTraining } from '../useLiveTraining';

interface Props {
  T: number;
  S: number;
  m: number;
  hasSweep: boolean;
  live: ReturnType<typeof useLiveTraining>;
  defaultSteps: number;
}

// 50,000 steps take about 6 minutes at T = 1,000, and the time grows in proportion to T.
const FULL_RUN_MAX_T = 1_000;
const STEP_OPTIONS = [
  { steps: 5_000, label: 'Quick, 5,000 steps' },
  { steps: 50_000, label: 'Full, 50,000 steps' },
];

function fmtSeconds(s: number): string {
  if (!isFinite(s) || s < 0) return '--';
  if (s < 60) return `${Math.round(s)} s`;
  return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

/** Shown when the current (S, m, T) has no precomputed result: train it in the browser, live. */
export function LivePanel({ T, S, m, hasSweep, live, defaultSteps }: Props) {
  const [wantedSteps, setSteps] = useState(Math.min(defaultSteps, 5_000));
  const options = STEP_OPTIONS.filter((o) => o.steps <= 5_000 || T <= FULL_RUN_MAX_T);
  const steps = options.some((o) => o.steps === wantedSteps) ? wantedSteps : options[0].steps;
  const run = live.run;
  const sameConfig = run && run.T === T && run.S === S && run.m === m;
  const active = run?.status === 'running';

  const p = run?.progress;
  const frac = p ? p.step / p.total_steps : 0;
  const eta = p && p.step > 0 ? (p.elapsed / p.step) * (p.total_steps - p.step) : NaN;

  return (
    <section className="panel live" aria-live="polite">
      <div className="live__text">
        <h2 className="panel__title">Train this setting live</h2>
        <p className="panel__sub">
          {hasSweep
            ? `T = ${T.toLocaleString()} is not in the precomputed sweep for S = ${S}, m = ${m}.`
            : `There is no precomputed sweep for S = ${S}, m = ${m}.`}{' '}
          Your browser can train T = {T.toLocaleString()} now and show its progress here.
        </p>
      </div>

      {active && run ? (
        <div className="live__progress">
          <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100}
            aria-valuenow={Math.round(frac * 100)} aria-label="Training progress">
            <div className="progress__fill" style={{ width: `${frac * 100}%` }} />
          </div>
          <p className="num live__stats">
            {!p
              ? 'Waiting for the trainer...'
              : `step ${p.step.toLocaleString()} / ${p.total_steps.toLocaleString()}   train ${p.train_loss.toFixed(3)}   test ${p.test_loss.toFixed(3)}   ${Math.round(p.frac_features * 100)}% in features   about ${fmtSeconds(eta)} left`}
          </p>
          {!sameConfig && <p className="live__note">Training S = {run.S}, m = {run.m}, T = {run.T.toLocaleString()}.</p>}
          <button className="btn btn--small" onClick={live.cancel}>Cancel</button>
        </div>
      ) : (
        <div className="live__start">
          <label className="control__label" htmlFor="live-steps">Length</label>
          <select id="live-steps" value={steps} onChange={(e) => setSteps(Number(e.target.value))}>
            {options.map((o) => <option key={o.steps} value={o.steps}>{o.label}</option>)}
          </select>
          <button className="btn btn--primary" onClick={() => live.start({ T, S, m, steps })}>
            Train T = {T.toLocaleString()}
          </button>
          {run?.status === 'error' && <p className="notice notice--error" role="alert">Training failed: {run.error}</p>}
          {run?.status === 'cancelled' && <p className="live__note">The last run was cancelled.</p>}
        </div>
      )}
    </section>
  );
}
