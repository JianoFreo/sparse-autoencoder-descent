import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from 'react';
import { api, type FramesFile, type RunResult, type SummaryRow, type SweepIndex } from './api';
import { GeometryPanel } from './components/GeometryPanel';
import { DoubleDescentChart } from './components/DoubleDescentChart';
import { RegimeMeter } from './components/RegimeMeter';
import { LivePanel } from './components/LivePanel';
import { useLiveTraining, type LiveRun } from './useLiveTraining';

// KaTeX is large, so the explainer loads after the charts.
const Explainer = lazy(() => import('./components/Explainer').then((m) => ({ default: m.Explainer })));

const S_OPTIONS = [0.99, 0.999, 0.9999];
const M_OPTIONS = [2, 3];
const DEFAULT_S = 0.999;
const PLAY_MS = 1300;
const FRAME_MS = 140;
const SLOW_LOAD_MS = 2500;

const comboKey = (S: number, m: number) => `${S}|${m}`;

function fallbackTs(): number[] {
  const out = new Set<number>();
  for (let i = 0; i < 15; i++) out.add(Math.round(3 * Math.pow(10000 / 3, i / 14)));
  return [...out];
}

/** Pick the sweep for (S, m): prefer n = 10,000, then the most training steps. */
function findSweep(sweeps: SweepIndex[], S: number, m: number): SweepIndex | undefined {
  return sweeps
    .filter((s) => Math.abs(s.S - S) < 1e-9 && s.m === m)
    .sort((a, b) => Number(b.n === 10000) - Number(a.n === 10000) || b.steps - a.steps)[0];
}

/** Optional deep-link state, e.g. ?S=0.999&m=2&T=1758&anim=1&explainer=0 (handy for the demo). */
const URL_STATE = (() => {
  const q = new URLSearchParams(window.location.search);
  const num = (k: string) => (q.has(k) && !Number.isNaN(Number(q.get(k))) ? Number(q.get(k)) : undefined);
  return { S: num('S'), m: num('m'), T: num('T'), anim: q.get('anim') === '1', explainer: q.get('explainer') !== '0' };
})();

function nearestIndex(Ts: number[], value: number): number {
  let best = 0;
  Ts.forEach((t, i) => {
    if (Math.abs(Math.log(t / value)) < Math.abs(Math.log(Ts[best] / value))) best = i;
  });
  return best;
}

type Source = { kind: 'sweep'; key: string; T: number } | { kind: 'custom'; key: string; T: number };

export default function App() {
  const [sweeps, setSweeps] = useState<SweepIndex[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [slowLoad, setSlowLoad] = useState(false);
  const [S, setS] = useState(URL_STATE.S ?? DEFAULT_S);
  const [m, setM] = useState(URL_STATE.m ?? 2);
  const [tIdx, setTIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [animTraining, setAnimTraining] = useState(URL_STATE.anim);
  const [frameIdx, setFrameIdx] = useState(0);
  const [framesPlaying, setFramesPlaying] = useState(false);
  const [shown, setShown] = useState<{ source: Source; result: RunResult } | null>(null);
  const [frames, setFrames] = useState<{ source: Source; file: FramesFile } | null>(null);
  const [resultError, setResultError] = useState<string | null>(null);
  // Finished custom runs: (S, m) -> T -> custom key, plus their summary rows for the chart.
  const [custom, setCustom] = useState<Record<string, Record<number, string>>>({});
  const [customRows, setCustomRows] = useState<Record<string, SummaryRow[]>>({});
  const [showExplainer, setShowExplainer] = useState(URL_STATE.explainer);

  // A sleeping backend can take about a minute to answer, so explain a long wait.
  useEffect(() => {
    if (sweeps) return;
    const id = window.setTimeout(() => setSlowLoad(true), SLOW_LOAD_MS);
    return () => window.clearTimeout(id);
  }, [sweeps]);

  useEffect(() => {
    api.sweeps()
      .then((list) => {
        setSweeps(list);
        const wanted = findSweep(list, URL_STATE.S ?? DEFAULT_S, URL_STATE.m ?? 2);
        const def = wanted ?? (URL_STATE.S || URL_STATE.m ? undefined : list[0]);
        if (def) {
          setS(def.S);
          setM(def.m);
        }
        if (URL_STATE.T) {
          // Same T grid the slider will use (see Ts below).
          const grid = (def ?? list.find((s) => s.results.length))?.results.map((r) => r.T);
          setTIdx(nearestIndex(grid && grid.length ? grid : fallbackTs(), URL_STATE.T));
        }
      })
      .catch((e: Error) => setLoadError(e.message));
  }, []);

  const sweep = useMemo(() => (sweeps ? findSweep(sweeps, S, m) : undefined), [sweeps, S, m]);
  const Ts = useMemo(() => {
    const fromSweep = sweep?.results.map((r) => r.T);
    if (fromSweep && fromSweep.length) return fromSweep;
    const any = sweeps?.find((s) => s.results.length)?.results.map((r) => r.T);
    return any && any.length ? any : fallbackTs();
  }, [sweep, sweeps]);
  const safeIdx = Math.min(tIdx, Ts.length - 1);
  const T = Ts[safeIdx];
  const combo = comboKey(S, m);

  const source: Source | null = useMemo(() => {
    if (sweep?.results.some((r) => r.T === T)) return { kind: 'sweep', key: sweep.key, T };
    const k = custom[combo]?.[T];
    return k ? { kind: 'custom', key: k, T } : null;
  }, [sweep, T, custom, combo]);

  // Prefetch every T of the active sweep so Play never waits on the network.
  useEffect(() => {
    if (!sweep) return;
    let cancelled = false;
    (async () => {
      for (const r of sweep.results) {
        if (cancelled) return;
        await api.result(sweep.key, r.T).catch(() => undefined);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [sweep]);

  // Load the final geometry for the current source. Keep showing the previous one until it arrives.
  useEffect(() => {
    if (!source) return;
    let stale = false;
    setResultError(null);
    const p = source.kind === 'sweep' ? api.result(source.key, source.T) : api.customResult(source.key);
    p.then((result) => !stale && setShown({ source, result }))
      .catch((e: Error) => !stale && setResultError(e.message));
    return () => {
      stale = true;
    };
  }, [source]);

  // Training snapshots for the current source, only when "Animate training" is on.
  useEffect(() => {
    if (!animTraining || !source) return;
    let stale = false;
    const p = source.kind === 'sweep' ? api.frames(source.key, source.T) : api.customFrames(source.key);
    p.then((file) => {
      if (stale) return;
      setFrames({ source, file });
      setFrameIdx(0);
      setFramesPlaying(true);
    }).catch((e: Error) => !stale && setResultError(e.message));
    return () => {
      stale = true;
    };
  }, [animTraining, source]);

  // Play: step T from small to large.
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setTIdx((i) => {
        if (i >= Ts.length - 1) {
          setPlaying(false);
          return i;
        }
        return i + 1;
      });
    }, PLAY_MS);
    return () => window.clearInterval(id);
  }, [playing, Ts.length]);

  // Animate training: step through snapshots, hold on the last one.
  const frameCount = frames?.file.frames.length ?? 0;
  useEffect(() => {
    if (!animTraining || !framesPlaying || frameCount === 0) return;
    const id = window.setInterval(() => {
      setFrameIdx((i) => {
        if (i >= frameCount - 1) {
          setFramesPlaying(false);
          return i;
        }
        return i + 1;
      });
    }, FRAME_MS);
    return () => window.clearInterval(id);
  }, [animTraining, framesPlaying, frameCount]);

  const togglePlay = useCallback(() => {
    setAnimTraining(false);
    setPlaying((p) => {
      if (!p && safeIdx >= Ts.length - 1) setTIdx(0);
      return !p;
    });
  }, [safeIdx, Ts.length]);

  const pickT = useCallback(
    (value: number) => {
      setPlaying(false);
      setTIdx(nearestIndex(Ts, value));
    },
    [Ts],
  );

  // Keyboard: space plays, arrows step T (unless a control has focus).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (['INPUT', 'BUTTON', 'SELECT', 'TEXTAREA'].includes(tag)) return;
      if (e.key === ' ') {
        e.preventDefault();
        togglePlay();
      } else if (e.key === 'ArrowRight') {
        setPlaying(false);
        setTIdx((i) => Math.min(Ts.length - 1, i + 1));
      } else if (e.key === 'ArrowLeft') {
        setPlaying(false);
        setTIdx((i) => Math.max(0, i - 1));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [togglePlay, Ts.length]);

  const onLiveDone = useCallback((run: LiveRun) => {
    const c = comboKey(run.S, run.m);
    setCustom((prev) => ({ ...prev, [c]: { ...prev[c], [run.T]: run.key } }));
    api.customResult(run.key).then((r) => {
      const row: SummaryRow = {
        T: r.T, train_loss: r.train_loss, test_loss: r.test_loss, frac_features: r.frac_features,
        dim_features: r.dim_features, dim_data: r.dim_data, seconds: 0,
      };
      setCustomRows((prev) => ({
        ...prev,
        [c]: [...(prev[c] ?? []).filter((x) => x.T !== row.T), row].sort((a, b) => a.T - b.T),
      }));
    }).catch(() => undefined);
  }, []);
  const live = useLiveTraining(onLiveDone);

  // What the panels show: a training snapshot, or the final geometry.
  const frameMatches = animTraining && frames && source && frames.source.key === source.key && frames.source.T === source.T;
  const frame = frameMatches ? frames!.file.frames[Math.min(frameIdx, frameCount - 1)] : null;
  const showMatches = shown && source && shown.source.key === source.key && shown.source.T === source.T;
  const result = source ? shown?.result ?? null : null;

  const frameRanges = useMemo(() => {
    if (!frameMatches) return null;
    const maxNorm = (vs: number[][]) => {
      let mx = 0;
      for (let i = 0; i < vs[0].length; i++) {
        let s = 0;
        for (const row of vs) s += row[i] * row[i];
        mx = Math.max(mx, s);
      }
      return Math.sqrt(mx);
    };
    let w = 0, h = 0;
    for (const f of frames!.file.frames) {
      w = Math.max(w, maxNorm(f.W));
      h = Math.max(h, maxNorm(f.H));
    }
    return { w: (w || 1) * 1.15, h: (h || 1) * 1.15 };
  }, [frameMatches, frames]);

  const rows = useMemo(() => {
    const base = sweep?.results ?? [];
    const extra = (customRows[combo] ?? []).filter((r) => !base.some((b) => b.T === r.T));
    return [...base, ...extra].sort((a, b) => a.T - b.T);
  }, [sweep, customRows, combo]);

  const share = frame ? frame.frac_features : result?.frac_features ?? null;
  const nFeatures = result?.config.n ?? sweep?.n ?? 10000;
  const steps = sweep?.steps ?? 50000;

  if (loadError) {
    return (
      <div className="fatal">
        <h1>Memorize or Generalize?</h1>
        <p>Could not load the results ({loadError}). Reload the page to try again.</p>
      </div>
    );
  }

  return (
    <div className={`app ${showExplainer ? 'app--explainer' : ''}`}>
      <header className="masthead">
        <div>
          <h1 className="masthead__title">Memorize or Generalize?</h1>
          <p className="masthead__sub">
            A ReLU autoencoder with a 2D bottleneck, trained on <em>T</em> sparse examples. With few examples it
            stores the examples. With many it stores features. In between, test loss spikes.
          </p>
        </div>
        <button className="btn btn--ghost" onClick={() => setShowExplainer((v) => !v)} aria-expanded={showExplainer}
          aria-controls="explainer">
          {showExplainer ? 'Hide explainer' : 'Show explainer'}
        </button>
      </header>

      <div className="layout">
        <main className="main">
          <section className="panel controls" aria-label="Controls">
            <div className="control control--t">
              <label htmlFor="t-slider" className="control__label">Training set size</label>
              <div className="t-value">
                <span className="t-value__T">T =</span>
                <output htmlFor="t-slider" className="num t-value__num">{T.toLocaleString()}</output>
                <span className="t-value__unit">examples</span>
              </div>
              <input id="t-slider" type="range" min={0} max={Ts.length - 1} step={1} value={safeIdx}
                onChange={(e) => {
                  setPlaying(false);
                  setTIdx(Number(e.target.value));
                }}
                aria-valuetext={`T = ${T}`} />
              <div className="t-ticks" aria-hidden="true">
                <span>{Ts[0]}</span>
                <span>log scale</span>
                <span>{Ts[Ts.length - 1].toLocaleString()}</span>
              </div>
            </div>

            <div className="control control--actions">
              <button className={`btn btn--primary ${playing ? 'is-active' : ''}`} onClick={togglePlay}
                disabled={!sweep} aria-pressed={playing}>
                {playing ? 'Pause' : 'Play T sweep'}
              </button>
              <label className="switch">
                <input type="checkbox" role="switch" checked={animTraining} disabled={!source}
                  onChange={(e) => {
                    setPlaying(false);
                    setAnimTraining(e.target.checked);
                  }} />
                <span className="switch__track" aria-hidden="true"><span className="switch__thumb" /></span>
                <span>Animate training</span>
              </label>
            </div>

            <div className="control control--seg">
              <span className="control__label" id="s-label">Sparsity S</span>
              <div className="seg" role="radiogroup" aria-labelledby="s-label">
                {S_OPTIONS.map((v) => (
                  <button key={v} role="radio" aria-checked={S === v}
                    className={`seg__btn ${S === v ? 'is-on' : ''} ${sweeps && !findSweep(sweeps, v, m) ? 'is-live' : ''}`}
                    onClick={() => { setPlaying(false); setS(v); }}
                    title={sweeps && findSweep(sweeps, v, m) ? 'Precomputed' : 'Not precomputed: train live'}>
                    {v}
                  </button>
                ))}
              </div>
            </div>

            <div className="control control--seg">
              <span className="control__label" id="m-label">Hidden size m</span>
              <div className="seg" role="radiogroup" aria-labelledby="m-label">
                {M_OPTIONS.map((v) => (
                  <button key={v} role="radio" aria-checked={m === v}
                    className={`seg__btn ${m === v ? 'is-on' : ''} ${sweeps && !findSweep(sweeps, S, v) ? 'is-live' : ''}`}
                    onClick={() => { setPlaying(false); setM(v); }}
                    title={sweeps && findSweep(sweeps, S, v) ? 'Precomputed' : 'Not precomputed: train live'}>
                    {v}D
                  </button>
                ))}
              </div>
              <span className="seg__note">Grey options train live</span>
            </div>

            <RegimeMeter share={source ? share : null} />
          </section>

          {animTraining && frameMatches && frame && (
            <section className="panel scrubber" aria-label="Training animation">
              <button className="btn btn--small" onClick={() => {
                if (frameIdx >= frameCount - 1) setFrameIdx(0);
                setFramesPlaying((p) => !p);
              }}>
                {framesPlaying ? 'Pause' : frameIdx >= frameCount - 1 ? 'Replay' : 'Resume'}
              </button>
              <input type="range" min={0} max={frameCount - 1} value={frameIdx} aria-label="Training step"
                onChange={(e) => { setFramesPlaying(false); setFrameIdx(Number(e.target.value)); }} />
              <span className="num scrubber__step">
                step {frame.step.toLocaleString()} / {frames!.file.frames[frameCount - 1].step.toLocaleString()}
              </span>
              <span className="num scrubber__loss">train {frame.train_loss.toFixed(3)}</span>
              <span className="num scrubber__loss">test {frame.test_loss.toFixed(3)}</span>
            </section>
          )}

          {!sweeps && slowLoad && (
            <p className="notice" role="status">Waking up the server. This can take about a minute.</p>
          )}
          {sweeps && !source && (
            <LivePanel T={T} S={S} m={m} hasSweep={!!sweep} live={live} defaultSteps={steps} />
          )}
          {resultError && <p className="notice notice--error" role="alert">{resultError}</p>}

          <div className={`panels ${source && !showMatches ? 'is-loading' : ''}`}>
            <GeometryPanel kind="features" vecs={frame ? frame.W : result?.W ?? null}
              ids={frame ? frame.feat_idx : undefined} total={nFeatures}
              range={frame ? frameRanges?.w : undefined} loading={!!source && !result} />
            <GeometryPanel kind="data" vecs={frame ? frame.H : result?.H ?? null}
              ids={frame ? frames!.file.frame_h_idx : undefined} total={T}
              range={frame ? frameRanges?.h : undefined} loading={!!source && !result} />
          </div>

          <DoubleDescentChart rows={rows} currentT={T} onPickT={pickT}
            caption={sweep
              ? `n = ${sweep.n.toLocaleString()}, S = ${sweep.S}, m = ${sweep.m}, ${sweep.steps.toLocaleString()} steps, ${sweep.n_test.toLocaleString()} test examples`
              : `No precomputed sweep for S = ${S}, m = ${m}. Runs you train live appear here.`} />
        </main>

        {showExplainer && (
          <aside className="sidebar" id="explainer" aria-label="Explainer">
            <Suspense fallback={null}><Explainer /></Suspense>
          </aside>
        )}
      </div>
    </div>
  );
}
