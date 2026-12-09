import { useMemo } from 'react';
import { Plot } from './Plot';
import { alpha, color, font, plotBase } from '../theme';

export type GeometryKind = 'features' | 'data';

interface Props {
  kind: GeometryKind;
  /** Vectors stored column-wise: vecs[k][i] is coordinate k of vector i. */
  vecs: number[][] | null;
  /** Original index of each vector (column of W, or training example), for hover. */
  ids?: number[];
  /** Total number of vectors this set is drawn from (for the caption when vecs is a subset). */
  total?: number;
  /** Fixed half-width of the axes; otherwise fitted to the data. */
  range?: number;
  loading?: boolean;
}

const TEXT = {
  features: {
    title: 'Features',
    sub: (n: number) => `Columns of W: ${n.toLocaleString()} vectors W_j, point size proportional to norm`,
    hover: 'feature',
    norm: '‖W_j‖',
    hue: color.feature,
  },
  data: {
    title: 'Data points',
    sub: (n: number) => `Hidden vectors of ${n.toLocaleString()} training examples, h_i = W x_i`,
    hover: 'example',
    norm: '‖h_i‖',
    hue: color.data,
  },
} as const;

const MAX_RAYS = 24;

export function GeometryPanel({ kind, vecs, ids, total, range, loading }: Props) {
  const t = TEXT[kind];
  const m = vecs?.length ?? 2;
  const N = vecs?.[0]?.length ?? 0;

  const { data, layout, standouts } = useMemo(() => buildFigure(kind, vecs, ids, range), [kind, vecs, ids, range]);

  return (
    <section className={`panel geometry geometry--${kind}`} aria-busy={loading || undefined}>
      <header className="panel__head">
        <h2 className="panel__title">
          <span className={`swatch swatch--${kind}`} aria-hidden="true" />
          {t.title}
        </h2>
        <p className="panel__sub">{t.sub(total ?? N)}</p>
      </header>
      <div className="panel__plot">
        {vecs ? (
          <Plot
            data={data}
            layout={layout}
            ariaLabel={`${t.title}: ${N} vectors in ${m} dimensions. ${standouts} stand out.`}
            className="plot"
          />
        ) : (
          <div className="plot plot--empty">{loading ? 'Loading geometry...' : 'No data for this setting'}</div>
        )}
      </div>
      <p className="panel__foot">
        {vecs ? (
          <>
            <strong className="num">{standouts}</strong>{' '}
            {standouts === 1 ? 'vector has' : 'vectors have'} at least half the largest norm
            {total && total > N ? ` (top ${N.toLocaleString()} of ${total.toLocaleString()} shown)` : ''}
          </>
        ) : (
          ' '
        )}
      </p>
    </section>
  );
}

function buildFigure(kind: GeometryKind, vecs: number[][] | null, ids: number[] | undefined, fixedRange?: number) {
  const empty = { data: [] as Plotly.Data[], layout: {} as Partial<Plotly.Layout>, standouts: 0 };
  if (!vecs || vecs.length === 0) return empty;
  const t = TEXT[kind];
  const m = vecs.length;
  const N = vecs[0].length;
  const norms = new Float64Array(N);
  let maxNorm = 0;
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (let k = 0; k < m; k++) s += vecs[k][i] * vecs[k][i];
    norms[i] = Math.sqrt(s);
    if (norms[i] > maxNorm) maxNorm = norms[i];
  }
  const safeMax = maxNorm || 1;

  // Draw small vectors first so the large ones sit on top.
  const order = Array.from(norms.keys()).sort((a, b) => norms[a] - norms[b]);
  const coords: number[][] = Array.from({ length: m }, () => new Array<number>(N));
  const sizes: number[] = new Array(N);
  const colors: string[] = new Array(N);
  const custom: [number, number][] = new Array(N);
  let standouts = 0;
  order.forEach((i, r) => {
    const rel = norms[i] / safeMax;
    if (rel >= 0.5) standouts++;
    for (let k = 0; k < m; k++) coords[k][r] = vecs[k][i];
    // Feature panel: size tracks norm so the few large columns dominate; data points stay readable.
    sizes[r] = kind === 'features' ? 2 + 14 * rel : 4 + 6 * rel;
    const big = rel >= 0.25;
    colors[r] = big ? alpha(t.hue, 0.35 + 0.6 * rel) : alpha(color.idle, kind === 'features' ? 0.35 : 0.5);
    custom[r] = [ids ? ids[i] : i, norms[i]];
  });

  // Rays from the origin to the largest vectors, as in the paper's figures.
  const rayIdx = order.slice(-MAX_RAYS).filter((i) => norms[i] >= 0.25 * safeMax);
  const ray: (number | null)[][] = Array.from({ length: m }, () => []);
  for (const i of rayIdx) for (let k = 0; k < m; k++) ray[k].push(0, vecs[k][i], null);

  const hover = `${t.hover} %{customdata[0]}<br>${t.norm} = %{customdata[1]:.3f}<extra></extra>`;
  const r = fixedRange ?? safeMax * 1.15;

  if (m === 3) {
    const data: Plotly.Data[] = [
      {
        type: 'scatter3d', mode: 'lines', x: ray[0], y: ray[1], z: ray[2], hoverinfo: 'skip',
        line: { color: alpha(t.hue, 0.55), width: 3 },
      } as Plotly.Data,
      {
        type: 'scatter3d', mode: 'markers', x: coords[0], y: coords[1], z: coords[2],
        marker: { size: sizes.map((s) => s * 0.55), color: colors, line: { width: 0 } },
        customdata: custom, hovertemplate: hover,
      } as Plotly.Data,
    ];
    const axis = {
      range: [-r, r], zeroline: true, zerolinecolor: color.rule, gridcolor: color.rule,
      showbackground: false, tickfont: { size: 10, color: color.faint }, title: { text: '' },
    };
    const layout: Partial<Plotly.Layout> = {
      ...plotBase,
      margin: { l: 0, r: 0, t: 0, b: 0 },
      scene: {
        xaxis: axis, yaxis: axis, zaxis: axis, aspectmode: 'cube',
        camera: { eye: { x: 1.35, y: 1.35, z: 0.9 } },
      } as Partial<Plotly.Scene>,
      uirevision: 'keep-camera',
    };
    return { data, layout, standouts };
  }

  const data: Plotly.Data[] = [
    {
      type: 'scatter', mode: 'lines', x: ray[0], y: ray[1], hoverinfo: 'skip',
      line: { color: alpha(t.hue, 0.5), width: 1.5 },
    },
    {
      type: 'scattergl', mode: 'markers', x: coords[0], y: coords[1],
      marker: { size: sizes, color: colors, line: { width: 0 } },
      customdata: custom, hovertemplate: hover,
    } as Plotly.Data,
  ];
  const axis = {
    range: [-r, r] as [number, number], zeroline: true, zerolinecolor: color.rule, zerolinewidth: 1,
    showgrid: false, ticks: 'outside' as const, ticklen: 3, tickcolor: color.rule,
    tickfont: { size: 10, color: color.faint, family: font.mono }, nticks: 5, fixedrange: false,
  };
  const layout: Partial<Plotly.Layout> = {
    ...plotBase,
    margin: { l: 36, r: 8, t: 8, b: 28 },
    xaxis: axis,
    yaxis: { ...axis, scaleanchor: 'x', scaleratio: 1 },
    hovermode: 'closest',
  };
  return { data, layout, standouts };
}
