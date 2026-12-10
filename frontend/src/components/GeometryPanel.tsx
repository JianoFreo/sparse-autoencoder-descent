import { useMemo } from 'react';
import { Scatter, type ScatterFigure } from './Scatter';
import { alpha, color } from '../theme';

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
const BIG = 0.25; // vectors at least this fraction of the largest norm are highlighted

export function GeometryPanel({ kind, vecs, ids, total, range, loading }: Props) {
  const t = TEXT[kind];
  const m = vecs?.length ?? 2;
  const N = vecs?.[0]?.length ?? 0;

  const { figure, standouts } = useMemo(() => buildFigure(kind, vecs, ids, range), [kind, vecs, ids, range]);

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
        {figure ? (
          <Scatter
            figure={figure}
            ariaLabel={`${t.title}: ${N} vectors in ${m} dimensions. ${standouts} stand out.`}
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
  if (!vecs || vecs.length === 0) return { figure: null, standouts: 0 };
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
  const sizes = new Float64Array(N);
  const colors: string[] = new Array(N);
  const idle = alpha(color.idle, kind === 'features' ? 0.35 : 0.5);
  let standouts = 0;
  order.forEach((i, r) => {
    const rel = norms[i] / safeMax;
    if (rel >= 0.5) standouts++;
    // Feature panel: size tracks norm so the few large columns dominate; data points stay readable.
    sizes[r] = kind === 'features' ? 2 + 14 * rel : 4 + 6 * rel;
    colors[r] = rel >= BIG ? alpha(t.hue, 0.35 + 0.6 * rel) : idle;
  });

  // Rays from the origin to the largest vectors, as in the paper's figures.
  const rays: number[] = [];
  for (let r = Math.max(0, N - MAX_RAYS); r < N; r++) if (norms[order[r]] >= BIG * safeMax) rays.push(r);

  const figure: ScatterFigure = {
    coords: vecs.map((row) => order.map((i) => row[i])),
    sizes,
    colors,
    rays,
    rayColor: alpha(t.hue, 0.5),
    range: fixedRange ?? safeMax * 1.15,
    label: (r) => {
      const i = order[r];
      return [`${t.hover} ${ids ? ids[i] : i}`, `${t.norm} = ${norms[i].toFixed(3)}`];
    },
  };
  return { figure, standouts };
}
