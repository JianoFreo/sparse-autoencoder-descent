import { useState, type MouseEvent } from 'react';
import type { SummaryRow } from '../api';
import { niceTicks, tickLabel, useSize } from '../plotting';
import { alpha, color, font } from '../theme';

interface Props {
  rows: SummaryRow[];
  currentT: number;
  onPickT: (T: number) => void;
  caption: string;
}

export function DoubleDescentChart({ rows, currentT, onPickT, caption }: Props) {
  const peak = rows.length ? rows.reduce((a, b) => (b.test_loss > a.test_loss ? b : a)) : null;
  const current = rows.find((r) => r.T === currentT);

  return (
    <section className="panel dd">
      <header className="panel__head panel__head--row">
        <div>
          <h2 className="panel__title">Double descent</h2>
          <p className="panel__sub">{caption}</p>
        </div>
        <dl className="readout" aria-live="polite">
          <div>
            <dt>T</dt>
            <dd className="num">{currentT.toLocaleString()}</dd>
          </div>
          <div>
            <dt>Train loss</dt>
            <dd className="num">{current ? current.train_loss.toFixed(3) : '--'}</dd>
          </div>
          <div>
            <dt>Test loss</dt>
            <dd className="num">{current ? current.test_loss.toFixed(3) : '--'}</dd>
          </div>
          <div>
            <dt>Peak at</dt>
            <dd className="num">{peak ? `T = ${peak.T.toLocaleString()}` : '--'}</dd>
          </div>
        </dl>
      </header>
      {peak ? (
        <Chart rows={rows} peak={peak} currentT={currentT} onPickT={onPickT} />
      ) : (
        <div className="plot plot--dd plot--empty">No precomputed sweep for this setting</div>
      )}
      <ul className="legend" aria-hidden="true">
        <li><span className="legend__line legend__line--test" />Test loss</li>
        <li><span className="legend__line legend__line--train" />Train loss</li>
        <li><span className="legend__line legend__line--share" />Feature share (right axis)</li>
        <li><span className="legend__ring" />Current T (click a point to jump)</li>
      </ul>
    </section>
  );
}

const MARGIN = { l: 60, r: 60, t: 14, b: 46 };
const SHARE_MAX = 1.05;

function Chart({ rows, peak, currentT, onPickT }: Omit<Props, 'caption'> & { peak: SummaryRow }) {
  const { ref, width, height } = useSize<HTMLDivElement>();
  const [hoverT, setHoverT] = useState<number | null>(null);

  const x0 = MARGIN.l, x1 = width - MARGIN.r, y0 = height - MARGIN.b, y1 = MARGIN.t;
  const lo = Math.log10(rows[0].T) - 0.12;
  const hi = Math.log10(rows[rows.length - 1].T) + 0.12;
  const yMax = Math.max(...rows.map((r) => Math.max(r.test_loss, r.train_loss))) * 1.18 || 1;
  const x = (T: number) => x0 + ((Math.log10(T) - lo) / (hi - lo)) * (x1 - x0);
  const yLoss = (v: number) => y0 - (v / yMax) * (y0 - y1);
  const yShare = (v: number) => y0 - (v / SHARE_MAX) * (y0 - y1);
  const path = (y: (r: SummaryRow) => number) => rows.map((r, i) => `${i ? 'L' : 'M'}${x(r.T)},${y(r)}`).join('');

  const decades: number[] = [];
  for (let e = Math.ceil(lo); e <= hi; e++) decades.push(10 ** e);

  const nearest = (e: MouseEvent) => {
    const mx = e.clientX - ref.current!.getBoundingClientRect().left;
    return rows.reduce((a, b) => (Math.abs(x(b.T) - mx) < Math.abs(x(a.T) - mx) ? b : a)).T;
  };

  const current = rows.find((r) => r.T === currentT);
  const hover = rows.find((r) => r.T === hoverT);
  // Keep the peak label inside the plot when the peak is near an edge.
  const peakX = x(peak.T);
  const peakAnchor = peakX > x1 - 90 ? 'end' : peakX < x0 + 90 ? 'start' : 'middle';
  const tick = { fontFamily: font.mono, fontSize: 11 };

  return (
    <div ref={ref} className="plot plot--dd plot--click" role="img"
      aria-label={`Test and train loss against training set size T on a log axis. Test loss peaks at T = ${peak.T}.`}
      onPointerMove={(e) => setHoverT(nearest(e))}
      onPointerLeave={() => setHoverT(null)}
      onClick={(e) => onPickT(nearest(e))}>
      {width > 0 && (
        <svg className="plot__layer" width={width} height={height}>
          {niceTicks(0, yMax, 5).map((v) => (
            <g key={v}>
              <line x1={x0} x2={x1} y1={yLoss(v)} y2={yLoss(v)} stroke={color.rule} />
              <text {...tick} x={x0 - 8} y={yLoss(v)} dy="0.35em" textAnchor="end" fill={color.faint}>{tickLabel(v)}</text>
            </g>
          ))}
          {decades.map((v) => (
            <g key={v}>
              <line x1={x(v)} x2={x(v)} y1={y0} y2={y1} stroke={color.rule} />
              <text {...tick} x={x(v)} y={y0 + 16} textAnchor="middle" fill={color.faint}>{v.toLocaleString()}</text>
            </g>
          ))}
          {[0, 0.25, 0.5, 0.75, 1].map((v) => (
            <text key={v} {...tick} x={x1 + 8} y={yShare(v)} dy="0.35em" fill={color.feature}>{v * 100}%</text>
          ))}
          <g fontSize={12} textAnchor="middle" fill={color.muted}>
            <text x={(x0 + x1) / 2} y={height - 8}>Training set size T (log scale)</text>
            <text transform={`translate(12 ${(y0 + y1) / 2}) rotate(-90)`}>Loss</text>
            <text transform={`translate(${width - 8} ${(y0 + y1) / 2}) rotate(-90)`} fill={color.feature}>Feature share</text>
          </g>

          {current && (
            <line x1={x(currentT)} x2={x(currentT)} y1={y0} y2={y1} stroke={alpha(color.feature, 0.5)}
              strokeWidth={1.5} strokeDasharray="6 4" />
          )}
          {hover && <line x1={x(hover.T)} x2={x(hover.T)} y1={y0} y2={y1} stroke={color.faint} />}

          <g fill="none" strokeLinejoin="round">
            <path d={path((r) => yShare(r.frac_features))} stroke={alpha(color.feature, 0.55)} strokeWidth={2} />
            <path d={path((r) => yLoss(r.train_loss))} stroke={color.muted} strokeWidth={1.5} strokeDasharray="2 3" />
            <path d={path((r) => yLoss(r.test_loss))} stroke={color.ink} strokeWidth={2.5} />
          </g>
          {rows.map((r) => (
            <g key={r.T}>
              <circle cx={x(r.T)} cy={yLoss(r.train_loss)} r={2.5} fill={color.muted} />
              <circle cx={x(r.T)} cy={yLoss(r.test_loss)} r={hover?.T === r.T ? 5 : 3.5} fill={color.ink} />
            </g>
          ))}
          <circle cx={peakX} cy={yLoss(peak.test_loss)} r={11} fill={alpha(color.data, 0.18)} stroke={color.data} strokeWidth={1.5} />
          {current && (
            <circle cx={x(currentT)} cy={yLoss(current.test_loss)} r={7.5} fill="none" stroke={color.feature} strokeWidth={3} />
          )}
          <text x={peakX} y={yLoss(peak.test_loss) - 18} textAnchor={peakAnchor} fontSize={12} fill={color.data}
            stroke={color.surface} strokeWidth={4} paintOrder="stroke">
            test-loss peak T = {peak.T.toLocaleString()}
          </text>
        </svg>
      )}
      {hover && (
        <div className={`tooltip ${x(hover.T) > width / 2 ? 'tooltip--left' : ''}`}
          style={{ left: x(hover.T), top: yLoss(hover.test_loss) }}>
          <div>T = {hover.T.toLocaleString()}</div>
          <div>test loss = {hover.test_loss.toFixed(4)}</div>
          <div>train loss = {hover.train_loss.toFixed(4)}</div>
          <div>feature share = {hover.frac_features.toFixed(2)}</div>
        </div>
      )}
    </div>
  );
}
