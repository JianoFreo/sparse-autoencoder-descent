import { useMemo } from 'react';
import { Plot } from './Plot';
import type { SummaryRow } from '../api';
import { alpha, color, font, plotBase } from '../theme';

interface Props {
  rows: SummaryRow[];
  currentT: number;
  onPickT: (T: number) => void;
  caption: string;
}

export function DoubleDescentChart({ rows, currentT, onPickT, caption }: Props) {
  const { data, layout, peak } = useMemo(() => build(rows, currentT), [rows, currentT]);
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
      {rows.length > 0 ? (
        <Plot
          data={data}
          layout={layout}
          onClickX={(x) => onPickT(Math.round(x))}
          ariaLabel={`Test and train loss against training set size T on a log axis. Test loss peaks at T = ${peak?.T}.`}
          className="plot plot--dd"
        />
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

function build(rows: SummaryRow[], currentT: number) {
  if (rows.length === 0) return { data: [] as Plotly.Data[], layout: {}, peak: null as SummaryRow | null };
  const Ts = rows.map((r) => r.T);
  const peak = rows.reduce((a, b) => (b.test_loss > a.test_loss ? b : a));
  const cur = rows.find((r) => r.T === currentT);
  const hoverLoss = 'T = %{x:,}<br>%{meta} = %{y:.4f}<extra></extra>';

  const data: Plotly.Data[] = [
    {
      type: 'scatter', mode: 'lines', x: Ts, y: rows.map((r) => r.frac_features), yaxis: 'y2',
      line: { color: alpha(color.feature, 0.55), width: 2, shape: 'spline', smoothing: 0.6 },
      meta: 'feature share', hovertemplate: 'T = %{x:,}<br>feature share = %{y:.2f}<extra></extra>',
    } as Plotly.Data,
    {
      type: 'scatter', mode: 'lines+markers', x: Ts, y: rows.map((r) => r.train_loss),
      line: { color: color.muted, width: 1.5, dash: 'dot' }, marker: { size: 5, color: color.muted },
      meta: 'train loss', hovertemplate: hoverLoss,
    } as Plotly.Data,
    {
      type: 'scatter', mode: 'lines+markers', x: Ts, y: rows.map((r) => r.test_loss),
      line: { color: color.ink, width: 2.5 }, marker: { size: 7, color: color.ink },
      meta: 'test loss', hovertemplate: hoverLoss,
    } as Plotly.Data,
    {
      type: 'scatter', mode: 'markers', x: [peak.T], y: [peak.test_loss], hoverinfo: 'skip',
      marker: { size: 22, color: alpha(color.data, 0.18), line: { color: color.data, width: 1.5 } },
    } as Plotly.Data,
  ];
  if (cur) {
    data.push({
      type: 'scatter', mode: 'markers', x: [cur.T], y: [cur.test_loss], hoverinfo: 'skip',
      marker: { size: 15, color: 'rgba(0,0,0,0)', line: { color: color.feature, width: 3 } },
    } as Plotly.Data);
  }

  const yMax = Math.max(...rows.map((r) => Math.max(r.test_loss, r.train_loss)));
  const layout: Partial<Plotly.Layout> = {
    ...plotBase,
    margin: { l: 52, r: 52, t: 12, b: 44 },
    hovermode: 'closest',
    xaxis: {
      type: 'log', title: { text: 'Training set size T (log scale)', font: { size: 12 } },
      gridcolor: color.rule, zeroline: false, tickfont: { family: font.mono, size: 11, color: color.faint },
      dtick: 1, minor: { showgrid: false },
      range: [Math.log10(Ts[0]) - 0.12, Math.log10(Ts[Ts.length - 1]) + 0.12],
    },
    yaxis: {
      title: { text: 'Loss', font: { size: 12 } }, gridcolor: color.rule, zeroline: false, rangemode: 'tozero',
      range: [0, yMax * 1.18], tickfont: { family: font.mono, size: 11, color: color.faint },
    },
    yaxis2: {
      overlaying: 'y', side: 'right', range: [0, 1.05], showgrid: false, zeroline: false,
      tickformat: '.0%', tick0: 0, dtick: 0.25, tickfont: { family: font.mono, size: 11, color: color.feature },
      title: { text: 'Feature share', font: { size: 12, color: color.feature } },
    },
    shapes: [
      {
        type: 'line', xref: 'x', yref: 'paper', x0: currentT, x1: currentT, y0: 0, y1: 1,
        line: { color: alpha(color.feature, 0.5), width: 1.5, dash: 'dash' },
      },
    ],
    annotations: [
      {
        x: Math.log10(peak.T), y: peak.test_loss, xref: 'x', yref: 'y', text: `test-loss peak  T = ${peak.T.toLocaleString()}`,
        showarrow: true, arrowhead: 0, arrowcolor: color.data, ax: 0, ay: -26,
        font: { color: color.data, size: 12, family: font.sans }, bgcolor: alpha(color.paper, 0.9),
      },
    ],
  };
  return { data, layout, peak };
}
