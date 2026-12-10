import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent } from 'react';
import { niceTicks, tickLabel, useSize } from '../plotting';
import { color, font } from '../theme';

/** Vectors in 2D or 3D, in draw order. coords[k][r] is coordinate k of the r-th vector. */
export interface ScatterFigure {
  coords: number[][];
  sizes: Float64Array; // diameters in px
  colors: string[];
  rays: number[]; // positions (into coords) that get a line from the origin
  rayColor: string;
  range: number; // half-width of the axes
  label: (r: number) => string[]; // tooltip lines
}

const MARGIN = { l: 40, r: 8, t: 8, b: 28 };
const HOVER_PX = 10;
const SIZE_3D = 0.55;
const CUBE_SCALE = 0.62; // leaves room for the cube's corners at any angle

type View = { yaw: number; pitch: number };
const START_VIEW: View = { yaw: Math.PI / 4, pitch: 0.45 };

/** Screen x, y and depth (larger is nearer) of a point. */
type Project = (x: number, y: number, z: number) => [number, number, number];

function projection(width: number, height: number, range: number, view: View | null): Project {
  if (!view) {
    const w = width - MARGIN.l - MARGIN.r;
    const h = height - MARGIN.t - MARGIN.b;
    const s = Math.min(w, h) / 2 / range;
    const cx = MARGIN.l + w / 2;
    const cy = MARGIN.t + h / 2;
    return (x, y) => [cx + x * s, cy - y * s, 0];
  }
  const s = ((Math.min(width, height) / 2) * CUBE_SCALE) / range;
  const [cy, sy, cp, sp] = [Math.cos(view.yaw), Math.sin(view.yaw), Math.cos(view.pitch), Math.sin(view.pitch)];
  return (x, y, z) => {
    const side = -x * sy + y * cy;
    const toward = x * cy + y * sy;
    return [width / 2 + side * s, height / 2 - (z * cp - toward * sp) * s, toward * cp + z * sp];
  };
}

function drawAxes2D(ctx: CanvasRenderingContext2D, width: number, height: number, project: Project) {
  const x0 = MARGIN.l, x1 = width - MARGIN.r, y0 = height - MARGIN.b, y1 = MARGIN.t;
  const [ox, oy] = project(0, 0, 0);
  ctx.strokeStyle = color.rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x0, oy); ctx.lineTo(x1, oy);
  ctx.moveTo(ox, y0); ctx.lineTo(ox, y1);
  const perUnit = project(1, 0, 0)[0] - ox;
  const xs = niceTicks((x0 - ox) / perUnit, (x1 - ox) / perUnit, 6);
  const ys = niceTicks((oy - y0) / perUnit, (oy - y1) / perUnit, 5);
  for (const v of xs) { const x = ox + v * perUnit; ctx.moveTo(x, y0); ctx.lineTo(x, y0 + 3); }
  for (const v of ys) { const y = oy - v * perUnit; ctx.moveTo(x0, y); ctx.lineTo(x0 - 3, y); }
  ctx.stroke();
  ctx.fillStyle = color.faint;
  ctx.font = `10px ${font.mono}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const v of xs) ctx.fillText(tickLabel(v), ox + v * perUnit, y0 + 6);
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const v of ys) ctx.fillText(tickLabel(v), x0 - 6, oy - v * perUnit);
}

function drawAxes3D(ctx: CanvasRenderingContext2D, range: number, project: Project) {
  ctx.strokeStyle = color.rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  const line = (a: number[], b: number[]) => {
    const p = project(a[0], a[1], a[2]);
    const q = project(b[0], b[1], b[2]);
    ctx.moveTo(p[0], p[1]);
    ctx.lineTo(q[0], q[1]);
  };
  for (let k = 0; k < 3; k++) {
    const at = (along: number, u: number, v: number) => {
      const p = [0, 0, 0];
      p[k] = along; p[(k + 1) % 3] = u; p[(k + 2) % 3] = v;
      return p;
    };
    line(at(-range, 0, 0), at(range, 0, 0));
    for (const u of [-range, range]) for (const v of [-range, range]) line(at(-range, u, v), at(range, u, v));
  }
  ctx.stroke();
}

/** Canvas scatter plot. In 3D, drag to rotate. */
export function Scatter({ figure, ariaLabel }: { figure: ScatterFigure; ariaLabel: string }) {
  const { ref, width, height } = useSize<HTMLDivElement>();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [view, setView] = useState(START_VIEW);
  const [hover, setHover] = useState<number | null>(null);
  const drag = useRef<{ x: number; y: number } | null>(null);

  const { coords, range } = figure;
  const is3D = coords.length === 3;
  const N = coords[0].length;
  const ready = width > 0 && height > 0;
  const project = useMemo(
    () => projection(width, height, range, is3D ? view : null),
    [width, height, range, is3D, view],
  );
  const at = useCallback(
    (r: number) => project(coords[0][r], coords[1][r], is3D ? coords[2][r] : 0),
    [project, coords, is3D],
  );

  useEffect(() => setHover(null), [figure]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx || !ready) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (is3D) drawAxes3D(ctx, range, project);
    else drawAxes2D(ctx, width, height, project);

    const [ox, oy] = project(0, 0, 0);
    ctx.strokeStyle = figure.rayColor;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (const r of figure.rays) {
      const [x, y] = at(r);
      ctx.moveTo(ox, oy);
      ctx.lineTo(x, y);
    }
    ctx.stroke();

    const points = Array.from({ length: N }, (_, r) => at(r));
    const order = points.map((_, r) => r);
    if (is3D) order.sort((a, b) => points[a][2] - points[b][2]);
    const scale = is3D ? SIZE_3D : 1;
    for (const r of order) {
      ctx.fillStyle = figure.colors[r];
      ctx.beginPath();
      ctx.arc(points[r][0], points[r][1], (figure.sizes[r] * scale) / 2, 0, 2 * Math.PI);
      ctx.fill();
    }
  }, [figure, width, height, ready, is3D, N, range, project, at]);

  const onMove = (e: PointerEvent<HTMLDivElement>) => {
    if (drag.current) {
      const dx = e.clientX - drag.current.x;
      const dy = e.clientY - drag.current.y;
      drag.current = { x: e.clientX, y: e.clientY };
      setView((v) => ({
        yaw: v.yaw - dx * 0.01,
        pitch: Math.max(-Math.PI / 2, Math.min(Math.PI / 2, v.pitch + dy * 0.01)),
      }));
      return;
    }
    const box = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - box.left;
    const my = e.clientY - box.top;
    let best: number | null = null;
    let bestD = HOVER_PX ** 2;
    for (let r = 0; r < N; r++) {
      const [x, y] = at(r);
      const d = (x - mx) ** 2 + (y - my) ** 2;
      if (d <= bestD) { best = r; bestD = d; } // ties go to the vector drawn later, which is larger
    }
    setHover(best);
  };

  const tip = hover !== null && hover < N ? at(hover) : null;
  return (
    <div ref={ref} className={`plot ${is3D ? 'plot--3d' : ''}`} role="img" aria-label={ariaLabel}
      onPointerMove={onMove}
      onPointerLeave={() => setHover(null)}
      onPointerDown={(e) => {
        if (!is3D) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current = { x: e.clientX, y: e.clientY };
        setHover(null);
      }}
      onPointerUp={() => { drag.current = null; }}
      onPointerCancel={() => { drag.current = null; }}>
      <canvas ref={canvasRef} className="plot__layer" />
      {tip && (
        <div className={`tooltip ${tip[0] > width / 2 ? 'tooltip--left' : ''}`} style={{ left: tip[0], top: tip[1] }}>
          {figure.label(hover!).map((line) => <div key={line}>{line}</div>)}
        </div>
      )}
    </div>
  );
}
