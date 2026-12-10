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

/** Zoom factor, and the offset in px of the plot's centre. */
type Camera = { zoom: number; x: number; y: number };
const START_CAMERA: Camera = { zoom: 1, x: 0, y: 0 };
const MAX_ZOOM = 60;
const BUTTON_ZOOM = 1.6;

type View = { yaw: number; pitch: number };
const START_VIEW: View = { yaw: Math.PI / 4, pitch: 0.45 };

/** Screen x, y and depth (larger is nearer) of a point. */
type Project = (x: number, y: number, z: number) => [number, number, number];

/** Where the origin sits on screen when the camera has not moved. */
function plotCentre(width: number, height: number, is3D: boolean): [number, number] {
  if (is3D) return [width / 2, height / 2];
  return [(MARGIN.l + width - MARGIN.r) / 2, (MARGIN.t + height - MARGIN.b) / 2];
}

function projection(width: number, height: number, range: number, view: View | null, camera: Camera): Project {
  const centre = plotCentre(width, height, view !== null);
  const ox = centre[0] + camera.x;
  const oy = centre[1] + camera.y;
  if (!view) {
    const w = width - MARGIN.l - MARGIN.r;
    const h = height - MARGIN.t - MARGIN.b;
    const s = (Math.min(w, h) / 2 / range) * camera.zoom;
    return (x, y) => [ox + x * s, oy - y * s, 0];
  }
  const s = (((Math.min(width, height) / 2) * CUBE_SCALE) / range) * camera.zoom;
  const [cy, sy, cp, sp] = [Math.cos(view.yaw), Math.sin(view.yaw), Math.cos(view.pitch), Math.sin(view.pitch)];
  return (x, y, z) => {
    const side = -x * sy + y * cy;
    const toward = x * cy + y * sy;
    return [ox + side * s, oy - (z * cp - toward * sp) * s, toward * cp + z * sp];
  };
}

function drawAxes2D(ctx: CanvasRenderingContext2D, width: number, height: number, project: Project) {
  const x0 = MARGIN.l, x1 = width - MARGIN.r, y0 = height - MARGIN.b, y1 = MARGIN.t;
  const [ox, oy] = project(0, 0, 0);
  ctx.strokeStyle = color.rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (oy >= y1 && oy <= y0) { ctx.moveTo(x0, oy); ctx.lineTo(x1, oy); }
  if (ox >= x0 && ox <= x1) { ctx.moveTo(ox, y0); ctx.lineTo(ox, y1); }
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

/** Canvas scatter plot. Scroll or pinch to zoom, double-click to reset. Drag pans in 2D and rotates in 3D. */
export function Scatter({ figure, ariaLabel }: { figure: ScatterFigure; ariaLabel: string }) {
  const { ref, width, height } = useSize<HTMLDivElement>();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [view, setView] = useState(START_VIEW);
  const [hover, setHover] = useState<number | null>(null);
  const [camera, setCamera] = useState(START_CAMERA);
  const pointers = useRef(new Map<number, { x: number; y: number }>());

  const { coords, range } = figure;
  const is3D = coords.length === 3;
  const N = coords[0].length;
  const ready = width > 0 && height > 0;
  const project = useMemo(
    () => projection(width, height, range, is3D ? view : null, camera),
    [width, height, range, is3D, view, camera],
  );
  const at = useCallback(
    (r: number) => project(coords[0][r], coords[1][r], is3D ? coords[2][r] : 0),
    [project, coords, is3D],
  );

  useEffect(() => setHover(null), [figure, camera]);

  const reset = useCallback(() => {
    setCamera(START_CAMERA);
    setView(START_VIEW);
  }, []);
  useEffect(reset, [is3D, reset]);

  const pan = (dx: number, dy: number) =>
    setCamera((c) => {
      // Keep the plot from being dragged out of sight.
      const limit = (v: number, size: number) => Math.max(-size, Math.min(size, v));
      return { ...c, x: limit(c.x + dx, (width / 2) * c.zoom), y: limit(c.y + dy, (height / 2) * c.zoom) };
    });

  /** Zoom by `factor`, keeping the point at (px, py) where it is. Defaults to the centre of the plot. */
  const zoomBy = useCallback((factor: number, px?: number, py?: number) => {
    const [cx, cy] = plotCentre(width, height, is3D);
    setCamera((c) => {
      const zoom = Math.max(1, Math.min(MAX_ZOOM, c.zoom * factor));
      if (zoom === 1) return START_CAMERA;
      const k = zoom / c.zoom;
      return {
        zoom,
        x: ((px ?? cx) - cx) * (1 - k) + c.x * k,
        y: ((py ?? cy) - cy) * (1 - k) + c.y * k,
      };
    });
  }, [width, height, is3D]);

  // React's onWheel is passive, so it cannot stop the page from scrolling.
  const zoomed = camera.zoom > 1;
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (e.deltaY >= 0 && !zoomed) return; // already zoomed all the way out: scroll the page
      e.preventDefault();
      const box = el.getBoundingClientRect();
      const px = e.deltaY * (e.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16 : 1);
      const delta = Math.max(-100, Math.min(100, px));
      zoomBy(Math.exp(-delta * 0.002), e.clientX - box.left, e.clientY - box.top);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [ref, zoomed, zoomBy]);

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

    if (!is3D) {
      // Keep zoomed-in points off the axis labels. Setting canvas.width above clears the clip.
      ctx.beginPath();
      ctx.rect(MARGIN.l, MARGIN.t, width - MARGIN.l - MARGIN.r, height - MARGIN.t - MARGIN.b);
      ctx.clip();
    }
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
    const box = e.currentTarget.getBoundingClientRect();
    const held = pointers.current;
    const was = held.get(e.pointerId);
    if (was) {
      const now = { x: e.clientX, y: e.clientY };
      const dx = now.x - was.x;
      const dy = now.y - was.y;
      held.set(e.pointerId, now);
      if (held.size === 2) {
        const other = [...held.entries()].find(([id]) => id !== e.pointerId)![1];
        const before = Math.hypot(was.x - other.x, was.y - other.y);
        const after = Math.hypot(now.x - other.x, now.y - other.y);
        if (before > 0) zoomBy(after / before, (now.x + other.x) / 2 - box.left, (now.y + other.y) / 2 - box.top);
      } else if (is3D) {
        setView((v) => ({
          yaw: v.yaw - dx * 0.01,
          pitch: Math.max(-Math.PI / 2, Math.min(Math.PI / 2, v.pitch + dy * 0.01)),
        }));
      } else if (zoomed) {
        pan(dx, dy);
      }
      return;
    }
    const mx = e.clientX - box.left;
    const my = e.clientY - box.top;
    let best: number | null = null;
    let bestD = HOVER_PX ** 2;
    for (let r = 0; r < N; r++) {
      const [x, y] = at(r);
      if (!is3D && (x < MARGIN.l || x > width - MARGIN.r || y < MARGIN.t || y > height - MARGIN.b)) continue;
      const d = (x - mx) ** 2 + (y - my) ** 2;
      if (d <= bestD) { best = r; bestD = d; } // ties go to the vector drawn later, which is larger
    }
    setHover(best);
  };

  const tip = hover !== null && hover < N ? at(hover) : null;
  return (
    <div ref={ref} className={`plot plot--geometry ${is3D || zoomed ? 'plot--drag' : ''}`}
      onDoubleClick={reset}
      onPointerMove={onMove}
      onPointerLeave={() => setHover(null)}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
        setHover(null);
      }}
      onPointerUp={(e) => { pointers.current.delete(e.pointerId); }}
      onPointerCancel={(e) => { pointers.current.delete(e.pointerId); }}>
      <canvas ref={canvasRef} className="plot__layer" role="img" aria-label={ariaLabel} />
      <div className="zoom" role="group" aria-label="Zoom"
        onPointerDown={(e) => e.stopPropagation()} onDoubleClick={(e) => e.stopPropagation()}>
        <button className="zoom__btn" aria-label="Zoom in" title="Zoom in (or scroll)"
          disabled={camera.zoom >= MAX_ZOOM} onClick={() => zoomBy(BUTTON_ZOOM)}>+</button>
        <button className="zoom__btn" aria-label="Zoom out" title="Zoom out (or scroll)"
          disabled={!zoomed} onClick={() => zoomBy(1 / BUTTON_ZOOM)}>{'\u2212'}</button>
        <button className="zoom__btn" title="Reset the view (or double-click)" onClick={reset}>Reset</button>
      </div>
      {tip && (
        <div className={`tooltip ${tip[0] > width / 2 ? 'tooltip--left' : ''}`} style={{ left: tip[0], top: tip[1] }}>
          {figure.label(hover!).map((line) => <div key={line}>{line}</div>)}
        </div>
      )}
    </div>
  );
}
