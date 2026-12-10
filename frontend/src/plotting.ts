import { useEffect, useRef, useState } from 'react';

/** Round tick values covering [min, max], about `count` of them. */
export function niceTicks(min: number, max: number, count: number): number[] {
  const raw = (max - min) / count;
  if (!(raw > 0)) return [];
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = mag * ([1, 2, 5, 10].find((s) => s * mag >= raw) ?? 10);
  const out: number[] = [];
  for (let i = Math.ceil(min / step); i * step <= max * (1 + 1e-9); i++) out.push(i * step);
  return out;
}

/** Short tick label without floating-point noise. */
export const tickLabel = (v: number) => Number(v.toPrecision(6)).toLocaleString(undefined, { maximumFractionDigits: 6 });

/** Tracks an element's size in CSS pixels. */
export function useSize<E extends HTMLElement>() {
  const ref = useRef<E>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize({ width, height });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return { ref, ...size };
}
