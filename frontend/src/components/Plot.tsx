import { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';

interface Props {
  data: Plotly.Data[];
  layout: Partial<Plotly.Layout>;
  onClickX?: (x: number) => void;
  ariaLabel: string;
  className?: string;
}

type PlotlyDiv = HTMLDivElement & {
  on?: (event: string, cb: (ev: { points?: { x?: unknown }[] }) => void) => void;
};

const CONFIG: Partial<Plotly.Config> = {
  displaylogo: false,
  responsive: true,
  modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d', 'toggleSpikelines'],
};

/** Thin wrapper around Plotly.react: updates in place, so animation frames stay cheap. */
export function Plot({ data, layout, onClickX, ariaLabel, className }: Props) {
  const ref = useRef<PlotlyDiv>(null);
  const clickRef = useRef(onClickX);
  clickRef.current = onClickX;
  const listening = useRef(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    void Plotly.react(el, data, { ...layout, autosize: true }, CONFIG).then(() => {
      // Plotly adds .on() to the div on first render; attach the click handler once.
      if (!listening.current && el.on) {
        el.on('plotly_click', (ev) => {
          const x = ev.points?.[0]?.x;
          if (typeof x === 'number') clickRef.current?.(x);
        });
        listening.current = true;
      }
    });
  }, [data, layout]);

  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);

  return <div ref={ref} className={className} role="img" aria-label={ariaLabel} />;
}
