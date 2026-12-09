// The single source of design tokens. main.tsx writes these to CSS custom properties,
// and the Plotly charts read them from here, so the page and the charts always agree.

export const color = {
  paper: '#f6f4ef', // page background
  surface: '#ffffff', // panels
  sunken: '#efece5', // tracks, inactive controls
  ink: '#1c1d21', // primary text, test loss
  muted: '#5c5f66', // secondary text, train loss
  faint: '#8b8e94', // tertiary text, axis ticks
  rule: '#dedad1', // borders, grid lines
  feature: '#2150b8', // everything about W's columns
  featureSoft: '#dbe4f7',
  data: '#c2410c', // everything about training data points h_i
  dataSoft: '#f8dfd2',
  idle: '#b7b3aa', // small, unimportant vectors
  focus: '#2150b8',
} as const;

export const font = {
  sans: '"Inter", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif',
  serif: '"Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif',
  mono: '"JetBrains Mono", "Cascadia Mono", Consolas, "SFMono-Regular", monospace',
} as const;

export const space = { 1: '4px', 2: '8px', 3: '12px', 4: '16px', 5: '24px', 6: '32px', 7: '48px' } as const;
export const radius = { sm: '6px', md: '10px', lg: '14px', pill: '999px' } as const;

export function applyThemeToCSS(root: HTMLElement = document.documentElement): void {
  for (const [k, v] of Object.entries(color)) root.style.setProperty(`--c-${k}`, v);
  for (const [k, v] of Object.entries(font)) root.style.setProperty(`--f-${k}`, v);
  for (const [k, v] of Object.entries(space)) root.style.setProperty(`--s-${k}`, v);
  for (const [k, v] of Object.entries(radius)) root.style.setProperty(`--r-${k}`, v);
}

/** Hex color plus alpha, for per-point opacity in Plotly. */
export function alpha(hex: string, a: number): string {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a.toFixed(3)})`;
}

/** Shared Plotly layout defaults. */
export const plotBase = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(0,0,0,0)',
  font: { family: font.sans, color: color.muted, size: 12 },
  hoverlabel: { font: { family: font.mono, size: 12 }, bgcolor: color.surface, bordercolor: color.rule },
  showlegend: false,
} as const;
