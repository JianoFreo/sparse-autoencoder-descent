import { useMemo } from 'react';
import katex from 'katex';

/** Renders a LaTeX string with KaTeX. Inline by default; pass block for display math. */
export function Tex({ children, block = false }: { children: string; block?: boolean }) {
  const html = useMemo(
    () => katex.renderToString(children, { displayMode: block, throwOnError: false, output: 'htmlAndMathml' }),
    [children, block],
  );
  return block ? (
    <div className="tex tex--block" dangerouslySetInnerHTML={{ __html: html }} />
  ) : (
    <span className="tex" dangerouslySetInnerHTML={{ __html: html }} />
  );
}
