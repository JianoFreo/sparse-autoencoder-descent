interface Props {
  share: number | null; // Q_W / (Q_W + Q_h), in [0, 1]
}

/** One number for the regime switch: how much of the geometry lives in features vs. data points. */
export function RegimeMeter({ share }: Props) {
  const pct = share == null ? null : Math.round(share * 100);
  const verdict =
    share == null ? '' : share < 0.35 ? 'memorizing' : share > 0.65 ? 'generalizing' : 'in between';
  return (
    <div className="meter" role="group" aria-label="Fraction of geometry in features versus data points">
      <div className="meter__head">
        <span className="control__label">Geometry in features</span>
        <span className="meter__value">
          <strong className="num">{pct == null ? '--' : `${pct}%`}</strong>
          {verdict && <span className={`meter__verdict meter__verdict--${verdict.replace(' ', '-')}`}>{verdict}</span>}
        </span>
      </div>
      <div
        className="meter__track"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct ?? undefined}
        aria-valuetext={pct == null ? 'unknown' : `${pct}% of the geometry in features, ${verdict}`}
      >
        <div className="meter__fill" style={{ width: `${pct ?? 0}%` }} />
        <div className="meter__mid" />
      </div>
      <div className="meter__ends" aria-hidden="true">
        <span className="meter__end--data">Data points</span>
        <span className="meter__end--feat">Features</span>
      </div>
    </div>
  );
}
