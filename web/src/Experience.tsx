import { useState } from "react";
import { type Context, fmt } from "./api";
function Trace({
  a,
  b = [],
  time,
  units,
}: {
  a: number[];
  b?: number[];
  time: number[];
  units: string;
}) {
  const [i, seek] = useState(
    Math.min(
      a.length - 1,
      Math.max(
        0,
        time.findIndex((t) => t >= 0),
      ),
    ),
  );
  const hi = Math.max(...a, ...b, 0),
    lo = Math.min(...a, ...b, 0),
    X = (j: number) => 8 + (584 * j) / Math.max(a.length - 1, 1),
    Y = (v: number) => 134 - ((v - lo) * 125) / (hi - lo || 1);
  if (!a.length) return <small>No samples in this slice.</small>;
  return (
    <div style={{ background: "var(--wash)", padding: 14, borderRadius: 10 }}>
      <svg
        viewBox="0 0 600 145"
        width="100%"
        role="img"
        aria-label="Signal comparison"
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          seek(
            Math.min(
              a.length - 1,
              Math.max(
                0,
                Math.round(
                  ((((e.clientX - box.x) * 600) / box.width - 8) / 584) *
                    (a.length - 1),
                ),
              ),
            ),
          );
        }}
      >
        {Array.from({ length: 25 }, (_, k) => (
          <line
            key={k}
            x1={8 + (k * 584) / 24}
            x2={8 + (k * 584) / 24}
            y1="6"
            y2="139"
            stroke="var(--line)"
          />
        ))}
        <path d={"M8 " + Y(0) + "h584"} stroke="var(--weak)" />
        {[a, b].map((vs, k) => (
          <polyline
            key={k}
            points={vs.map((v, j) => X(j) + "," + Y(v)).join(" ")}
            stroke={k ? "var(--alt)" : "var(--primary)"}
            strokeWidth="2.5"
            fill="none"
            strokeLinejoin="round"
          />
        ))}
        <line
          x1={X(i)}
          x2={X(i)}
          y1={0}
          y2={145}
          stroke="var(--ink)"
          strokeDasharray="3 2"
        />
        <circle cx={X(i)} cy={Y(a[i])} r="4" fill="var(--primary)" />
      </svg>
      <input
        aria-label="Inspect time"
        type="range"
        min={0}
        max={a.length - 1}
        value={i}
        onChange={(e) => seek(+e.target.value)}
        style={{ width: "100%", accentColor: "var(--primary)" }}
      />
      <div className="rail sm" style={{ marginTop: 10 }}>
        <span data-testid="cursor">
          {fmt(time[i])} {units}
        </span>
        <b style={{ color: "var(--primary)" }}>{fmt(a[i])}</b>
        {b.length > 0 && <b style={{ color: "var(--alt)" }}>{fmt(b[i])}</b>}
      </div>
    </div>
  );
}
export default function Experience({ run }: Context) {
  const e = run.extra;
  const groups = e.waveforms.class_averages,
    keys = Object.keys(groups).filter((k) => groups[k]?.mean_mv?.length);
  const [choice, select] = useState(keys.includes("V") ? "V" : keys[0]);
  const m = e.per_class_metrics.find((v: any) => v.class_code === choice);
  return (
    <section className="panel feature">
      <div className="sectionhead">
        <div>
          <div className="eyebrow">
            Waveform inspection · {e.sampling_rate_hz} Hz
          </div>
          <h2>At the annotated beat</h2>
        </div>
        <div className="seg">
          {keys.map((k) => (
            <button
              key={k}
              aria-pressed={k === choice}
              onClick={() => select(k)}
            >
              {k}
            </button>
          ))}
        </div>
      </div>
      {choice && (
        <>
          <div className="rail" style={{ marginBottom: 12 }}>
            <h3 className="em">{m?.class_name ?? choice} · mV</h3>
            {choice !== "N" && <small>Reference in orange · N</small>}
          </div>
          <Trace
            key={choice}
            a={groups[choice].mean_mv}
            b={choice !== "N" ? groups.N?.mean_mv : []}
            time={e.time_ms}
            units="ms"
          />
          {m && (
            <div className="inspect">
              <div>
                <small>Beats</small>
                <b>{fmt(m.support)}</b>
              </div>
              <div>
                <small>Recall</small>
                <b>{fmt(m.recall_pct)}%</b>
              </div>
              <div>
                <small>Precision</small>
                <b>{fmt(m.precision_pct)}%</b>
              </div>
            </div>
          )}
        </>
      )}
      <small className="hint">
        Class averages are aligned at the annotated peak. The plot is an
        educational comparison of historical signals and has no diagnostic use.
      </small>
    </section>
  );
}
