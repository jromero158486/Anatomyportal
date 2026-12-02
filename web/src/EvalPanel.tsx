import type { Evaluation } from "./api";

const COLORS: Record<string, string> = { nearest: "#9aa4b2", sdf: "#f2c94c", "random-walker": "#6fcf97" };
const W = 230;
const H = 120;
const PAD = 22;

export function EvalPanel({ run, organ }: { run: Evaluation; organ: string }) {
  const rows = run.rows.filter((r) => r.organ === organ);
  if (!rows.length) return null;
  const sparse = rows.filter((r) => r.k !== null);
  const models = rows.filter((r) => r.k === null);
  const ks = [...new Set(sparse.map((r) => r.k!))].sort((a, b) => a - b);
  const kMin = ks[0] ?? 0;
  const kMax = ks[ks.length - 1] ?? 1;
  const x = (k: number) => PAD + ((k - kMin) / Math.max(1, kMax - kMin)) * (W - 2 * PAD);
  const y = (d: number) => H - PAD - d * (H - 2 * PAD);
  const methods = [...new Set(sparse.map((r) => r.method))];
  return (
    <div className="evaluation" data-testid="evaluation" title={run.note}>
      <b>{run.metric_kind}</b> · Dice vs k · {run.name}
      <svg width={W} height={H} role="img" aria-label="Dice vs annotated slices">
        <line x1={PAD} y1={y(0)} x2={W - PAD} y2={y(0)} className="axis" />
        <line x1={PAD} y1={y(1)} x2={W - PAD} y2={y(1)} className="axis faint" />
        <text x={2} y={y(1) + 4}>1</text>
        <text x={2} y={y(0) + 4}>0</text>
        {ks.map((k) => (
          <text key={k} x={x(k) - 3} y={H - 6}>
            {k}
          </text>
        ))}
        {models.map((r) => (
          <line key={r.method} data-method={r.method} data-dice={r.dice} x1={PAD} x2={W - PAD} y1={y(r.dice)} y2={y(r.dice)} className="model">
            <title>{`${r.method} · Dice ${r.dice.toFixed(3)} (no annotation)`}</title>
          </line>
        ))}
        {methods.map((m) => {
          const pts = sparse.filter((r) => r.method === m).sort((a, b) => a.k! - b.k!);
          return (
            <g key={m} data-method={m} style={{ color: COLORS[m] ?? "#ccc" }}>
              <polyline points={pts.map((r) => `${x(r.k!)},${y(r.dice)}`).join(" ")} />
              {pts.map((r) => (
                <circle key={r.k} cx={x(r.k!)} cy={y(r.dice)} r={2.5} data-k={r.k} data-dice={r.dice}>
                  <title>{`${m} · k=${r.k} · Dice ${r.dice.toFixed(3)}`}</title>
                </circle>
              ))}
            </g>
          );
        })}
      </svg>
      <span className="keyline">
        {methods.map((m) => (
          <i key={m} style={{ color: COLORS[m] ?? "#ccc" }}>
            ● {m}
          </i>
        ))}
        {models.length > 0 && <i className="model">┄ models</i>}
      </span>
    </div>
  );
}
