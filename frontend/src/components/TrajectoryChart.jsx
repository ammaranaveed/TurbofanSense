import { Area, CartesianGrid, ComposedChart, Line, ReferenceArea, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { RUL_CAP, STATUS, statusKey } from "../lib/constants";

function TipBox({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  const key = statusKey(row.predicted);
  return (
    <div className="chart-tip">
      <div className="mono" style={{ opacity: 0.7, marginBottom: 6 }}>cycle {label}</div>
      <div><i style={{ background: STATUS[key].color }} /> Predicted <b>{row.predicted.toFixed(1)}</b></div>
      {row.reference !== undefined && <div><i style={{ background: "var(--ink-2)" }} /> Reference <b>{row.reference.toFixed(1)}</b></div>}
    </div>
  );
}

/** Predicted RUL at every cycle, the NASA reference (capped at 125) and a movable cursor. */
export default function TrajectoryChart({ cycles = [], trajectory = [], implied = [], cursor, windowSize, height = 340, showReference = true }) {
  const data = cycles.map((cycle, i) => ({
    cycle, predicted: trajectory[i],
    ...(showReference && implied.length ? { reference: Math.min(implied[i], RUL_CAP) } : {}),
  }));
  const at = cursor !== undefined ? data[cursor] : null;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data} margin={{ top: 12, right: 18, left: -14, bottom: 4 }}>
        <defs>
          <linearGradient id="traj-fill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.38" />
            <stop offset="100%" stopColor="var(--accent)" stopOpacity="0.02" />
          </linearGradient>
        </defs>
        <ReferenceArea y1={0} y2={15} fill="var(--crit)" fillOpacity={0.09} />
        <ReferenceArea y1={15} y2={40} fill="var(--warn)" fillOpacity={0.07} />
        <ReferenceArea y1={40} y2={80} fill="var(--watch)" fillOpacity={0.06} />
        <ReferenceArea y1={80} y2={140} fill="var(--good)" fillOpacity={0.05} />
        <CartesianGrid stroke="var(--line)" strokeDasharray="3 6" vertical={false} />
        <XAxis dataKey="cycle" tick={{ fill: "var(--muted)", fontSize: 12 }} tickLine={false} axisLine={{ stroke: "var(--line-strong)" }} minTickGap={36} />
        <YAxis domain={[0, 140]} ticks={[0, 15, 40, 80, 125]} tick={{ fill: "var(--muted)", fontSize: 12 }} tickLine={false} axisLine={false} />
        <Tooltip content={<TipBox />} cursor={{ stroke: "var(--line-strong)" }} />
        {windowSize && cycles.length > windowSize && <ReferenceLine x={cycles[windowSize - 1]} stroke="var(--teal)" strokeDasharray="4 4"
          label={{ value: "full window", position: "insideTopLeft", fill: "var(--teal)", fontSize: 11 }} />}
        <ReferenceLine y={RUL_CAP} stroke="var(--muted)" strokeDasharray="2 5" label={{ value: "cap 125", position: "insideTopRight", fill: "var(--muted)", fontSize: 11 }} />
        <Area dataKey="predicted" type="monotone" stroke="var(--accent)" strokeWidth={3} fill="url(#traj-fill)" dot={false}
          activeDot={{ r: 5, stroke: "var(--card-solid)", strokeWidth: 2 }} animationDuration={1100} />
        {showReference && <Line dataKey="reference" type="monotone" stroke="var(--ink-2)" strokeWidth={2} strokeDasharray="6 5" dot={false} animationDuration={1100} />}
        {at && <ReferenceLine x={at.cycle} stroke="var(--accent)" strokeWidth={1.5} />}
        {at && <ReferenceDot x={at.cycle} y={at.predicted} r={7} fill="var(--accent)" stroke="var(--card-solid)" strokeWidth={3} />}
      </ComposedChart>
    </ResponsiveContainer>
  );
}
