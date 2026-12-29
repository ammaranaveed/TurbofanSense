import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { sensorCode, sensorUnit } from "../lib/constants";

export const SENSOR_COLORS = ["var(--accent)", "var(--teal)", "var(--gold)", "#5b6cf0", "#d6457a", "var(--good)"];

function SensorTip({ active, payload, label, selected, raw }) {
  if (!active || !payload?.length) return null;
  const index = payload[0].payload.__i;
  return (
    <div className="chart-tip">
      <div className="mono" style={{ opacity: 0.7, marginBottom: 6 }}>cycle {label}</div>
      {selected.map((id, k) => (
        <div key={id}><i style={{ background: SENSOR_COLORS[k % SENSOR_COLORS.length] }} /> {sensorCode(id)}{" "}
          <b>{raw[id][index]}</b> <span style={{ opacity: 0.6 }}>{sensorUnit(id)}</span></div>
      ))}
    </div>
  );
}

/** Normalised sensor traces (z-scores) so different units share one axis. */
export default function SensorChart({ cycles, normalised, raw, selected, cursorCycle, height = 300 }) {
  const data = cycles.map((cycle, i) => {
    const row = { cycle, __i: i };
    selected.forEach((id) => { row[id] = normalised[id][i]; });
    return row;
  });
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 10, right: 18, left: -10, bottom: 4 }}>
        <CartesianGrid stroke="var(--line)" strokeDasharray="3 6" vertical={false} />
        <XAxis dataKey="cycle" tick={{ fill: "var(--muted)", fontSize: 12 }} tickLine={false} axisLine={{ stroke: "var(--line-strong)" }} minTickGap={36} />
        <YAxis tick={{ fill: "var(--muted)", fontSize: 12 }} tickLine={false} axisLine={false} tickFormatter={(v) => v.toFixed(0)} />
        <Tooltip content={<SensorTip selected={selected} raw={raw} />} cursor={{ stroke: "var(--line-strong)" }} />
        {selected.map((id, k) => (
          <Line key={id} dataKey={id} type="monotone" stroke={SENSOR_COLORS[k % SENSOR_COLORS.length]} strokeWidth={2.2} dot={false} animationDuration={900} />
        ))}
        {cursorCycle !== undefined && <ReferenceLine x={cursorCycle} stroke="var(--accent)" strokeWidth={1.5} />}
      </LineChart>
    </ResponsiveContainer>
  );
}
