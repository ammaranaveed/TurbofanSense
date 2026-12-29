import { motion } from "framer-motion";
import AnimatedNumber from "./AnimatedNumber";
import { GAUGE_MAX, STATUS, statusKey } from "../lib/constants";

const CX = 120, CY = 124, R = 92, START = 150, SWEEP = 240;
const point = (angle, radius = R) => [CX + radius * Math.cos((angle * Math.PI) / 180), CY + radius * Math.sin((angle * Math.PI) / 180)];
const arc = (from, to, radius = R) => {
  const [x1, y1] = point(from, radius), [x2, y2] = point(to, radius);
  return `M ${x1} ${y1} A ${radius} ${radius} 0 ${to - from > 180 ? 1 : 0} 1 ${x2} ${y2}`;
};
const angleOf = (value) => START + (Math.min(value, GAUGE_MAX) / GAUGE_MAX) * SWEEP;
const BANDS = [[0, 15, "crit"], [15, 40, "warn"], [40, 80, "watch"], [80, GAUGE_MAX, "good"]];

/** Animated radial gauge. `dark` = drawn on the dark instrument panel. */
export default function Gauge({ value, size = 280, dark = false, unit = "cycles left", compact = false }) {
  const v = Math.max(0, value ?? 0);
  const key = statusKey(v);
  const color = STATUS[key].color;
  const track = dark ? "rgba(255,255,255,0.1)" : "var(--line)";
  const fraction = Math.min(v, GAUGE_MAX) / GAUGE_MAX;
  const ticks = Array.from({ length: 14 }, (_, i) => i * 10);
  const [ex, ey] = point(angleOf(v));
  return (
    <div className="gauge" style={{ width: size, height: size * 0.86 }}>
      <svg viewBox="0 0 240 206" width={size} height={size * 0.86} aria-hidden="true">
        <defs>
          <filter id="gauge-glow" x="-30%" y="-30%" width="160%" height="160%">
            <feGaussianBlur stdDeviation="5" />
          </filter>
        </defs>
        {!compact && BANDS.map(([a, b, c]) => (
          <path key={c} d={arc(angleOf(a) + 0.8, angleOf(b) - 0.8, R + 14)} fill="none" strokeWidth="3.5" strokeLinecap="round"
            style={{ stroke: `var(--${c})`, opacity: dark ? 0.7 : 0.5 }} />
        ))}
        {!compact && ticks.map((t) => {
          const [x1, y1] = point(angleOf(t), R - 16), [x2, y2] = point(angleOf(t), R - 9);
          return <line key={t} x1={x1} y1={y1} x2={x2} y2={y2} stroke={dark ? "rgba(255,255,255,0.35)" : "var(--line-strong)"} strokeWidth="1.5" />;
        })}
        <path d={arc(START, START + SWEEP)} fill="none" stroke={track} strokeWidth={compact ? 14 : 16} strokeLinecap="round" />
        <motion.path d={arc(START, START + SWEEP)} fill="none" strokeWidth={compact ? 14 : 16} strokeLinecap="round"
          style={{ stroke: color, opacity: 0.55 }} filter="url(#gauge-glow)" pathLength={1}
          initial={{ pathLength: 0 }} animate={{ pathLength: Math.max(fraction, 0.004) }} transition={{ type: "spring", stiffness: 60, damping: 18 }} />
        <motion.path d={arc(START, START + SWEEP)} fill="none" strokeWidth={compact ? 14 : 16} strokeLinecap="round"
          style={{ stroke: color }} pathLength={1}
          initial={{ pathLength: 0 }} animate={{ pathLength: Math.max(fraction, 0.004) }} transition={{ type: "spring", stiffness: 60, damping: 18 }} />
        <motion.circle r={compact ? 5 : 6.5} fill={dark ? "#fff" : "var(--card-solid)"} strokeWidth="3" style={{ stroke: color }}
          initial={false} animate={{ cx: ex, cy: ey }} transition={{ type: "spring", stiffness: 60, damping: 18 }} />
      </svg>
      <div className="gauge-center" style={{ color: dark ? "var(--instrument-ink)" : "var(--ink)" }}>
        <div className="gauge-value" style={{ fontSize: size * (compact ? 0.24 : 0.25) }}>
          <AnimatedNumber value={v} decimals={v < 100 ? 1 : 0} duration={0.9} />
        </div>
        {!compact && <div className="gauge-unit">{unit}</div>}
      </div>
    </div>
  );
}
