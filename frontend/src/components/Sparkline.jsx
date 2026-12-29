import { motion } from "framer-motion";

export default function Sparkline({ data = [], width = 160, height = 44, color = "var(--accent)", max = 130 }) {
  if (data.length < 2) return <div style={{ width, height }} />;
  const step = width / (data.length - 1);
  const y = (v) => height - 4 - (Math.min(v, max) / max) * (height - 8);
  const line = data.map((v, i) => `${i === 0 ? "M" : "L"} ${(i * step).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");
  const area = `${line} L ${width} ${height} L 0 ${height} Z`;
  const id = `spark-${Math.abs(Math.round(data[0] * 7 + data.length * 13 + data[data.length - 1] * 3))}`;
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} aria-hidden="true" style={{ overflow: "visible" }}>
      <defs>
        <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.35" />
          <stop offset="100%" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={area} fill={`url(#${id})`} />
      <motion.path d={line} fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"
        initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 1.1, ease: "easeOut" }} />
      <circle cx={width} cy={y(data[data.length - 1])} r="3.5" fill={color} />
    </svg>
  );
}
