import { STATUS } from "../lib/constants";

export default function StatusPill({ status, live = true, label }) {
  const meta = STATUS[status] || STATUS.healthy;
  return (
    <span className={`pill ${live ? "live" : ""}`} style={{ "--c": meta.color }}>
      <i />
      {label || meta.label}
    </span>
  );
}
