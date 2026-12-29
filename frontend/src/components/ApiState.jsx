import { AlertTriangle, RefreshCw } from "lucide-react";
import { useSlow } from "../lib/api";

export function Loading({ label = "Loading", loading = true, height = 220 }) {
  const slow = useSlow(loading);
  return (
    <div className="card" style={{ minHeight: height, display: "grid", placeItems: "center", textAlign: "center" }}>
      <div style={{ display: "grid", gap: 14, justifyItems: "center" }}>
        <div className="spinner" />
        <div style={{ fontWeight: 700 }}>{label}</div>
        {slow && <div style={{ color: "var(--ink-2)", maxWidth: 360, fontSize: 14 }}>
          The model server is waking up. Free servers sleep when idle, so the first request can take up to a minute.
        </div>}
      </div>
    </div>
  );
}

export function ErrorBox({ error, onRetry }) {
  return (
    <div className="callout warn" role="alert" style={{ alignItems: "center" }}>
      <AlertTriangle size={22} />
      <div className="grow">
        <div style={{ fontWeight: 700 }}>Something went wrong</div>
        <div style={{ color: "var(--ink-2)", fontSize: 14 }}>{error?.message || "Unknown error"}</div>
      </div>
      {onRetry && <button className="btn btn-ghost btn-sm" onClick={onRetry}><RefreshCw size={15} /> Retry</button>}
    </div>
  );
}

/** Render children(data) when the request finished, otherwise a loader or an error. */
export default function ApiState({ state, label, height, children }) {
  if (state.error) return <ErrorBox error={state.error} onRetry={state.reload} />;
  if (state.loading || !state.data) return <Loading label={label} height={height} loading={state.loading} />;
  return children(state.data);
}
