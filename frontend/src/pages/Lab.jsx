import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { motion } from "framer-motion";
import { Trophy, TrendingDown, TrendingUp, Info, Copy, Check } from "lucide-react";
import Card from "../components/Card";
import Segmented from "../components/Segmented";
import ApiState from "../components/ApiState";
import AnimatedNumber from "../components/AnimatedNumber";
import { useApi } from "../lib/api";
import { ARCH_COLOR, ARCH_LABEL, SUBSETS } from "../lib/constants";

const ARCHS = ["mlp", "cnn", "lstm"];
const METRICS = [
  { value: "test_rmse", label: "Test RMSE", note: "cycles, lower is better" },
  { value: "test_mae", label: "Test MAE", note: "cycles, lower is better" },
  { value: "val_rmse", label: "Validation RMSE", note: "used to pick the model" },
  { value: "test_nasa_score", label: "NASA score", note: "late errors cost more, log scale" },
];

function Tip({ active, payload, label, metric }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tip">
      <div className="mono" style={{ opacity: 0.7, marginBottom: 6 }}>{label}</div>
      {payload.map((p) => <div key={p.dataKey}><i style={{ background: ARCH_COLOR[p.dataKey] }} /> {ARCH_LABEL[p.dataKey]} <b>{Number(p.value).toLocaleString(undefined, { maximumFractionDigits: metric === "test_nasa_score" ? 0 : 2 })}</b></div>)}
    </div>
  );
}

function Benchmark({ rows }) {
  const [metric, setMetric] = useState("test_rmse");
  const info = METRICS.find((m) => m.value === metric);
  const lookup = useMemo(() => Object.fromEntries(rows.map((r) => [`${r.subset}-${r.architecture}`, r])), [rows]);
  const data = SUBSETS.map((s) => ({ subset: s.id, ...Object.fromEntries(ARCHS.map((a) => [a, lookup[`${s.id}-${a}`]?.[metric]])) }));
  const bestOf = (id) => ARCHS.reduce((best, a) => ((lookup[`${id}-${a}`]?.val_rmse ?? Infinity) < (lookup[`${id}-${best}`]?.val_rmse ?? Infinity) ? a : best), ARCHS[0]);
  const bestVal = Object.fromEntries(SUBSETS.map((s) => [s.id, bestOf(s.id)]));
  const groupMean = (subsets) => Object.fromEntries(ARCHS.map((a) => [a, subsets.reduce((sum, id) => sum + (lookup[`${id}-${a}`]?.test_rmse ?? 0), 0) / subsets.length]));
  const one = groupMean(SUBSETS.filter((s) => s.conditions === 1).map((s) => s.id));
  const six = groupMean(SUBSETS.filter((s) => s.conditions === 6).map((s) => s.id));
  const avg = (o) => Object.values(o).reduce((a, b) => a + b, 0) / ARCHS.length;

  return (
    <div style={{ display: "grid", gap: 22 }}>
      <Card>
        <div className="card-title"><span>{info.label} by subset and model</span><span style={{ textTransform: "none", letterSpacing: 0, fontFamily: "var(--font-body)" }}>{info.note}</span></div>
        <div className="row" style={{ marginBottom: 18, justifyContent: "space-between" }}>
          <Segmented value={metric} onChange={setMetric} options={METRICS.map((m) => ({ value: m.value, label: m.label }))} />
          <span className="legend">{ARCHS.map((a) => <span key={a}><i style={{ background: ARCH_COLOR[a] }} /> {ARCH_LABEL[a]}</span>)}</span>
        </div>
        <ResponsiveContainer width="100%" height={340}>
          <BarChart data={data} margin={{ top: 10, right: 10, left: -6, bottom: 0 }} barGap={6} key={metric}>
            <CartesianGrid stroke="var(--line)" strokeDasharray="3 6" vertical={false} />
            <XAxis dataKey="subset" tick={{ fill: "var(--ink-2)", fontSize: 13, fontWeight: 700 }} tickLine={false} axisLine={{ stroke: "var(--line-strong)" }} />
            <YAxis tick={{ fill: "var(--muted)", fontSize: 12 }} tickLine={false} axisLine={false} scale={metric === "test_nasa_score" ? "log" : "auto"}
              domain={metric === "test_nasa_score" ? [100, "auto"] : [0, "auto"]} allowDataOverflow tickFormatter={(v) => (v >= 1000 ? `${v / 1000}k` : v)} />
            <Tooltip content={<Tip metric={metric} />} cursor={{ fill: "var(--accent-soft)" }} />
            {ARCHS.map((a) => <Bar key={a} dataKey={a} fill={ARCH_COLOR[a]} radius={[8, 8, 0, 0]} animationDuration={900} />)}
          </BarChart>
        </ResponsiveContainer>
      </Card>

      <div className="grid c3">
        <Card hoverable className="insight"><div className="insight-num"><AnimatedNumber value={avg(one)} decimals={1} /></div><div className="insight-label">mean test RMSE with <b>1</b> operating condition (FD001, FD003)</div></Card>
        <Card hoverable className="insight"><div className="insight-num" style={{ color: "var(--accent)" }}><AnimatedNumber value={avg(six)} decimals={1} /></div><div className="insight-label">mean test RMSE with <b>6</b> operating conditions (FD002, FD004)</div></Card>
        <Card hoverable className="insight"><div className="insight-num" style={{ color: "var(--teal)" }}><AnimatedNumber value={avg(six) / avg(one)} decimals={1} suffix="×" /></div><div className="insight-label">harder: the operating condition matters far more than the model type</div></Card>
      </div>

      <Card>
        <div className="card-title"><span>All results</span><span className="chip"><Trophy size={13} /> best by validation</span></div>
        <div className="scroll-x">
          <table className="data">
            <thead><tr><th>Subset</th><th>Model</th><th>Val RMSE</th><th>Test RMSE</th><th>Test MAE</th><th>NASA score</th><th>Train time</th></tr></thead>
            <tbody>
              {SUBSETS.flatMap((s) => ARCHS.map((a) => {
                const r = lookup[`${s.id}-${a}`];
                if (!r) return null;
                const best = bestVal[s.id] === a;
                return (
                  <tr key={`${s.id}-${a}`} className={best ? "best" : ""}>
                    <td>{s.id}</td>
                    <td><span className="dot" style={{ background: ARCH_COLOR[a] }} />{ARCH_LABEL[a]} {best && <Trophy size={14} style={{ color: "var(--gold)", verticalAlign: "-2px" }} />}</td>
                    <td>{r.val_rmse.toFixed(2)}</td><td>{r.test_rmse.toFixed(2)}</td><td>{r.test_mae.toFixed(2)}</td>
                    <td>{r.test_nasa_score.toLocaleString(undefined, { maximumFractionDigits: 0 })}</td><td>{Math.round(r.train_seconds)} s</td>
                  </tr>
                );
              }))}
            </tbody>
          </table>
        </div>
      </Card>
      <div className="callout"><Info size={22} /><div><b>Read the numbers honestly.</b> The LSTM has the lowest validation RMSE on every subset, but the gaps in test RMSE are
        often under one cycle and come from a single seed. On FD004 the CNN even has the lowest test RMSE. No model wins every metric, so these results do not prove that one architecture is clearly better.</div></div>
    </div>
  );
}

function Delta({ before, after, digits = 2, unit = "" }) {
  const change = after - before;
  const good = change < 0;
  const Icon = good ? TrendingDown : TrendingUp;
  return <span className="delta" style={{ "--c": good ? "var(--good)" : "var(--warn)" }}><Icon size={14} />{change > 0 ? "+" : ""}{change.toFixed(digits)}{unit}</span>;
}

const PARAM_LABELS = { learning_rate: "Learning rate", weight_decay: "Weight decay", batch_size: "Batch size", hidden_size: "Hidden size", num_layers: "Layers", dropout: "Dropout", window_size: "Window" };
const fmtParam = (k, v) => (k === "learning_rate" || k === "weight_decay" ? Number(v).toPrecision(3) : k === "dropout" ? Number(v).toFixed(1) : v);

function Tuning({ tuning }) {
  if (!tuning) return <div className="callout warn"><Info size={22} /><div>No tuning results in this bundle yet. Run <code>python main.py tune</code>.</div></div>;
  const trials = [...tuning.trials].filter((t) => t.value !== null).sort((a, b) => a.number - b.number);
  let best = Infinity;
  const data = trials.map((t) => { best = Math.min(best, t.value); return { number: t.number, value: t.value, best }; });
  const base = tuning.baseline, tuned = tuning.tuned;
  const rows = [
    ["Validation RMSE", base?.val_rmse, tuned.val_rmse, 2], ["Test RMSE", base?.test_rmse, tuned.test_rmse, 2],
    ["Test MAE", base?.test_mae, tuned.test_mae, 2], ["Test NASA score", base?.test_nasa_score, tuned.test_nasa_score, 1],
  ];
  return (
    <div style={{ display: "grid", gap: 22 }}>
      <div className="grid c2">
        <Card>
          <div className="card-title"><span>Optuna history · {ARCH_LABEL[tuning.architecture]} on {tuning.subset}</span><span className="chip">{tuning.n_trials} trials</span></div>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={data} margin={{ top: 10, right: 16, left: -8, bottom: 0 }}>
              <CartesianGrid stroke="var(--line)" strokeDasharray="3 6" vertical={false} />
              <XAxis dataKey="number" tick={{ fill: "var(--muted)", fontSize: 12 }} tickLine={false} axisLine={{ stroke: "var(--line-strong)" }} label={{ value: "trial", position: "insideBottomRight", offset: -2, fill: "var(--muted)", fontSize: 12 }} />
              <YAxis domain={["dataMin - 1", "dataMax + 1"]} tick={{ fill: "var(--muted)", fontSize: 12 }} tickLine={false} axisLine={false} tickFormatter={(v) => v.toFixed(0)} />
              <Tooltip contentStyle={{ background: "var(--card-solid)", border: "1px solid var(--line)", borderRadius: 12 }} formatter={(v) => Number(v).toFixed(2)} />
              {base && <ReferenceLine y={base.val_rmse} stroke="var(--muted)" strokeDasharray="4 5" label={{ value: "default settings", position: "insideTopRight", fill: "var(--muted)", fontSize: 11 }} />}
              <Line dataKey="value" name="trial" stroke="none" dot={{ r: 5, fill: "var(--teal)", stroke: "var(--card-solid)", strokeWidth: 2 }} isAnimationActive animationDuration={900} />
              <Line dataKey="best" name="best so far" type="stepAfter" stroke="var(--accent)" strokeWidth={3} dot={false} animationDuration={1200} />
            </LineChart>
          </ResponsiveContainer>
          <p className="hint">Objective: validation RMSE. The official test set was never used while tuning.</p>
        </Card>
        <Card>
          <div className="card-title"><span>Best hyperparameters</span></div>
          <div className="param-grid">
            {Object.entries(tuning.best_params).map(([k, v], i) => (
              <motion.div key={k} className="param" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.05 }}>
                <span>{PARAM_LABELS[k] || k}</span><b>{fmtParam(k, v)}</b>
              </motion.div>
            ))}
          </div>
          <p className="hint" style={{ marginTop: 14 }}>Search space: learning rate 1e-4 to 5e-3, weight decay 1e-6 to 1e-2, batch 64/128/256, hidden 32 to 128, 1 to 3 layers, dropout 0 to 0.5, window 20/30/40/50.</p>
        </Card>
      </div>
      <Card>
        <div className="card-title"><span>Default settings vs tuned settings</span></div>
        <div className="scroll-x"><table className="data">
          <thead><tr><th>Metric</th><th>Default</th><th>Tuned</th><th>Change</th></tr></thead>
          <tbody>{rows.map(([label, a, b, d]) => (
            <tr key={label}><td>{label}</td><td>{a?.toLocaleString(undefined, { maximumFractionDigits: d })}</td><td><b>{b.toLocaleString(undefined, { maximumFractionDigits: d })}</b></td>
              <td>{a !== undefined && <Delta before={a} after={b} digits={d} />}</td></tr>))}</tbody>
        </table></div>
      </Card>
      <div className="callout"><Info size={22} /><div><b>Mixed result, reported as it is.</b> Tuning lowered the validation RMSE and improved test MAE and NASA score, but the test RMSE is about 0.7 cycles higher.
        With 100 test engines and one seed that is within noise. The model is chosen by validation, never by test.</div></div>
    </div>
  );
}

const ARCH_INFO = {
  mlp: { steps: ["Window  (B, W, F)", "Flatten  (B, W·F)", "Linear + ReLU + Dropout  × L", "Linear → 1", "RUL  (B,)"], text: "Flattens the window and uses fully connected layers. It ignores the order of cycles, so it is the baseline to beat." },
  cnn: { steps: ["Window  (B, W, F)", "Transpose  (B, F, W)", "Conv1d + ReLU + MaxPool  × L", "Flatten → Linear + ReLU", "Linear → 1", "RUL  (B,)"], text: "Slides small filters over time and picks up local patterns such as a sudden rise in a sensor." },
  lstm: { steps: ["Window  (B, W, F)", "LSTM  × L (cycle by cycle)", "Last time step  (B, H)", "Linear + ReLU + Dropout", "Linear → 1", "RUL  (B,)"], text: "Reads the window cycle by cycle and keeps a memory of the trend. The best choice by validation on every subset." },
};

function Models({ rows }) {
  return (
    <div className="grid c3">
      {ARCHS.map((a) => {
        const params = rows.find((r) => r.architecture === a && r.subset === "FD001")?.n_parameters;
        return (
          <Card key={a} hoverable className="arch-card">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h3 style={{ fontSize: 26 }}><span className="dot big" style={{ background: ARCH_COLOR[a] }} />{ARCH_LABEL[a]}</h3>
              {params && <span className="chip mono">{params.toLocaleString()} params</span>}
            </div>
            <p style={{ color: "var(--ink-2)", margin: "10px 0 18px" }}>{ARCH_INFO[a].text}</p>
            <div className="arch-flow">
              {ARCH_INFO[a].steps.map((step, i) => <div key={step} className="arch-step" style={{ "--d": `${i * 0.22}s`, "--c": ARCH_COLOR[a] }}>{step}</div>)}
            </div>
          </Card>
        );
      })}
    </div>
  );
}

function Registry({ manifest }) {
  const [copied, setCopied] = useState(false);
  const entries = Object.values(manifest.subsets);
  const snippet = `import mlflow.pytorch\nmodel = mlflow.pytorch.load_model("models:/${manifest.model_name}@champion_fd001")`;
  const copy = async () => { try { await navigator.clipboard.writeText(snippet); setCopied(true); setTimeout(() => setCopied(false), 1600); } catch { /* blocked */ } };
  return (
    <div style={{ display: "grid", gap: 22 }}>
      <Card>
        <div className="card-title"><span>MLflow Model Registry · {manifest.model_name}</span></div>
        <div className="scroll-x"><table className="data">
          <thead><tr><th>Version</th><th>Alias</th><th>Subset</th><th>Model</th><th>Settings</th><th>Window</th><th>Sensors</th><th>Params</th><th>Val RMSE</th><th>Test RMSE</th></tr></thead>
          <tbody>{entries.map((e) => (
            <tr key={e.subset}>
              <td><b>v{e.registry?.version}</b></td><td><code>{e.registry?.alias}</code></td><td>{e.subset}</td>
              <td><span className="dot" style={{ background: ARCH_COLOR[e.architecture] }} />{ARCH_LABEL[e.architecture]}</td><td>{e.label}</td><td>{e.window_size}</td>
              <td>{e.n_features}</td><td>{e.n_parameters.toLocaleString()}</td>
              <td>{e.metrics?.val_rmse?.toFixed(2) ?? "–"}</td><td>{e.metrics?.test_rmse?.toFixed(2) ?? "–"}</td>
            </tr>))}</tbody>
        </table></div>
      </Card>
      <Card>
        <div className="card-title"><span>Load a registered model</span><button className="btn btn-ghost btn-sm" onClick={copy}>{copied ? <><Check size={14} /> Copied</> : <><Copy size={14} /> Copy</>}</button></div>
        <pre className="snippet">{snippet}</pre>
        <p className="hint" style={{ marginTop: 10 }}>This website runs the exported weights with NumPy, a re-implementation that is tested to match PyTorch's output.</p>
      </Card>
    </div>
  );
}

export default function Lab() {
  const overview = useApi("/api/overview");
  const [tab, setTab] = useState("benchmark");
  return (
    <div className="container stack">
      <div className="page-head">
        <div>
          <span className="eyebrow">Model lab</span>
          <h1 style={{ marginTop: 14 }}>The experiments behind the model</h1>
          <p>Twelve benchmark runs, an Optuna search and a registry, straight from the MLflow-tracked results.</p>
        </div>
        <Segmented value={tab} onChange={setTab} options={[{ value: "benchmark", label: "Benchmark" }, { value: "tuning", label: "Tuning" }, { value: "models", label: "Models" }, { value: "registry", label: "Registry" }]} />
      </div>
      <ApiState state={overview} label="Loading the results" height={380}>
        {({ manifest, results }) => (
          <motion.div key={tab} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.45 }}>
            {tab === "benchmark" && <Benchmark rows={results.benchmark || []} />}
            {tab === "tuning" && <Tuning tuning={results.tuning?.[0]} />}
            {tab === "models" && <Models rows={results.benchmark || []} />}
            {tab === "registry" && <Registry manifest={manifest} />}
          </motion.div>
        )}
      </ApiState>
    </div>
  );
}
