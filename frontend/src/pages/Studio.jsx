import { useCallback, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Download, FileUp, Play, Sparkles, TriangleAlert, CircleCheck, Copy, Check } from "lucide-react";
import Card from "../components/Card";
import Gauge from "../components/Gauge";
import Segmented from "../components/Segmented";
import StatusPill from "../components/StatusPill";
import TrajectoryChart from "../components/TrajectoryChart";
import ApiState from "../components/ApiState";
import { API_BASE, get, request, useApi } from "../lib/api";
import { parseReadings, readingsToText } from "../lib/parse";
import { ARCH_LABEL, STATUS, SUBSETS } from "../lib/constants";

function Samples({ subset, onLoad }) {
  const fleet = useApi(`/api/fleet/${subset}`);
  const [busy, setBusy] = useState(null);
  const load = async (unit) => {
    setBusy(unit);
    try {
      const detail = await get(`/api/engines/${subset}/${unit}`);
      onLoad(readingsToText(detail.rows), `Engine ${unit} (${subset}), ${detail.cycles.length} cycles`);
    } finally { setBusy(null); }
  };
  if (!fleet.data) return <span className="hint">Loading samples…</span>;
  return (
    <div className="sample-row">
      {fleet.data.engines.slice(0, 8).map((e) => (
        <button key={e.unit_id} className="sample-btn" style={{ "--c": STATUS[e.status.key].color }} onClick={() => load(e.unit_id)} disabled={busy !== null}>
          <i /> #{e.unit_id} {busy === e.unit_id && <span className="spinner" style={{ width: 12, height: 12, borderWidth: 2 }} />}
        </button>
      ))}
    </div>
  );
}

export default function Studio() {
  const [subset, setSubset] = useState("FD001");
  const [text, setText] = useState("");
  const [source, setSource] = useState("");
  const [parsed, setParsed] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState(false);
  const [copied, setCopied] = useState(false);
  const fileInput = useRef(null);

  const setData = useCallback((value, label = "") => {
    setText(value); setSource(label); setResult(null); setError(null);
    setParsed(value.trim() ? parseReadings(value) : null);
  }, []);

  const readFile = (file) => {
    if (!file) return;
    if (file.size > 3_000_000) { setError({ message: "That file is larger than 3 MB." }); return; }
    const reader = new FileReader();
    reader.onload = () => setData(String(reader.result), file.name);
    reader.readAsText(file);
  };
  const run = async () => {
    if (!parsed || parsed.error) return;
    setBusy(true); setError(null);
    try { setResult(await request("/api/predict", { method: "POST", body: JSON.stringify({ subset, readings: parsed.readings, include_trajectory: true }) })); }
    catch (e) { setError(e); setResult(null); }
    finally { setBusy(false); }
  };
  const download = () => {
    const url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
    const a = document.createElement("a"); a.href = url; a.download = "engine.csv"; a.click(); URL.revokeObjectURL(url);
  };
  const snippet = `curl -X POST ${API_BASE}/api/predict \\\n  -H "Content-Type: application/json" \\\n  -d '{"subset": "${subset}", "readings": [{"setting_1": 0.0, "setting_2": 0.0, "setting_3": 100.0, "sensor_1": 518.67, "...": "..."}]}'`;
  const copy = async () => { try { await navigator.clipboard.writeText(snippet); setCopied(true); setTimeout(() => setCopied(false), 1600); } catch { /* clipboard blocked */ } };
  const ok = parsed && !parsed.error;

  return (
    <div className="container stack">
      <div className="page-head">
        <div>
          <span className="eyebrow">Your data</span>
          <h1 style={{ marginTop: 14 }}>Bring an engine, get a prediction</h1>
          <p>Paste a sensor history, drop a file, or load a sample. Your numbers go through exactly the same preprocessing and model as in training.</p>
        </div>
      </div>

      <div className="studio-grid">
        <div style={{ display: "grid", gap: 22 }}>
          <Card>
            <div className="card-title"><span>1 · Choose the model</span></div>
            <Segmented value={subset} onChange={(id) => { setSubset(id); setResult(null); }}
              options={SUBSETS.map((s) => ({ value: s.id, label: s.id, sub: `${s.conditions} cond · ${s.faults} fault` }))} />
            <p className="hint" style={{ marginTop: 12 }}>Use the model whose operating conditions match your engine: one condition (FD001, FD003) or six (FD002, FD004).</p>
          </Card>

          <Card>
            <div className="card-title"><span>2 · Give it the sensor history</span>{source && <span className="chip"><CircleCheck size={14} /> {source}</span>}</div>
            <div className={`drop ${drag ? "over" : ""}`} onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
              onDrop={(e) => { e.preventDefault(); setDrag(false); readFile(e.dataTransfer.files?.[0]); }} onClick={() => fileInput.current?.click()}>
              <FileUp size={26} />
              <div><b>Drop a .txt or .csv file</b> or click to browse</div>
              <span className="hint">24 columns (3 settings + 21 sensors), 26 columns (unit, cycle + those), or a header row with the column names.</span>
              <input ref={fileInput} type="file" accept=".txt,.csv,.dat,text/plain" hidden onChange={(e) => readFile(e.target.files?.[0])} />
            </div>
            <div className="field" style={{ marginTop: 16 }}>
              <label htmlFor="data-text">…or paste it here</label>
              <textarea id="data-text" className="textarea" spellCheck={false} placeholder={"cycle,setting_1,setting_2,setting_3,sensor_1,...\n1,-0.0007,-0.0004,100.0,518.67,..."}
                value={text} onChange={(e) => setData(e.target.value)} />
            </div>
            <div className="row" style={{ marginTop: 14 }}>
              <span className="hint">Samples from NASA's test files:</span>
              <Samples subset={subset} onLoad={setData} />
            </div>
          </Card>

          <AnimatePresence>
            {parsed && (
              <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                {parsed.error
                  ? <div className="callout warn" role="alert"><TriangleAlert size={22} /><div>{parsed.error}</div></div>
                  : <div className="callout"><CircleCheck size={22} /><div>
                      <b>{parsed.readings.length} cycles</b> read ({parsed.format}).{" "}
                      {parsed.warnings.map((w) => <span key={w}>{w} </span>)}
                      {parsed.readings.length < 30 && "Short histories are padded, so the estimate is rough."}
                    </div></div>}
              </motion.div>
            )}
          </AnimatePresence>

          <div className="row">
            <button className="btn btn-primary" onClick={run} disabled={!ok || busy}>
              {busy ? <span className="spinner" style={{ width: 18, height: 18, borderWidth: 2.5, borderTopColor: "#fff" }} /> : <Play size={18} />}
              {busy ? "Predicting…" : "Predict remaining life"}
            </button>
            <button className="btn btn-ghost" onClick={download} disabled={!text.trim()}><Download size={17} /> Download as CSV</button>
          </div>
          {error && <div className="callout warn" role="alert"><TriangleAlert size={22} /><div><b>Prediction failed.</b> {error.message}</div></div>}
        </div>

        <div style={{ display: "grid", gap: 22, alignContent: "start" }}>
          <Card instrument className="result-card">
            <div className="card-title"><span>Result</span>{result && <StatusPill status={result.status.key} />}</div>
            {result ? (
              <motion.div initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }} style={{ display: "grid", justifyItems: "center", gap: 10 }}>
                <Gauge value={result.predicted_rul} size={290} dark />
                <p className="advice">{result.status.advice}</p>
                <div className="gauge-facts" style={{ width: "100%" }}>
                  <div><span>Cycles read</span><b>{result.cycles_observed}</b></div>
                  <div><span>Model</span><b>{ARCH_LABEL[result.model.architecture]}</b></div>
                  <div><span>Window</span><b>{result.window_size}</b></div>
                </div>
                {result.padded && <div className="gauge-note">Your history is shorter than the model's window, so it was padded.</div>}
              </motion.div>
            ) : (
              <div className="empty-result"><Sparkles size={30} /><p>Your prediction will appear here.</p></div>
            )}
          </Card>
          {result?.trajectory && (
            <Card>
              <div className="card-title"><span>Predicted life, cycle by cycle</span></div>
              <TrajectoryChart cycles={result.trajectory.map((_, i) => i + 1)} trajectory={result.trajectory} windowSize={result.window_size} height={240} showReference={false} />
            </Card>
          )}
          <Card>
            <div className="card-title"><span>Use it from code</span>
              <button className="btn btn-ghost btn-sm" onClick={copy}>{copied ? <><Check size={14} /> Copied</> : <><Copy size={14} /> Copy</>}</button></div>
            <pre className="snippet">{snippet}</pre>
            <p className="hint" style={{ marginTop: 10 }}>The same model is available as a REST API. Interactive docs live at <code>/docs</code> on the API server.</p>
          </Card>
        </div>
      </div>
    </div>
  );
}
