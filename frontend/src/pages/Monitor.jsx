import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { AnimatePresence, motion } from "framer-motion";
import { Pause, Play, RotateCcw, Info, Activity, Layers, Cpu, Timer } from "lucide-react";
import Card from "../components/Card";
import Gauge from "../components/Gauge";
import Segmented from "../components/Segmented";
import StatusPill from "../components/StatusPill";
import TrajectoryChart from "../components/TrajectoryChart";
import SensorChart, { SENSOR_COLORS } from "../components/SensorChart";
import ApiState from "../components/ApiState";
import { useApi } from "../lib/api";
import { ARCH_LABEL, RUL_CAP, STATUS, SUBSETS, sensorCode, sensorName, statusKey } from "../lib/constants";

const DEFAULT_SENSORS = ["sensor_4", "sensor_11", "sensor_12", "sensor_15", "sensor_7", "sensor_2"];

function EngineRail({ engines, selected, onSelect }) {
  const box = useRef(null);
  useEffect(() => {  // keep the chosen engine in view
    const node = box.current?.querySelector(".rail-item.on");
    if (node && box.current) box.current.scrollTo({ left: node.offsetLeft - box.current.clientWidth / 2 + node.clientWidth / 2, behavior: "smooth" });
  }, [selected, engines]);
  return (
    <div className="rail" role="listbox" aria-label="Choose an engine" ref={box}>
      {engines.map((engine) => {
        const on = engine.unit_id === selected;
        return (
          <button key={engine.unit_id} role="option" aria-selected={on} className={`rail-item ${on ? "on" : ""}`} onClick={() => onSelect(engine.unit_id)}
            style={{ "--c": STATUS[engine.status.key].color }}>
            <span className="rail-dot" />
            <span className="rail-id">#{engine.unit_id}</span>
            <span className="rail-meta">{engine.predicted_rul.toFixed(0)} left · {engine.cycles} cycles</span>
          </button>
        );
      })}
    </div>
  );
}

function Cockpit({ detail, model }) {
  const n = detail.cycles.length;
  const [index, setIndex] = useState(n - 1);
  const [playing, setPlaying] = useState(false);
  const [selected, setSelected] = useState(() => DEFAULT_SENSORS.filter((s) => detail.features.includes(s)).slice(0, 4));
  const timer = useRef(null);

  useEffect(() => { setIndex(n - 1); setPlaying(false); }, [detail.unit_id, detail.cycles, n]);
  useEffect(() => {
    if (!playing) return undefined;
    timer.current = setInterval(() => {
      setIndex((i) => {
        if (i >= n - 1) { setPlaying(false); return n - 1; }
        return i + Math.max(1, Math.round(n / 160));
      });
    }, 45);
    return () => clearInterval(timer.current);
  }, [playing, n]);

  const predicted = detail.trajectory[Math.min(index, n - 1)];
  const reference = Math.min(detail.implied_actual[Math.min(index, n - 1)], RUL_CAP);
  const status = statusKey(predicted);
  const cycle = detail.cycles[Math.min(index, n - 1)];
  const early = cycle < detail.reliable_from_cycle;
  const atEnd = index >= n - 1;
  const toggleSensor = (id) => setSelected((cur) => (cur.includes(id) ? cur.filter((s) => s !== id) : cur.length >= 6 ? cur : [...cur, id]));

  return (
    <>
      <div className="monitor-grid">
        <Card instrument className="gauge-card">
          <div className="card-title">
            <span>Remaining useful life</span>
            <StatusPill status={status} />
          </div>
          <div style={{ display: "grid", placeItems: "center", padding: "6px 0 4px" }}>
            <Gauge value={predicted} size={300} dark />
          </div>
          <AnimatePresence mode="wait">
            <motion.p key={status} className="advice" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }} transition={{ duration: 0.25 }}>
              {STATUS[status].advice}
            </motion.p>
          </AnimatePresence>
          <div className="gauge-facts">
            <div><span>As of cycle</span><b>{cycle}</b></div>
            <div><span>{atEnd ? "NASA label" : "Reference"}</span><b>{atEnd ? detail.actual_rul : reference.toFixed(0)}</b></div>
            <div><span>Difference</span><b>{(predicted - (atEnd ? detail.actual_rul : reference)).toFixed(1)}</b></div>
          </div>
          {early && <div className="gauge-note"><Info size={15} /> Fewer than {detail.reliable_from_cycle} cycles so far: the window is padded, so this early estimate is less reliable.</div>}
        </Card>

        <div style={{ display: "grid", gap: 22 }}>
          <Card>
            <div className="card-title">
              <span>Predicted life curve</span>
              <span className="legend"><i style={{ background: "var(--accent)" }} /> model <i style={{ background: "var(--ink-2)" }} /> NASA reference (capped at 125)</span>
            </div>
            <TrajectoryChart cycles={detail.cycles} trajectory={detail.trajectory} implied={detail.implied_actual}
              cursor={Math.min(index, n - 1)} windowSize={model.window_size} />
          </Card>
          <Card className="time-machine">
            <div className="card-title"><span>Time machine</span><span className="mono" style={{ textTransform: "none", letterSpacing: 0 }}>cycle {cycle} of {detail.cycles[n - 1]}</span></div>
            <div className="tm-row">
              <button className="btn btn-primary btn-sm" onClick={() => { if (atEnd) setIndex(0); setPlaying((p) => !p); }}>
                {playing ? <><Pause size={16} /> Pause</> : <><Play size={16} /> {atEnd ? "Replay life" : "Play life"}</>}
              </button>
              <input type="range" min={0} max={n - 1} value={Math.min(index, n - 1)} onChange={(e) => { setPlaying(false); setIndex(Number(e.target.value)); }}
                className="range" aria-label="Move through the engine's life" style={{ "--p": `${(Math.min(index, n - 1) / Math.max(1, n - 1)) * 100}%` }} />
              <button className="icon-btn" onClick={() => { setPlaying(false); setIndex(n - 1); }} aria-label="Jump to the latest cycle" title="Jump to the latest cycle"><RotateCcw size={18} /></button>
            </div>
            <p className="hint">Drag the slider to see what the model would have said at an earlier cycle. The gauge and the cursor follow.</p>
          </Card>
        </div>
      </div>

      <Card>
        <div className="card-title"><span>Sensor explorer</span><span style={{ textTransform: "none", letterSpacing: 0, fontFamily: "var(--font-body)" }}>pick up to 6 · values are normalised (z-scores)</span></div>
        <div className="sensor-chips">
          {detail.features.map((id) => {
            const k = selected.indexOf(id);
            return (
              <button key={id} className={`sensor-chip ${k >= 0 ? "on" : ""}`} onClick={() => toggleSensor(id)} title={sensorName(id)}
                style={k >= 0 ? { "--c": SENSOR_COLORS[k % SENSOR_COLORS.length] } : undefined}>
                <i />{sensorCode(id)}
              </button>
            );
          })}
        </div>
        {selected.length ? (
          <SensorChart cycles={detail.cycles} normalised={detail.normalised} raw={detail.raw} selected={selected} cursorCycle={cycle} />
        ) : <div className="hint" style={{ padding: 40, textAlign: "center" }}>Choose at least one sensor.</div>}
      </Card>

      <div className="grid c4">
        {[
          { icon: Cpu, k: "Model", v: ARCH_LABEL[model.architecture], s: `${model.n_parameters.toLocaleString()} parameters` },
          { icon: Layers, k: "Window", v: `${model.window_size} cycles`, s: `${model.n_features} sensors kept` },
          { icon: Activity, k: "Operating regimes", v: model.condition_aware ? `${model.n_regimes} (KMeans)` : "1", s: model.condition_aware ? "normalised per regime" : "one global scaling" },
          { icon: Timer, k: "Registry", v: `v${model.registry?.version ?? "?"}`, s: model.registry?.alias ?? "" },
        ].map((item) => {
          const Icon = item.icon;
          return (
            <Card key={item.k} hoverable className="mini">
              <Icon size={20} style={{ color: "var(--accent)" }} />
              <div className="kv"><span className="k">{item.k}</span><span className="v">{item.v}</span><span className="s">{item.s}</span></div>
            </Card>
          );
        })}
      </div>
    </>
  );
}

export default function Monitor() {
  const [params, setParams] = useSearchParams();
  const subset = (params.get("subset") || "FD001").toUpperCase();
  const fleet = useApi(`/api/fleet/${subset}`);
  const engines = fleet.data?.engines || [];
  const requested = Number(params.get("engine")) || null;
  const unit = useMemo(() => {
    if (!engines.length) return null;
    if (requested && engines.some((e) => e.unit_id === requested)) return requested;
    return [...engines].sort((a, b) => a.predicted_rul - b.predicted_rul)[0].unit_id;
  }, [engines, requested]);
  const detail = useApi(unit ? `/api/engines/${subset}/${unit}` : null);

  const set = (next) => setParams({ subset, ...(unit ? { engine: unit } : {}), ...next }, { replace: true });
  return (
    <div className="container stack">
      <div className="page-head">
        <div>
          <span className="eyebrow">Engine cockpit</span>
          <h1 style={{ marginTop: 14 }}>Watch an engine age</h1>
          <p>Pick a NASA subset and an engine. Replay its life and see what the model believed at every cycle.</p>
        </div>
        <Segmented value={subset} onChange={(id) => setParams({ subset: id })}
          options={SUBSETS.map((s) => ({ value: s.id, label: s.id, sub: `${s.conditions} cond · ${s.faults} fault` }))} />
      </div>
      <ApiState state={fleet} label="Loading the demo fleet">
        {(data) => (
          <>
            <EngineRail engines={data.engines} selected={unit} onSelect={(id) => set({ engine: id })} />
            <ApiState state={detail} label="Reading the engine's history" height={520}>
              {(d) => <Cockpit key={`${subset}-${d.unit_id}`} detail={d} model={data.model} />}
            </ApiState>
            <p className="hint center">
              Engines come from NASA's official <b>test</b> files, so the model never trained on them. Not what you want to inspect? <Link to="/studio" className="link">Use your own data</Link>.
            </p>
          </>
        )}
      </ApiState>
    </div>
  );
}
