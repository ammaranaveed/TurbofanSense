import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowUpRight, ShieldAlert, Wrench, Eye, HeartPulse } from "lucide-react";
import Card from "../components/Card";
import Gauge from "../components/Gauge";
import Segmented from "../components/Segmented";
import Sparkline from "../components/Sparkline";
import StatusPill from "../components/StatusPill";
import AnimatedNumber from "../components/AnimatedNumber";
import ApiState from "../components/ApiState";
import { useApi } from "../lib/api";
import { ARCH_LABEL, STATUS, SUBSETS } from "../lib/constants";

const ICONS = { critical: ShieldAlert, warning: Wrench, watch: Eye, healthy: HeartPulse };
const SORTS = [
  { value: "urgent", label: "Most urgent" },
  { value: "error", label: "Largest error" },
  { value: "id", label: "Engine id" },
];

function EngineCard({ engine, subset, index }) {
  const color = STATUS[engine.status.key].color;
  const late = engine.error > 0;
  return (
    <motion.div layout initial={{ opacity: 0, y: 24, scale: 0.97 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, scale: 0.95 }}
      transition={{ duration: 0.5, delay: Math.min(index * 0.04, 0.4), ease: [0.22, 1, 0.36, 1] }}>
      <Link to={`/monitor?subset=${subset}&engine=${engine.unit_id}`} className="engine-link">
        <Card hoverable className="engine-card" style={{ "--c": color }}>
          <div className="engine-top">
            <div><span className="mono muted">ENGINE</span><div className="engine-id">#{engine.unit_id}</div></div>
            <ArrowUpRight size={20} className="engine-arrow" />
          </div>
          <div className="engine-mid">
            <Gauge value={engine.predicted_rul} size={150} compact />
            <div className="engine-facts">
              <StatusPill status={engine.status.key} live={engine.status.key === "critical"} />
              <div className="kv"><span className="k">NASA label</span><span className="v sm">{engine.actual_rul}</span></div>
              <div className="kv"><span className="k">Error</span>
                <span className="v sm" style={{ color: Math.abs(engine.error) < 10 ? "var(--good)" : Math.abs(engine.error) < 25 ? "var(--watch)" : "var(--crit)" }}>
                  {engine.error > 0 ? "+" : ""}{engine.error.toFixed(1)}<small>{late ? "late" : "early"}</small>
                </span></div>
            </div>
          </div>
          <div className="engine-spark">
            <Sparkline data={engine.sparkline} width={230} height={40} color={color} />
            <span className="mono muted">{engine.cycles} cycles{engine.padded ? " · padded" : ""}</span>
          </div>
        </Card>
      </Link>
    </motion.div>
  );
}

function FleetBoard({ data, subset }) {
  const [filter, setFilter] = useState("all");
  const [sort, setSort] = useState("urgent");
  const counts = useMemo(() => {
    const c = { all: data.engines.length, critical: 0, warning: 0, watch: 0, healthy: 0 };
    data.engines.forEach((e) => { c[e.status.key] += 1; });
    return c;
  }, [data]);
  const mae = data.engines.reduce((sum, e) => sum + Math.abs(e.error), 0) / data.engines.length;
  const shown = useMemo(() => {
    const list = data.engines.filter((e) => filter === "all" || e.status.key === filter);
    const by = { urgent: (a, b) => a.predicted_rul - b.predicted_rul, error: (a, b) => Math.abs(b.error) - Math.abs(a.error), id: (a, b) => a.unit_id - b.unit_id };
    return [...list].sort(by[sort]);
  }, [data, filter, sort]);

  return (
    <>
      <div className="grid c4">
        <Card className="mini kpi"><div className="kv"><span className="k">Engines</span><span className="v"><AnimatedNumber value={counts.all} /></span></div></Card>
        <Card className="mini kpi" style={{ "--c": "var(--crit)" }}><div className="kv"><span className="k">Need attention now</span><span className="v" style={{ color: "var(--crit)" }}><AnimatedNumber value={counts.critical + counts.warning} /></span></div></Card>
        <Card className="mini kpi"><div className="kv"><span className="k">Mean absolute error</span><span className="v"><AnimatedNumber value={mae} decimals={1} /><small>cycles</small></span></div></Card>
        <Card className="mini kpi"><div className="kv"><span className="k">Model</span><span className="v">{ARCH_LABEL[data.model.architecture]}<small>window {data.model.window_size}</small></span></div></Card>
      </div>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <div className="filters">
          {[["all", "All"], ["critical", "Critical"], ["warning", "Warning"], ["watch", "Watch"], ["healthy", "Healthy"]].map(([key, label]) => {
            const Icon = ICONS[key];
            return (
              <button key={key} className={`filter ${filter === key ? "on" : ""}`} style={key !== "all" ? { "--c": STATUS[key].color } : undefined} onClick={() => setFilter(key)}>
                {Icon && <Icon size={15} />} {label} <b>{counts[key]}</b>
              </button>
            );
          })}
        </div>
        <Segmented value={sort} onChange={setSort} options={SORTS} />
      </div>
      <motion.div layout className="grid engines">
        <AnimatePresence mode="popLayout">
          {shown.map((engine, i) => <EngineCard key={engine.unit_id} engine={engine} subset={subset} index={i} />)}
        </AnimatePresence>
      </motion.div>
      {!shown.length && <div className="hint center" style={{ padding: 40 }}>No engines in this group.</div>}
    </>
  );
}

export default function Fleet() {
  const [params, setParams] = useSearchParams();
  const subset = (params.get("subset") || "FD001").toUpperCase();
  const fleet = useApi(`/api/fleet/${subset}`);
  return (
    <div className="container stack">
      <div className="page-head">
        <div>
          <span className="eyebrow">Fleet radar</span>
          <h1 style={{ marginTop: 14 }}>Who needs a mechanic first?</h1>
          <p>Every card is one engine from NASA's official test files, ranked by the model's predicted remaining life. Click a card to open its cockpit.</p>
        </div>
        <Segmented value={subset} onChange={(id) => setParams({ subset: id })}
          options={SUBSETS.map((s) => ({ value: s.id, label: s.id, sub: `${s.conditions} cond · ${s.faults} fault` }))} />
      </div>
      <ApiState state={fleet} label="Scanning the fleet" height={380}>{(data) => <FleetBoard key={subset} data={data} subset={subset} />}</ApiState>
    </div>
  );
}
