import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { ArrowRight, Gauge as GaugeIcon, Radar, Upload, FlaskConical, Database, Layers, Cpu, Sparkles } from "lucide-react";
import Card from "../components/Card";
import Reveal from "../components/Reveal";
import Gauge from "../components/Gauge";
import Sparkline from "../components/Sparkline";
import StatusPill from "../components/StatusPill";
import AnimatedNumber from "../components/AnimatedNumber";
import TurbofanArt from "../components/TurbofanArt";
import { useApi } from "../lib/api";
import { STATUS } from "../lib/constants";

const FEATURES = [
  { to: "/monitor", icon: GaugeIcon, title: "Engine cockpit", text: "A live gauge, the predicted life curve and a time machine that replays an engine's whole life.", tone: "var(--accent)" },
  { to: "/fleet", icon: Radar, title: "Fleet radar", text: "Rank engines by urgency and see which ones need a maintenance slot first.", tone: "var(--teal)" },
  { to: "/studio", icon: Upload, title: "Your own data", text: "Paste or drop a sensor history and get a prediction from the registered model.", tone: "var(--gold)" },
  { to: "/lab", icon: FlaskConical, title: "Model lab", text: "Benchmarks, Optuna tuning and the model registry, with the honest caveats.", tone: "#5b6cf0" },
];

const STEPS = [
  { icon: Database, title: "Sensor history", text: "3 settings and 21 sensors, every cycle." },
  { icon: Layers, title: "Sliding window", text: "The last 30 to 50 cycles become one sample." },
  { icon: Cpu, title: "PyTorch model", text: "An LSTM reads the window cycle by cycle." },
  { icon: Sparkles, title: "Remaining life", text: "One number: cycles left before end of life." },
];

function LiveTeaser({ fleet }) {
  const engines = fleet.data?.engines;
  if (!engines?.length) return null;
  const engine = [...engines].sort((a, b) => a.predicted_rul - b.predicted_rul)[0];
  return (
    <Card instrument className="teaser" hoverable>
      <div className="card-title"><span>Live from the model</span><StatusPill status={engine.status.key} /></div>
      <div className="teaser-body">
        <Gauge value={engine.predicted_rul} size={220} dark />
        <div style={{ display: "grid", gap: 14, alignContent: "center" }}>
          <div className="kv"><span className="k">Engine</span><span className="v" style={{ color: "var(--instrument-ink)" }}>#{engine.unit_id} <small>FD001 · {engine.cycles} cycles</small></span></div>
          <div className="kv"><span className="k">NASA says</span><span className="v" style={{ color: "var(--instrument-ink)" }}>{engine.actual_rul} <small>cycles left</small></span></div>
          <Sparkline data={engine.sparkline} width={200} height={46} color={STATUS[engine.status.key].color} />
          <Link to={`/monitor?subset=FD001&engine=${engine.unit_id}`} className="btn btn-primary btn-sm" style={{ justifySelf: "start" }}>
            Open in cockpit <ArrowRight size={16} className="nudge" />
          </Link>
        </div>
      </div>
    </Card>
  );
}

export default function Home() {
  const overview = useApi("/api/overview");
  const fleet = useApi("/api/fleet/FD001");
  const manifest = overview.data?.manifest;
  const tuning = overview.data?.results?.tuning?.[0];
  const stats = [
    { value: manifest ? Object.keys(manifest.subsets).length : 4, label: "registered models", sub: "one champion per NASA subset" },
    { value: manifest?.subsets?.FD001?.metrics?.test_rmse ?? 15.68, label: "FD001 test RMSE", sub: "cycles, official NASA labels", decimals: 2 },
    { value: tuning?.n_trials ?? 12, label: "Optuna trials", sub: "7 hyperparameters, validation only" },
    { value: 154, label: "automated tests", sub: "data, models, MLflow, API" },
  ];
  return (
    <>
      <section className="container hero">
        <div className="hero-copy">
          <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 }}>
            <span className="eyebrow">NASA C-MAPSS · PyTorch · MLflow · Optuna</span>
          </motion.div>
          <motion.h1 initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2, duration: 0.8, ease: [0.22, 1, 0.36, 1] }}>
            Know when an engine will need you, <span className="gradient-text">before it asks.</span>
          </motion.h1>
          <motion.p initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.35, duration: 0.8 }}>
            TurbofanSense reads the sensor history of a jet engine and estimates how many flights it can still fly.
            Three neural networks, a fair benchmark, honest numbers and a model you can try right here.
          </motion.p>
          <motion.div className="row" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.5, duration: 0.8 }}>
            <Link to="/monitor" className="btn btn-primary">Open the cockpit <ArrowRight size={18} className="nudge" /></Link>
            <Link to="/studio" className="btn btn-ghost">Try your own data</Link>
          </motion.div>
          <motion.div className="row" style={{ gap: 8, marginTop: 8 }} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.8 }}>
            <span className="chip">4 NASA subsets</span><span className="chip">MLP · CNN · LSTM</span><span className="chip">runs on a laptop CPU</span>
          </motion.div>
        </div>
        <motion.div className="hero-art" initial={{ opacity: 0, scale: 0.9, rotate: -8 }} animate={{ opacity: 1, scale: 1, rotate: 0 }} transition={{ duration: 1.1, ease: [0.22, 1, 0.36, 1] }}>
          <TurbofanArt />
        </motion.div>
      </section>

      <section className="container" style={{ marginTop: 28 }}>
        <div className="grid c4">
          {stats.map((stat, i) => (
            <Reveal key={stat.label} delay={i * 0.08}>
              <Card hoverable className="stat">
                <div className="stat-value"><AnimatedNumber value={stat.value} decimals={stat.decimals || 0} /></div>
                <div className="stat-label">{stat.label}</div>
                <div className="stat-sub">{stat.sub}</div>
              </Card>
            </Reveal>
          ))}
        </div>
      </section>

      <section className="container section">
        <div className="split">
          <Reveal>
            <div className="section-head">
              <span className="eyebrow">Right now</span>
              <h2>The most urgent engine in the demo fleet</h2>
              <p>This card is not a mock-up: the gauge is the registered model's prediction for an engine taken from NASA's official test files.</p>
            </div>
            {fleet.error && <div className="callout warn">The model server did not answer yet. Start the API locally or wait a moment for it to wake up.</div>}
          </Reveal>
          <Reveal delay={0.1}><LiveTeaser fleet={fleet} /></Reveal>
        </div>
      </section>

      <section className="container section">
        <Reveal><div className="section-head"><span className="eyebrow">Explore</span><h2>Four ways to look at the same model</h2></div></Reveal>
        <div className="grid c4">
          {FEATURES.map((feature, i) => {
            const Icon = feature.icon;
            return (
              <Reveal key={feature.to} delay={i * 0.08}>
                <Link to={feature.to} className="feature-link">
                  <Card hoverable className="feature">
                    <div className="feature-icon" style={{ "--t": feature.tone }}><Icon size={24} /></div>
                    <h3>{feature.title}</h3>
                    <p>{feature.text}</p>
                    <span className="feature-go">Open <ArrowRight size={16} className="nudge" /></span>
                  </Card>
                </Link>
              </Reveal>
            );
          })}
        </div>
      </section>

      <section className="container section">
        <Reveal><div className="section-head"><span className="eyebrow">Under the hood</span><h2>How one prediction is made</h2></div></Reveal>
        <div className="steps">
          {STEPS.map((step, i) => {
            const Icon = step.icon;
            return (
              <Reveal key={step.title} delay={i * 0.12}>
                <div className="step">
                  <div className="step-num">{String(i + 1).padStart(2, "0")}</div>
                  <div className="step-icon"><Icon size={22} /></div>
                  <h4>{step.title}</h4>
                  <p>{step.text}</p>
                </div>
              </Reveal>
            );
          })}
        </div>
        <Reveal delay={0.2}>
          <div className="row" style={{ marginTop: 34 }}>
            <Link to="/pipeline" className="btn btn-ghost">See the full pipeline <ArrowRight size={17} className="nudge" /></Link>
            <Link to="/lab" className="btn btn-ghost">Check the results</Link>
          </div>
        </Reveal>
      </section>
    </>
  );
}
