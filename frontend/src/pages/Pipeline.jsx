import { useRef } from "react";
import { motion, useScroll, useSpring } from "framer-motion";
import { Link } from "react-router-dom";
import { ArrowRight, Boxes, Database, Eraser, Gauge, GitBranch, Layers, ListChecks, PackageCheck, Ruler, ShieldCheck, Slice, Wand2, Check } from "lucide-react";
import Card from "../components/Card";
import Reveal from "../components/Reveal";
import { REPO_URL } from "../lib/constants";

const STEPS = [
  { icon: Database, title: "Read the NASA files", chips: ["12 text files", "26 columns", "no missing values"],
    text: "Each subset has full run-to-failure engines for training and engines cut short for testing, plus the true remaining life of every test engine. The loader checks the file layout, engine ids and cycle counts before anything else happens." },
  { icon: Ruler, title: "Compute the target: RUL", chips: ["RUL = last cycle − cycle", "capped at 125"],
    text: "For a training engine the remaining life at any cycle is simply how many cycles it still ran. Early in life nothing is visible in the sensors, so the target is capped at 125 cycles to keep it learnable." },
  { icon: Slice, title: "Split by engine, not by row", chips: ["80 / 20 engines", "seeded"],
    text: "Neighbouring windows of one engine look almost identical. If they landed on both sides of the split, validation would be too easy. Whole engines go to training or to validation." },
  { icon: Eraser, title: "Normalise and clean", chips: ["KMeans regimes (FD002, FD004)", "constant sensors removed"],
    text: "With six operating conditions, sensors move because of altitude and speed, not wear. The settings are clustered into regimes and each sensor is standardised inside its own regime. Everything is fitted on training engines only." },
  { icon: Layers, title: "Cut sliding windows", chips: ["(batch, W, F)", "default W = 30", "padding for short engines"],
    text: "The last W cycles of sensor readings form one sample, labelled with the RUL of its last cycle. For the official test set only the final window of each engine has a label. Engines with fewer than W cycles are padded with their first reading." },
  { icon: Boxes, title: "Three PyTorch models", chips: ["MLP", "1D-CNN", "LSTM", "one shared interface"],
    text: "All three take (batch, window, sensors) and return one number per window. A single training engine serves all of them, written by hand: forward pass, loss, zero_grad, backward, gradient clipping, optimiser step." },
  { icon: Gauge, title: "Train with early stopping", chips: ["Adam", "MSE loss", "patience 10"],
    text: "Training stops when the validation loss has not improved for ten epochs, and the weights of the best epoch are restored. That is how overfitting is kept in check." },
  { icon: ListChecks, title: "Judge with three metrics", chips: ["RMSE", "MAE", "NASA score"],
    text: "RMSE and MAE are in cycles. The NASA score punishes late predictions more than early ones, because an engine that fails before the alarm is worse than one that is serviced a little early." },
  { icon: GitBranch, title: "Track everything, tune the best", chips: ["MLflow parent/child runs", "Optuna · 12 trials"],
    text: "Every run logs parameters, per-epoch curves, plots, preprocessing and the model. Optuna searched seven hyperparameters against the validation RMSE, each trial a nested MLflow run, without ever touching the test set." },
  { icon: PackageCheck, title: "Register and serve", chips: ["Model Registry", "NumPy API", "FastAPI"],
    text: "The best model of each subset, by validation RMSE, is registered as TurbofanSense-RUL. For this website the weights are exported and re-implemented in NumPy, a version that is tested to match PyTorch, so the API stays tiny." },
];

const GUARDS = [
  "Validation engines never appear in training windows.",
  "Scalers, KMeans and the sensor list are fitted on training engines only.",
  "Early stopping and Optuna look at validation loss, never at test data.",
  "The model is picked by validation RMSE. Test numbers are reported afterwards.",
  "Automated tests check each of these rules.",
];

export default function Pipeline() {
  const ref = useRef(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start 65%", "end 55%"] });
  const fill = useSpring(scrollYProgress, { stiffness: 110, damping: 28 });
  return (
    <div className="container stack">
      <div className="page-head">
        <div>
          <span className="eyebrow">How it works</span>
          <h1 style={{ marginTop: 14 }}>From raw sensors to a registered model</h1>
          <p>Ten steps, each one verified by tests. Scroll down: the line fills as you follow the data.</p>
        </div>
        <a className="btn btn-ghost" href={REPO_URL} target="_blank" rel="noreferrer">Read the code <ArrowRight size={17} className="nudge" /></a>
      </div>

      <div className="timeline" ref={ref}>
        <div className="timeline-track"><motion.div className="timeline-fill" style={{ scaleY: fill }} /></div>
        {STEPS.map((step, i) => {
          const Icon = step.icon;
          return (
            <Reveal key={step.title} className="tl-item" y={34}>
              <div className="tl-node"><Icon size={20} /></div>
              <Card hoverable className="tl-card">
                <span className="tl-ghost" aria-hidden="true">{String(i + 1).padStart(2, "0")}</span>
                <div className="mono muted">STEP {String(i + 1).padStart(2, "0")}</div>
                <h3>{step.title}</h3>
                <p>{step.text}</p>
                <div className="row" style={{ gap: 8, marginTop: 14 }}>{step.chips.map((c) => <span key={c} className="chip mono">{c}</span>)}</div>
              </Card>
            </Reveal>
          );
        })}
      </div>

      <div className="split-even">
        <Reveal>
          <Card className="guard">
            <div className="card-title"><span><ShieldCheck size={15} style={{ verticalAlign: "-3px" }} /> Leakage guard</span></div>
            <ul className="checks">
              {GUARDS.map((g, i) => (
                <motion.li key={g} initial={{ opacity: 0, x: -14 }} whileInView={{ opacity: 1, x: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.1 }}>
                  <span className="tick"><Check size={14} /></span>{g}
                </motion.li>
              ))}
            </ul>
          </Card>
        </Reveal>
        <Reveal delay={0.1}>
          <Card>
            <div className="card-title"><span><Wand2 size={15} style={{ verticalAlign: "-3px" }} /> The metrics in one minute</span></div>
            <div className="metric-list">
              <div><b>RMSE</b><span>√ mean of squared errors, in cycles. Big misses weigh more.</span></div>
              <div><b>MAE</b><span>Average size of the error, in cycles. Easiest to read.</span></div>
              <div><b>NASA score</b><span>Sum of exp(−d/13) − 1 for early errors and exp(d/10) − 1 for late ones. Lower is better.</span></div>
            </div>
          </Card>
        </Reveal>
      </div>

      <Reveal>
        <div className="callout warn"><ShieldCheck size={22} /><div><b>What to keep in mind.</b> The engines are simulated, each experiment used one seed, the test sets are small, and only the FD001 LSTM was tuned.
          The numbers are a faithful measurement of this pipeline on this data set, not a promise about real aircraft.</div></div>
      </Reveal>
      <div className="row" style={{ justifyContent: "center" }}>
        <Link to="/lab" className="btn btn-primary">See the results <ArrowRight size={18} className="nudge" /></Link>
        <Link to="/monitor" className="btn btn-ghost">Open the cockpit</Link>
      </div>
    </div>
  );
}
