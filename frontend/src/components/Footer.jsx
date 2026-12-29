import { REPO_URL } from "../lib/constants";

export default function Footer() {
  return (
    <footer className="footer">
      <div className="container">
        <div style={{ maxWidth: 520 }}>
          <b style={{ fontFamily: "var(--font-display)", fontSize: 18 }}>TurbofanSense</b>
          <p style={{ marginTop: 8 }}>
            Remaining Useful Life estimation with PyTorch, MLflow and Optuna. The engines are{" "}
            <b>simulated</b> by NASA (C-MAPSS), so the numbers describe the data set, not real aircraft.
          </p>
        </div>
        <div style={{ display: "grid", gap: 6 }}>
          <a href={REPO_URL} target="_blank" rel="noreferrer">Source code on GitHub</a>
          <a href="https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data" target="_blank" rel="noreferrer">NASA C-MAPSS data set</a>
          <span style={{ color: "var(--muted)" }}>Saxena &amp; Goebel (2008), NASA Ames Prognostics Data Repository</span>
        </div>
      </div>
    </footer>
  );
}
