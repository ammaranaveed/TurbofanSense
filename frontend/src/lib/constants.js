export const SUBSETS = [
  { id: "FD001", conditions: 1, faults: 1, title: "Sea level", fault: "HPC degradation" },
  { id: "FD002", conditions: 6, faults: 1, title: "Six conditions", fault: "HPC degradation" },
  { id: "FD003", conditions: 1, faults: 2, title: "Sea level", fault: "HPC + fan degradation" },
  { id: "FD004", conditions: 6, faults: 2, title: "Six conditions", fault: "HPC + fan degradation" },
];

// Official C-MAPSS sensor descriptions
export const SENSORS = {
  sensor_1: ["T2", "Fan inlet temperature", "°R"],
  sensor_2: ["T24", "LPC outlet temperature", "°R"],
  sensor_3: ["T30", "HPC outlet temperature", "°R"],
  sensor_4: ["T50", "LPT outlet temperature", "°R"],
  sensor_5: ["P2", "Fan inlet pressure", "psia"],
  sensor_6: ["P15", "Bypass-duct pressure", "psia"],
  sensor_7: ["P30", "HPC outlet pressure", "psia"],
  sensor_8: ["Nf", "Physical fan speed", "rpm"],
  sensor_9: ["Nc", "Physical core speed", "rpm"],
  sensor_10: ["epr", "Engine pressure ratio", ""],
  sensor_11: ["Ps30", "HPC outlet static pressure", "psia"],
  sensor_12: ["phi", "Fuel flow / Ps30", "pps/psi"],
  sensor_13: ["NRf", "Corrected fan speed", "rpm"],
  sensor_14: ["NRc", "Corrected core speed", "rpm"],
  sensor_15: ["BPR", "Bypass ratio", ""],
  sensor_16: ["farB", "Burner fuel-air ratio", ""],
  sensor_17: ["htBleed", "Bleed enthalpy", ""],
  sensor_18: ["Nf_dmd", "Demanded fan speed", "rpm"],
  sensor_19: ["PCNfR_dmd", "Demanded corrected fan speed", "rpm"],
  sensor_20: ["W31", "HPT coolant bleed", "lbm/s"],
  sensor_21: ["W32", "LPT coolant bleed", "lbm/s"],
};
export const sensorCode = (id) => (SENSORS[id] ? SENSORS[id][0] : id);
export const sensorName = (id) => (SENSORS[id] ? SENSORS[id][1] : id);
export const sensorUnit = (id) => (SENSORS[id] ? SENSORS[id][2] : "");

export const STATUS = {
  healthy: { label: "Healthy", color: "var(--good)", advice: "Plenty of life left. Keep to the normal inspection schedule." },
  watch: { label: "Watch", color: "var(--watch)", advice: "Wear is visible. Plan the next maintenance window." },
  warning: { label: "Warning", color: "var(--warn)", advice: "Schedule maintenance soon and monitor every flight." },
  critical: { label: "Critical", color: "var(--crit)", advice: "End of life is close. Ground the engine for inspection." },
};
export const statusKey = (rul) => (rul >= 80 ? "healthy" : rul >= 40 ? "watch" : rul >= 15 ? "warning" : "critical");
export const RUL_CAP = 125;
export const GAUGE_MAX = 130;

export const ARCH_LABEL = { mlp: "MLP", cnn: "1D-CNN", lstm: "LSTM" };
export const ARCH_COLOR = { mlp: "var(--muted)", cnn: "var(--teal)", lstm: "var(--accent)" };
export const REPO_URL = "https://github.com/ammaranaveed/TurbofanSense";
