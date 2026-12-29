const SETTINGS = ["setting_1", "setting_2", "setting_3"];
const SENSORS = Array.from({ length: 21 }, (_, i) => `sensor_${i + 1}`);
export const INPUT_COLUMNS = [...SETTINGS, ...SENSORS];
export const MAX_ROWS = 3000;

const split = (line) => line.trim().split(/[\s,;\t]+/).filter((t) => t !== "");

/**
 * Turn pasted/uploaded text into API readings.
 * Accepts: 26 columns (unit, cycle, 3 settings, 21 sensors), 24 columns (3 settings + 21 sensors),
 * or any file with a header row that names the 24 columns (optionally "cycle" and "unit_id").
 */
export function parseReadings(text) {
  const lines = (text || "").split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (!lines.length) return { error: "Paste or upload the sensor history of one engine first." };

  const warnings = [];
  let header = null;
  const first = split(lines[0]);
  if (first.some((t) => Number.isNaN(Number(t)))) {
    header = first.map((h) => h.toLowerCase());
    lines.shift();
    const missing = INPUT_COLUMNS.filter((c) => !header.includes(c));
    if (missing.length) return { error: `The header row is missing columns: ${missing.slice(0, 5).join(", ")}${missing.length > 5 ? " ..." : ""}` };
  }
  if (!lines.length) return { error: "The file has a header but no data rows." };
  if (lines.length > MAX_ROWS) return { error: `At most ${MAX_ROWS} cycles are accepted (found ${lines.length}).` };

  const rows = [];
  for (let i = 0; i < lines.length; i += 1) {
    const tokens = split(lines[i]);
    const lineNo = i + 1 + (header ? 1 : 0);
    const bad = tokens.find((t) => Number.isNaN(Number(t)));
    if (bad !== undefined) return { error: `Line ${lineNo}: "${bad}" is not a number.` };
    const values = tokens.map(Number);
    let unit = null, cycle = null, numbers;
    if (header) {
      if (values.length !== header.length) return { error: `Line ${lineNo} has ${values.length} values but the header has ${header.length} columns.` };
      const at = (name) => values[header.indexOf(name)];
      numbers = INPUT_COLUMNS.map(at);
      cycle = header.includes("cycle") ? at("cycle") : null;
      unit = header.includes("unit_id") ? at("unit_id") : header.includes("unit") ? at("unit") : null;
    } else if (values.length === 26) {
      [unit, cycle] = values;
      numbers = values.slice(2);
    } else if (values.length === 24) {
      numbers = values;
    } else {
      return { error: `Line ${lineNo} has ${values.length} values. Expected 24 (3 settings + 21 sensors) or 26 (unit, cycle + those 24).` };
    }
    if (numbers.some((v) => !Number.isFinite(v))) return { error: `Line ${lineNo} contains an invalid number.` };
    rows.push({ unit, cycle, numbers });
  }

  let selected = rows;
  const units = [...new Set(rows.map((r) => r.unit).filter((u) => u !== null))];
  if (units.length > 1) {
    selected = rows.filter((r) => r.unit === units[0]);
    warnings.push(`The data contains ${units.length} engines. Only engine ${units[0]} is used.`);
  }
  if (selected.some((r) => r.cycle !== null)) selected = [...selected].sort((a, b) => (a.cycle ?? 0) - (b.cycle ?? 0));

  const readings = selected.map((row, index) => {
    const reading = Object.fromEntries(INPUT_COLUMNS.map((name, k) => [name, row.numbers[k]]));
    reading.cycle = row.cycle ?? index + 1;
    return reading;
  });
  const format = header ? "header row" : rows.length && values26(lines[0]) ? "26 columns (C-MAPSS)" : "24 columns";
  return { readings, warnings, format, engine: units[0] ?? null };
}

const values26 = (line) => split(line).length === 26;

export function readingsToText(rows, withHeader = true) {
  const header = ["cycle", ...INPUT_COLUMNS].join(",");
  const body = rows.map((row, i) => [i + 1, ...row].join(","));
  return (withHeader ? [header, ...body] : body).join("\n");
}
