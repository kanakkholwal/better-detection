import { canonicalLead, type Ecg, scaled, toMv, UnreadableEcg } from "../core/ecg";
import { roundHalfEven } from "../core/pyformat";
import { decodeText, type InputFile, pyParseFloat, suffix } from "./util";

/** Python's csv.reader with the default dialect (quotes, doubled quotes, CR/LF line ends). */
export function parseCsv(text: string, delimiter: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let quoted = false;
  let started = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') {
        cell += '"';
        i++;
      } else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"' && cell === "") {
      quoted = true;
      started = true;
    } else if (c === delimiter) {
      row.push(cell);
      cell = "";
      started = true;
    } else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      if (started || cell !== "") row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
      started = false;
    } else {
      cell += c;
      started = true;
    }
  }
  if (started || cell !== "") {
    row.push(cell);
    rows.push(row);
  }
  return rows;
}

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/** Header row of lead names; an optional first `time` column (seconds) gives the rate, else pass fs. */
export function readCsv(file: InputFile, fs: number | null, units: string): Ecg {
  const rows = parseCsv(decodeText(file.bytes), suffix(file.name) === ".tsv" ? "\t" : ",");
  if (!rows.length) throw new UnreadableEcg("empty CSV file");
  let header = rows[0];
  const width = rows[1]?.length ?? header.length;
  if (rows.slice(1).some((r) => r.length !== width)) throw new UnreadableEcg("CSV rows have different lengths");
  let columns = Array.from({ length: width }, (_, j) => {
    const col = new Float64Array(rows.length - 1);
    for (let i = 1; i < rows.length; i++) col[i - 1] = pyParseFloat(rows[i][j]);
    return col;
  });
  if (["time", "t", "time_s", "seconds"].includes((header[0] ?? "").trim().toLowerCase())) {
    if (!fs) {
      const t = columns[0];
      const diffs = Array.from({ length: t.length - 1 }, (_, i) => t[i + 1] - t[i]);
      fs = roundHalfEven(1.0 / median(diffs));
    }
    header = header.slice(1);
    columns = columns.slice(1);
  }
  if (fs === null || fs === undefined) throw new UnreadableEcg("CSV has no time column; pass the sampling rate");
  if (header.length !== columns.length) throw new UnreadableEcg("CSV header and rows have different lengths");
  const scale = toMv(units);
  return {
    signal: columns.map((c) => scaled(c, scale)),
    fs,
    leads: header.map(canonicalLead),
    source: "csv",
    notes: [],
  };
}

/** {"fs": 500, "units": "uV", "leads": {"I": [...], "II": [...], ...}} */
export function readJson(file: InputFile): Ecg {
  let doc: unknown;
  try {
    doc = JSON.parse(decodeText(file.bytes));
  } catch (e) {
    throw new UnreadableEcg((e as Error).message);
  }
  const fail = (why: string) => new UnreadableEcg(`JSON must have fs and equal-length leads: ${why}`);
  if (typeof doc !== "object" || doc === null || Array.isArray(doc)) throw fail("not an object");
  const d = doc as Record<string, unknown>;
  if (!("leads" in d)) throw fail("'leads'");
  const leads = d.leads;
  if (typeof leads !== "object" || leads === null || Array.isArray(leads)) throw fail("leads must be an object");
  const entries = Object.entries(leads as Record<string, unknown>);
  if (!entries.length) throw fail("need at least one array to concatenate");
  const columns = entries.map(([name, v]) => {
    if (!Array.isArray(v)) throw fail(`lead ${name} is not an array`);
    return Float64Array.from(v, (s) => (typeof s === "number" ? s : s === null ? Number.NaN : pyParseFloat(String(s))));
  });
  if (new Set(columns.map((c) => c.length)).size !== 1) throw fail("leads have different lengths");
  let scale: number;
  try {
    scale = toMv(typeof d.units === "string" ? d.units : d.units === undefined ? "mV" : String(d.units));
  } catch (e) {
    throw fail((e as Error).message);
  }
  if (!("fs" in d)) throw fail("'fs'");
  const fs = typeof d.fs === "number" ? d.fs : pyParseFloat(String(d.fs));
  return {
    signal: columns.map((c) => scaled(c, scale)),
    fs,
    leads: entries.map(([name]) => canonicalLead(name)),
    source: "json",
    notes: [],
  };
}
