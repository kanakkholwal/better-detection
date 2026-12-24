import { FS, LEADS, SAMPLES } from "./ecg";
import { pyFixed, pyFloat } from "./pyformat";
import { gcd, resamplePoly } from "./resample";

const MV_PER_UNIT: Record<string, number> = { mv: 1.0, uv: 1e-3, µv: 1e-3, v: 1e3 };
const MIN_LEAD_STD_MV = 1e-3;

/** The recording cannot be scored; not the same as a negative result. */
export class UnusableEcg extends Error {}

function std(x: Float64Array): number {
  let mean = 0;
  for (const v of x) mean += v;
  mean /= x.length;
  let ss = 0;
  for (const v of x) ss += (v - mean) * (v - mean);
  return Math.sqrt(ss / x.length);
}

/** Lead name to column, as Python's dict comprehension (last duplicate wins). */
export function leadIndex(leads: string[]): Map<string, number> {
  const index = new Map<string, number>();
  leads.forEach((name, i) => {
    index.set(name.trim().toUpperCase(), i);
  });
  return index;
}

/** Columns in any order, unit and rate to (12, 1000) float32 mV at 100 Hz, row-major by lead. */
export function prepare(signal: Float64Array[], fs: number, leads: string[], units: string[]): Float32Array {
  const index = leadIndex(leads);
  const missing = LEADS.filter((lead) => !index.has(lead));
  if (missing.length) throw new UnusableEcg(`missing leads: ${missing.join(", ")}`);

  const order = LEADS.map((lead) => index.get(lead) as number);
  const scale = order.map((i) => {
    const key = units[i].trim().toLowerCase();
    if (!(key in MV_PER_UNIT)) throw new UnusableEcg(`unknown unit: ${key}`);
    return MV_PER_UNIT[key];
  });
  if (!Number.isFinite(fs) || fs !== Math.trunc(fs) || fs < FS) {
    throw new UnusableEcg(`sampling rate must be a whole number >= ${FS} Hz, got ${pyFloat(fs)}`);
  }

  const length = signal.length ? signal[0].length : 0;
  const needed = Math.floor((SAMPLES * fs) / FS);
  if (length < needed) throw new UnusableEcg(`need 10 s, got ${pyFixed(length / fs, 1)} s`);
  const x = order.map((col, k) => {
    const out = new Float64Array(needed);
    for (let t = 0; t < needed; t++) out[t] = signal[col][t] * scale[k];
    return out;
  });
  if (x.some((lead) => lead.some((v) => !Number.isFinite(v)))) {
    throw new UnusableEcg("signal contains NaN or Inf");
  }
  const flat = LEADS.filter((_, k) => std(x[k]) < MIN_LEAD_STD_MV);
  if (flat.length) throw new UnusableEcg(`flat leads: ${flat.join(", ")}`);

  const g = gcd(FS, fs);
  const out = new Float32Array(LEADS.length * SAMPLES);
  x.forEach((lead, k) => {
    // Default zero padding rings at both ends when a lead has a DC offset.
    const y = fs === FS ? lead : resamplePoly(lead, FS / g, fs / g);
    out.set(y.subarray(0, SAMPLES), k * SAMPLES);
  });
  return out;
}

function median(values: Float32Array): number {
  const s = Float32Array.from(values).sort();
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : Math.fround(Math.fround(s[mid - 1] + s[mid]) / 2);
}

/** Non-fatal problems. x: prepared (12, 1000) mV; raw: input-rate columns in LEADS order, mV. */
export function qualityWarnings(x: Float32Array, raw: Float64Array[]): string[] {
  const warnings: string[] = [];
  const rows = LEADS.map((_, k) => x.subarray(k * SAMPLES, (k + 1) * SAMPLES));
  const ptp = new Float32Array(rows.map((r) => Math.fround(Math.max(...r) - Math.min(...r))));
  const p2p = median(ptp);
  if (p2p > 8) {
    warnings.push(`amplitudes look too large (median ${pyFixed(p2p, 1)} mV peak-to-peak): check units`);
  } else if (p2p < 0.15) {
    warnings.push(`amplitudes look too small (median ${pyFixed(p2p, 2)} mV peak-to-peak): check units`);
  }
  const clipped = LEADS.filter((_, k) => {
    const col = raw[k];
    let hi = -Infinity;
    let lo = Infinity;
    for (const v of col) {
      if (v > hi) hi = v;
      if (v < lo) lo = v;
    }
    let n = 0;
    for (const v of col) if (v === hi || v === lo) n++;
    return n / col.length > 0.02;
  });
  if (clipped.length) warnings.push(`signal looks clipped in: ${clipped.join(", ")}`);
  const dominant = rows.map((r) => {
    const med = median(r);
    let best = -1;
    let sign = 0;
    for (const v of r) {
      const c = Math.fround(v - med);
      if (Math.abs(c) > best) {
        best = Math.abs(c);
        sign = Math.sign(c);
      }
    }
    return sign;
  });
  // Classic LA/RA sign; misses swaps when aVL is negative (vertical axis), since swapped aVR = aVL.
  if (dominant[LEADS.indexOf("I")] < 0 && dominant[LEADS.indexOf("AVR")] > 0) {
    warnings.push("lead I inverted with upright aVR: possible arm electrode swap or dextrocardia");
  }
  return warnings;
}
