export const LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"] as const;
export const FS = 100;
export const SAMPLES = 1000;

/** A recording in mV, one Float64Array per lead (all the same length), canonical lead names. */
export interface Ecg {
  signal: Float64Array[];
  fs: number;
  leads: string[];
  source: string;
  notes: string[];
}

/** The file could not be parsed as an ECG; not the same as a negative result. */
export class UnreadableEcg extends Error {}

const MV_PER_UNIT: Record<string, number> = {
  mv: 1.0,
  millivolts: 1.0,
  uv: 1e-3,
  µv: 1e-3,
  microvolts: 1e-3,
  v: 1e3,
  volts: 1e3,
};

export function toMv(unit: string): number {
  const scale = MV_PER_UNIT[unit.trim().toLowerCase()];
  if (scale === undefined) throw new UnreadableEcg(`unknown unit: ${unit}`);
  return scale;
}

/** 'Lead I (Einthoven)', 'MDC_ECG_LEAD_aVR', 'v1', 'DI' to I, AVR, V1, I. */
export function canonicalLead(name: string): string {
  let n = String(name)
    .replace(/\(.*?\)/g, "")
    .trim()
    .toUpperCase();
  n = n.replace(/^(MDC_ECG_LEAD_|LEAD[ _]?)/, "").trim();
  return ({ DI: "I", DII: "II", DIII: "III" } as Record<string, string>)[n] ?? n;
}

export function scaled(column: ArrayLike<number>, scale: number): Float64Array {
  const out = new Float64Array(column.length);
  for (let i = 0; i < out.length; i++) out[i] = column[i] * scale;
  return out;
}

/** Derive III, aVR, aVL, aVF from I and II when missing; many carts store only 8 leads. */
export function completeLimbLeads(ecg: Ecg): Ecg {
  const iIdx = ecg.leads.lastIndexOf("I");
  const iiIdx = ecg.leads.lastIndexOf("II");
  if (iIdx < 0 || iiIdx < 0) return ecg;
  const i = ecg.signal[iIdx];
  const ii = ecg.signal[iiIdx];
  const derive: Record<string, (a: number, b: number) => number> = {
    III: (a, b) => b - a,
    AVR: (a, b) => -(a + b) / 2,
    AVL: (a, b) => a - b / 2,
    AVF: (a, b) => b - a / 2,
  };
  const missing = Object.keys(derive).filter((name) => !ecg.leads.includes(name));
  for (const name of missing) {
    const out = new Float64Array(i.length);
    for (let t = 0; t < out.length; t++) out[t] = derive[name](i[t], ii[t]);
    ecg.signal.push(out);
    ecg.leads.push(name);
  }
  if (missing.length) ecg.notes.push(`derived from I and II: ${missing.join(", ")}`);
  return ecg;
}
