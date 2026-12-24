import { type Ecg, FS, LEADS, SAMPLES } from "./ecg";
import { leadIndex, prepare, qualityWarnings, UnusableEcg } from "./prepare";
import { pyRound } from "./pyformat";

export const SCHEMA = "ecgmi.v1";
export const DISCLAIMER =
  "Research use only, not a diagnosis. Trained on PTB-XL (one German centre, 1989-1996); " +
  "MI labels include old infarcts, so a flag does not mean acute MI.";
const REGION_LABELS = ["anterior", "inferior", "lateral", "posterior"];

/** web/public/model.json, written by scripts/export_web_assets.py. */
export interface ModelMeta {
  task: string;
  model_id: string;
  normalization: string | null;
  labels: string[];
  thresholds: Record<string, number>;
  calibration: unknown;
  val_prevalence: number | null;
  sha256: string;
}

/** Runs the ONNX graph on one prepared (12, 1000) record; returns P per label, P(MI) first. */
export type LabelProbabilities = (x: Float32Array) => Promise<Float32Array>;

export type OperatingPoint = "screen" | "balanced";

export interface RunOptions {
  operatingPoint?: OperatingPoint;
  prevalence?: number | null;
}

export interface Result {
  schema: string;
  input: Record<string, unknown>;
  quality: { usable: boolean; errors: string[]; warnings: string[] };
  mi: Record<string, unknown> | null;
  location: Record<string, number> | null;
  differential: Record<string, number> | null;
  model: Record<string, unknown>;
  disclaimer: string;
}

/** Analysis plus the scored 10 s for plotting. */
export interface Analysis {
  result: Result;
  prepared: Float32Array | null;
}

export function modelInfo(meta: ModelMeta): Record<string, unknown> {
  return {
    id: meta.model_id,
    task: meta.task,
    sha256: meta.sha256,
    calibrated: meta.calibration !== null && meta.calibration !== undefined,
    val_prevalence: meta.val_prevalence,
  };
}

/** likely >= rule_in (95% val specificity) > possible >= operating point > unlikely. */
export function tier(meta: ModelMeta, p: number, operatingPoint: OperatingPoint): string {
  const ruleIn = meta.thresholds.rule_in ?? meta.thresholds.balanced;
  return p >= ruleIn ? "likely" : p >= meta.thresholds[operatingPoint] ? "possible" : "unlikely";
}

export function unreadableResult(meta: ModelMeta, file: string, message: string): Result {
  return {
    schema: SCHEMA,
    input: { file },
    quality: { usable: false, errors: [`unreadable: ${message}`], warnings: [] },
    mi: null,
    location: null,
    differential: null,
    model: modelInfo(meta),
    disclaimer: DISCLAIMER,
  };
}

/** ecgmi.v1 result for one Ecg; unusable signals give quality.usable=false and mi=null. */
export async function analyze(
  ecg: Ecg,
  meta: ModelMeta,
  run: LabelProbabilities,
  options: RunOptions = {},
): Promise<Analysis> {
  const operatingPoint = options.operatingPoint ?? "screen";
  const prevalence = options.prevalence ?? null;
  const length = ecg.signal.length ? ecg.signal[0].length : 0;
  const result: Result = {
    schema: SCHEMA,
    input: {
      format: ecg.source,
      fs: ecg.fs,
      duration_s: pyRound(length / ecg.fs, 2),
      leads: [...ecg.leads],
      notes: [...ecg.notes],
    },
    quality: { usable: false, errors: [], warnings: [] },
    mi: null,
    location: null,
    differential: null,
    model: modelInfo(meta),
    disclaimer: DISCLAIMER,
  };
  let x: Float32Array;
  try {
    x = prepare(
      ecg.signal,
      ecg.fs,
      ecg.leads,
      ecg.leads.map(() => "mV"),
    );
  } catch (e) {
    if (!(e instanceof UnusableEcg)) throw e;
    result.quality.errors.push(e.message);
    return { result, prepared: null };
  }
  if (length > (SAMPLES * ecg.fs) / FS) (result.input.notes as string[]).push("only the first 10 s were scored");
  const index = leadIndex(ecg.leads);
  const n = Math.trunc((SAMPLES * ecg.fs) / FS);
  const raw = LEADS.map((lead) => ecg.signal[index.get(lead) as number].subarray(0, n));
  result.quality = { usable: true, errors: [], warnings: qualityWarnings(x, raw) };

  const p = await run(x);
  const mi = p[0];
  const mResult: Record<string, unknown> = {
    probability: pyRound(mi, 4),
    tier: tier(meta, mi, operatingPoint),
    flagged: mi >= meta.thresholds[operatingPoint],
    operating_point: operatingPoint,
    thresholds: Object.fromEntries(Object.entries(meta.thresholds).map(([k, v]) => [k, pyRound(v, 4)])),
  };
  const vp = meta.val_prevalence;
  if (prevalence !== null && vp) {
    const k = prevalence / (1 - prevalence) / (vp / (1 - vp));
    const odds = (mi / Math.max(1 - mi, 1e-9)) * k;
    mResult.probability_at_prevalence = { prevalence, probability: pyRound(odds / (1 + odds), 4) };
  }
  result.mi = mResult;
  const named: Record<string, number> = {};
  meta.labels.forEach((name, i) => {
    named[name] = pyRound(p[i], 4);
  });
  const regions = REGION_LABELS.filter((r) => r in named);
  if (regions.length) result.location = Object.fromEntries(regions.map((r) => [r, named[r]]));
  const other = Object.entries(named).filter(([k]) => k !== "MI" && !REGION_LABELS.includes(k));
  result.differential = other.length ? Object.fromEntries(other) : null;
  return { result, prepared: x };
}
