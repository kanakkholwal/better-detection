import { type EcgRecord, type ReadOptions, readEcg } from "../readers";
import {
  type Analysis,
  analyze,
  type LabelProbabilities,
  type ModelMeta,
  type RunOptions,
  unreadableResult,
} from "./analyze";

/** MIDetector.analyze_file for files already in memory; input.file is the primary file name. */
export async function analyzeRecord(
  record: EcgRecord,
  meta: ModelMeta,
  run: LabelProbabilities,
  read: ReadOptions = {},
  options: RunOptions = {},
): Promise<Analysis> {
  let ecg: ReturnType<typeof readEcg>;
  try {
    ecg = readEcg(record, read);
  } catch (e) {
    return { result: unreadableResult(meta, record.name, e instanceof Error ? e.message : String(e)), prepared: null };
  }
  const analysis = await analyze(ecg, meta, run, options);
  analysis.result.input = { file: record.name, ...analysis.result.input };
  return analysis;
}
