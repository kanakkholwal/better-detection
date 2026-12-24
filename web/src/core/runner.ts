import type * as Ort from "onnxruntime-web";
import type { LabelProbabilities, ModelMeta } from "./analyze";
import { LEADS, SAMPLES } from "./ecg";

/** Wraps an ONNX session: ecg_mv [1, 12, 1000] to P per label (P(MI) first), as MIDetector.label_probabilities. */
export async function createRunner(ort: typeof Ort, model: Uint8Array, meta: ModelMeta): Promise<LabelProbabilities> {
  const session = await ort.InferenceSession.create(model, {
    executionProviders: ["wasm"],
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
  });
  const output = meta.labels.length === 1 ? "probability" : "label_probabilities";
  return async (x: Float32Array) => {
    const feeds = { ecg_mv: new ort.Tensor("float32", x, [1, LEADS.length, SAMPLES]) };
    const result = await session.run(feeds, [output]);
    return Float32Array.from(result[output].data as Float32Array);
  };
}
