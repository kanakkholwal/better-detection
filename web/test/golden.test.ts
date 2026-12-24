import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import * as ort from "onnxruntime-web";
import { beforeAll, describe, expect, test } from "vitest";
import type { LabelProbabilities, ModelMeta, Result } from "../src/core/analyze";
import { analyzeRecord } from "../src/core/pipeline";
import { createRunner } from "../src/core/runner";
import { json, maxDiff, REPO, record, vectors } from "./helpers";

const TOLERANCE = 2e-4;
const meta = json("web/public/model.json") as ModelMeta;
let run: LabelProbabilities;

beforeAll(async () => {
  ort.env.wasm.numThreads = 1;
  run = await createRunner(ort, new Uint8Array(readFileSync(resolve(REPO, "web/public/model.onnx"))), meta);
});

test("model.json sha256 matches the shipped model", async () => {
  const { createHash } = await import("node:crypto");
  const digest = (path: string) =>
    createHash("sha256")
      .update(readFileSync(resolve(REPO, path)))
      .digest("hex");
  expect(digest("web/public/model.onnx")).toBe(meta.sha256);
  expect(digest("ecgmi/deploy/model.onnx")).toBe(meta.sha256);
});

describe("ecgmi.v1 output matches Python", () => {
  for (const c of vectors.cases) {
    test(c.name, async () => {
      const { result } = await analyzeRecord(record(c.files), meta, run, c.read, {
        operatingPoint: c.run.operating_point,
        prevalence: c.run.prevalence,
      });
      const { file, ...input } = result.input;
      expect(file).toBe(record(c.files).name);
      const diff = maxDiff({ ...result, input } satisfies Result, json(c.expected));
      console.log(`max |diff| ${c.name}: ${diff.toExponential(2)}`);
      expect(diff).toBeLessThanOrEqual(TOLERANCE);
    });
  }
});
