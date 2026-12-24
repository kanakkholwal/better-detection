import { describe, expect, test } from "vitest";
import type { ModelMeta } from "../src/core/analyze";
import { analyzeRecord } from "../src/core/pipeline";
import { groupFiles } from "../src/readers";
import { json, maxDiff, record } from "./helpers";

const meta = json("web/public/model.json") as ModelMeta;
const neverRun = async (): Promise<Float32Array> => {
  throw new Error("the model must not run for unreadable input");
};

describe("file grouping and refusal", () => {
  test("a WFDB header takes its .dat; other files stand alone", () => {
    const files = record([
      "tests/fixtures/ptbxl/00009_hr.dat",
      "tests/fixtures/ptbxl/00009_hr.hea",
      "tests/fixtures/philips/philips_1_03.xml",
    ]).files;
    expect(groupFiles(files).map((r) => r.name)).toEqual(["00009_hr.hea", "philips_1_03.xml"]);
  });

  test("a .dat without its header is unreadable, not guessed", async () => {
    const { result } = await analyzeRecord(record(["tests/fixtures/ptbxl/00009_hr.dat"]), meta, neverRun);
    expect(result.quality.errors).toEqual([
      "unreadable: 00009_hr.hea not selected; select the WFDB .hea and .dat files together",
    ]);
    expect(result.mi).toBeNull();
  });

  test("unknown files are refused", async () => {
    const r = record(["web/test/vectors/files/synth_212.dat"]);
    const renamed = { ...r, name: "x.bin", primary: { ...r.primary, name: "x.bin" } };
    const { result } = await analyzeRecord(renamed, meta, neverRun);
    expect(result.quality.errors).toEqual(["unreadable: unsupported file: x.bin (unknown)"]);
  });
});

test("maxDiff sees numeric and structural differences", () => {
  expect(maxDiff({ a: [1, 2.5] }, { a: [1, 2.4] })).toBeCloseTo(0.1);
  expect(() => maxDiff({ a: 1 }, { b: 1 })).toThrow();
  expect(() => maxDiff({ a: "x" }, { a: "y" })).toThrow();
});
