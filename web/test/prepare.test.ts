import { describe, expect, test } from "vitest";
import { canonicalLead } from "../src/core/ecg";
import { prepare } from "../src/core/prepare";
import { pyFixed, pyRound, roundHalfEven } from "../src/core/pyformat";
import { resamplePoly } from "../src/core/resample";
import { readEcg } from "../src/readers";
import { f32, f64, record, vectors } from "./helpers";

describe("resample_poly(padtype='line')", () => {
  for (const c of vectors.resample) {
    test(`${c.fs} Hz to 100 Hz`, () => {
      const x = f64(c.input);
      const want = f64(c.output);
      let worst = 0;
      for (let ch = 0; ch < c.channels; ch++) {
        const col = Float64Array.from({ length: c.n_in }, (_, t) => x[t * c.channels + ch]);
        const y = resamplePoly(col, c.up, c.down);
        expect(y.length).toBe(c.n_out);
        for (let t = 0; t < c.n_out; t++) worst = Math.max(worst, Math.abs(y[t] - want[t * c.channels + ch]));
      }
      expect(worst).toBeLessThan(1e-9);
    });
  }
});

describe("prepare() matches Python", () => {
  for (const c of vectors.cases.filter((v) => v.prepared)) {
    test(c.name, () => {
      const ecg = readEcg(record(c.files), c.read);
      const x = prepare(
        ecg.signal,
        ecg.fs,
        ecg.leads,
        ecg.leads.map(() => "mV"),
      );
      const want = f32(c.prepared as string);
      let worst = 0;
      for (let i = 0; i < want.length; i++) worst = Math.max(worst, Math.abs(x[i] - want[i]));
      expect(worst).toBeLessThan(1e-5);
    });
  }
});

describe("Python formatting", () => {
  test("round half even on exact ties only", () => {
    expect(pyFixed(0.125, 2)).toBe("0.12");
    expect(pyFixed(0.375, 2)).toBe("0.38");
    expect(pyFixed(2.675, 2)).toBe("2.67");
    expect(pyFixed(-0.125, 2)).toBe("-0.12");
    expect(pyFixed(5, 1)).toBe("5.0");
    expect(pyRound(0.00385, 4)).toBe(0.0039);
    expect(roundHalfEven(2.5)).toBe(2);
    expect(roundHalfEven(3.5)).toBe(4);
  });

  test("canonical lead names", () => {
    expect(["Lead I (Einthoven)", "MDC_ECG_LEAD_aVR", "v1", "DI", "lead_II", " DIII "].map(canonicalLead)).toEqual([
      "I",
      "AVR",
      "V1",
      "I",
      "II",
      "III",
    ]);
  });
});
