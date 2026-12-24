import { readFileSync } from "node:fs";
import { basename, resolve } from "node:path";
import type { EcgRecord, ReadOptions } from "../src/readers";

export const REPO = resolve(import.meta.dirname, "../..");

export interface ResampleCase {
  fs: number;
  up: number;
  down: number;
  n_in: number;
  n_out: number;
  channels: number;
  input: string;
  output: string;
}

export interface VectorCase {
  name: string;
  files: string[];
  read: ReadOptions;
  run: { operating_point?: "screen" | "balanced"; prevalence?: number };
  expected: string;
  prepared: string | null;
}

export const vectors: { resample: ResampleCase[]; cases: VectorCase[] } = JSON.parse(
  readFileSync(resolve(REPO, "web/test/vectors/vectors.json"), "utf8"),
);

function bytes(path: string): Uint8Array {
  return new Uint8Array(readFileSync(resolve(REPO, path)));
}

export function f64(path: string): Float64Array {
  const b = bytes(path);
  return new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}

export function f32(path: string): Float32Array {
  const b = bytes(path);
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}

export function json(path: string): unknown {
  return JSON.parse(readFileSync(resolve(REPO, path), "utf8"));
}

export function record(files: string[]): EcgRecord {
  const loaded = files.map((f) => ({ name: basename(f), bytes: bytes(f) }));
  return { name: loaded[0].name, primary: loaded[0], files: loaded };
}

/** Largest |a - b| over every number; throws on any structural or non-numeric mismatch. */
export function maxDiff(actual: unknown, expected: unknown, path = "$"): number {
  if (typeof expected === "number") {
    if (typeof actual !== "number") throw new Error(`${path}: expected number, got ${JSON.stringify(actual)}`);
    return Math.abs(actual - expected);
  }
  if (expected === null || typeof expected !== "object") {
    if (actual !== expected) throw new Error(`${path}: ${JSON.stringify(actual)} != ${JSON.stringify(expected)}`);
    return 0;
  }
  if (typeof actual !== "object" || actual === null || Array.isArray(actual) !== Array.isArray(expected)) {
    throw new Error(`${path}: ${JSON.stringify(actual)} != ${JSON.stringify(expected)}`);
  }
  const a = actual as Record<string, unknown>;
  const e = expected as Record<string, unknown>;
  const keysA = Object.keys(a);
  const keysE = Object.keys(e);
  if (keysA.join() !== keysE.join()) throw new Error(`${path}: keys [${keysA}] != [${keysE}]`);
  return Math.max(0, ...keysE.map((k) => maxDiff(a[k], e[k], `${path}.${k}`)));
}
