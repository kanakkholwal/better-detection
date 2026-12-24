import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import {
  type Analysis,
  DISCLAIMER,
  type LabelProbabilities,
  type ModelMeta,
  type OperatingPoint,
} from "./core/analyze";
import { analyzeRecord } from "./core/pipeline";
import { createRunner } from "./core/runner";
import { type EcgRecord, groupFiles, type InputFile } from "./readers";
import { stem } from "./readers/util";
import { drawEcg } from "./ui/plot";
import "./style.css";

// Single-threaded WASM needs no cross-origin isolation; the binary is a hashed same-origin asset.
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = { wasm: wasmUrl };

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const statusEl = $<HTMLParagraphElement>("status");
const resultsEl = $<HTMLElement>("results");
const fileInput = $<HTMLInputElement>("files");
const dropzone = $<HTMLLabelElement>("dropzone");
const opSelect = $<HTMLSelectElement>("operating-point");
const prevalenceInput = $<HTMLInputElement>("prevalence");
const csvFs = $<HTMLInputElement>("csv-fs");
const csvUnits = $<HTMLSelectElement>("csv-units");

$("disclaimer").textContent = DISCLAIMER;

let meta: ModelMeta | null = null;
let run: LabelProbabilities | null = null;
let records: EcgRecord[] = [];

function setStatus(text: string, error = false): void {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", error);
}

async function sha256(bytes: Uint8Array): Promise<string | null> {
  if (!globalThis.crypto?.subtle) return null;
  const digest = await crypto.subtle.digest("SHA-256", bytes as BufferSource);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function loadModel(): Promise<void> {
  const base = import.meta.env.BASE_URL;
  const [metaRes, modelRes] = await Promise.all([fetch(`${base}model.json`), fetch(`${base}model.onnx`)]);
  if (!metaRes.ok || !modelRes.ok) throw new Error("could not load the model files");
  const m = (await metaRes.json()) as ModelMeta;
  const bytes = new Uint8Array(await modelRes.arrayBuffer());
  const digest = await sha256(bytes);
  if (digest !== null && digest !== m.sha256) throw new Error("model.onnx does not match model.json (sha256)");
  run = await createRunner(ort, bytes, m);
  meta = m;
  $("model-line").textContent =
    `Model ${m.model_id} (${m.task}), sha256 ${m.sha256.slice(0, 12)}${digest === null ? " (not verified: no WebCrypto)" : ""}.`;
}

function prevalence(): number | null {
  const raw = prevalenceInput.value.trim();
  if (!raw) return null;
  const p = Number(raw);
  return p > 0 && p < 1 ? p : Number.NaN;
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function percent(v: number): string {
  return `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`;
}

function bars(title: string, values: Record<string, number>): HTMLElement {
  const box = el("div", "bars");
  box.append(el("h4", undefined, title));
  const list = el("dl");
  for (const [name, v] of Object.entries(values)) {
    const row = el("div", "bar-row");
    const track = el("dd", "bar-track");
    const fill = el("span", "bar-fill");
    fill.style.width = `${Math.max(0, Math.min(1, v)) * 100}%`;
    track.append(fill);
    row.append(el("dt", undefined, name), track, el("dd", "bar-value", percent(v)));
    list.append(row);
  }
  box.append(list);
  return box;
}

function list(title: string, items: string[], cls: string): HTMLElement {
  const box = el("div", cls);
  box.append(el("h4", undefined, title));
  const ul = el("ul");
  for (const item of items) ul.append(el("li", undefined, item));
  box.append(ul);
  return box;
}

function card(analysis: Analysis): HTMLElement {
  const { result, prepared } = analysis;
  const article = el("article", "card");
  const file = String(result.input.file ?? "ECG");
  const head = el("header", "card-head");
  head.append(el("h3", undefined, file));
  article.append(head);

  const mi = result.mi as {
    probability: number;
    tier: string;
    flagged: boolean;
    operating_point: string;
    thresholds: Record<string, number>;
    probability_at_prevalence?: { prevalence: number; probability: number };
  } | null;
  if (mi) {
    head.append(el("span", `tier tier-${mi.tier}`, `MI ${mi.tier}`));
    const t = mi.thresholds;
    const score = el("div", "score");
    score.append(
      el("p", "score-value", percent(mi.probability)),
      el("p", "score-label", "Probability of MI, calibrated on PTB-XL"),
      el(
        "p",
        "muted small",
        `${mi.flagged ? "Flagged" : "Not flagged"} at the ${mi.operating_point} threshold (${percent(t[mi.operating_point])}). ` +
          `"Likely" starts at ${percent(t.rule_in ?? t.balanced)}.`,
      ),
    );
    if (mi.probability_at_prevalence) {
      const ap = mi.probability_at_prevalence;
      score.append(el("p", "small", `At ${percent(ap.prevalence)} prevalence: ${percent(ap.probability)}`));
    }
    article.append(score);
    const grid = el("div", "bar-grid");
    if (result.location) grid.append(bars("Location", result.location));
    if (result.differential) grid.append(bars("Differential", result.differential));
    article.append(grid);
  } else {
    head.append(el("span", "tier tier-none", "Not scored"));
  }

  if (result.quality.errors.length) article.append(list("Errors", result.quality.errors, "messages errors"));
  if (result.quality.warnings.length)
    article.append(list("Quality warnings", result.quality.warnings, "messages warnings"));
  const notes = (result.input.notes as string[] | undefined) ?? [];
  if (notes.length) article.append(list("Input notes", notes, "messages notes"));

  if (result.input.format) {
    const leads = (result.input.leads as string[]).length;
    article.append(
      el(
        "p",
        "muted small",
        `${result.input.format}, ${result.input.fs} Hz, ${result.input.duration_s} s, ${leads} leads`,
      ),
    );
  }

  if (prepared) {
    const figure = el("figure", "plot");
    const canvas = el("canvas");
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "12-lead plot of the scored 10 seconds, resampled to 100 Hz");
    figure.append(canvas, el("figcaption", "muted small", "Scored 10 s at 100 Hz. Grid: 0.2 s and 0.5 mV."));
    article.append(figure);
    requestAnimationFrame(() => drawEcg(canvas, prepared));
    new ResizeObserver(() => drawEcg(canvas, prepared)).observe(figure);
  }

  const download = el("button", "button", "Download JSON");
  download.type = "button";
  download.addEventListener("click", () => {
    const blob = new Blob([`${JSON.stringify(result, null, 2)}\n`], { type: "application/json" });
    const a = el("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${stem(file)}.ecgmi.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  const foot = el("footer", "card-foot");
  foot.append(el("p", "muted small", "Research use only, not a diagnosis."), download);
  article.append(foot);
  return article;
}

async function analyzeAll(): Promise<void> {
  if (!meta || !run || !records.length) return;
  const p = prevalence();
  if (Number.isNaN(p)) {
    setStatus("Prevalence must be a number between 0 and 1.", true);
    return;
  }
  const fsRaw = csvFs.value.trim();
  const read = { fs: fsRaw ? Number(fsRaw) : null, units: csvUnits.value };
  const options = { operatingPoint: opSelect.value as OperatingPoint, prevalence: p };
  setStatus(`Analysing ${records.length} record${records.length > 1 ? "s" : ""}…`);
  const cards: HTMLElement[] = [];
  for (const record of records) cards.push(card(await analyzeRecord(record, meta, run, read, options)));
  resultsEl.replaceChildren(...cards);
  setStatus(`Done. ${records.length} record${records.length > 1 ? "s" : ""} analysed in this browser.`);
}

async function takeFiles(list: FileList | null): Promise<void> {
  if (!list?.length) return;
  const files: InputFile[] = await Promise.all(
    Array.from(list, async (f) => ({ name: f.name, bytes: new Uint8Array(await f.arrayBuffer()) })),
  );
  records = groupFiles(files);
  await analyzeAll();
}

fileInput.addEventListener("change", () => void takeFiles(fileInput.files));
for (const type of ["dragenter", "dragover"]) {
  dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragging");
  });
}
for (const type of ["dragleave", "drop"]) {
  dropzone.addEventListener(type, () => dropzone.classList.remove("dragging"));
}
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  void takeFiles((e as DragEvent).dataTransfer?.files ?? null);
});
for (const input of [opSelect, prevalenceInput, csvFs, csvUnits])
  input.addEventListener("change", () => void analyzeAll());

loadModel()
  .then(() => {
    setStatus("Model ready. Choose ECG files to analyse.");
    return analyzeAll();
  })
  .catch((e: unknown) => setStatus(`Model failed to load: ${e instanceof Error ? e.message : String(e)}`, true));
