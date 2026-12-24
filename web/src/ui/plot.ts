import { FS, LEADS, SAMPLES } from "../core/ecg";

const ROW_HEIGHT = 56;
const PX_PER_MV = 20;
const LABEL_WIDTH = 44;

function color(el: Element, name: string, fallback: string): string {
  return getComputedStyle(el).getPropertyValue(name).trim() || fallback;
}

/** Draws the scored 10 s (12 x 1000 mV at 100 Hz), one row per lead, on a 0.2 s / 0.5 mV grid. */
export function drawEcg(canvas: HTMLCanvasElement, x: Float32Array): void {
  const width = Math.max(canvas.parentElement?.clientWidth ?? 600, 320);
  const height = ROW_HEIGHT * LEADS.length;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const plotWidth = width - LABEL_WIDTH;
  const pxPerSample = plotWidth / SAMPLES;
  const minor = color(canvas, "--grid-minor", "#f3d6d6");
  const major = color(canvas, "--grid-major", "#e5a9a9");
  ctx.lineWidth = 1;
  for (let t = 0; t <= SAMPLES; t += FS / 5) {
    ctx.strokeStyle = t % FS === 0 ? major : minor;
    const px = LABEL_WIDTH + t * pxPerSample + 0.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, height);
    ctx.stroke();
  }
  for (let y = 0; y <= height; y += PX_PER_MV / 2) {
    ctx.strokeStyle = minor;
    ctx.beginPath();
    ctx.moveTo(LABEL_WIDTH, y + 0.5);
    ctx.lineTo(width, y + 0.5);
    ctx.stroke();
  }

  ctx.font = "600 12px system-ui, sans-serif";
  ctx.textBaseline = "middle";
  const trace = color(canvas, "--trace", "#111");
  LEADS.forEach((lead, k) => {
    const row = x.subarray(k * SAMPLES, (k + 1) * SAMPLES);
    const sorted = Float32Array.from(row).sort();
    const baseline = sorted[SAMPLES >> 1];
    const mid = k * ROW_HEIGHT + ROW_HEIGHT / 2;
    ctx.fillStyle = trace;
    ctx.fillText(lead === "AVR" ? "aVR" : lead === "AVL" ? "aVL" : lead === "AVF" ? "aVF" : lead, 6, mid);
    ctx.save();
    ctx.beginPath();
    ctx.rect(LABEL_WIDTH, k * ROW_HEIGHT, plotWidth, ROW_HEIGHT);
    ctx.clip();
    ctx.strokeStyle = trace;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let t = 0; t < SAMPLES; t++) {
      const px = LABEL_WIDTH + t * pxPerSample;
      const py = mid - (row[t] - baseline) * PX_PER_MV;
      if (t === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  });
}
