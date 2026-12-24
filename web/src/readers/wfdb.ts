import { canonicalLead, type Ecg, toMv, UnreadableEcg } from "../core/ecg";
import { decodeText, type InputFile } from "./util";

interface SignalSpec {
  file: string;
  fmt: number;
  offset: number;
  gain: number;
  baseline: number;
  units: string;
  name: string;
}

// Digital value WFDB reserves for "no sample"; wfdb-python turns it into NaN.
const INVALID: Record<number, number> = { 16: -32768, 61: -32768, 80: -128, 212: -2048, 24: -8388608, 32: -2147483648 };
const DEFAULT_GAIN = 200;

function parseSignalLine(line: string): SignalSpec {
  const parts = line.trim().split(/\s+/);
  const [file, fmtSpec, gainSpec, , adcZero] = parts;
  const fm = /^(\d+)(?:x(\d+))?(?::(-?\d+))?(?:\+(\d+))?$/.exec(fmtSpec ?? "");
  if (!fm) throw new UnreadableEcg(`WFDB header: bad format field '${fmtSpec}'`);
  const fmt = Number(fm[1]);
  if (!(fmt in INVALID)) throw new UnreadableEcg(`WFDB format ${fmt} is not supported in the browser`);
  if (fm[2] && Number(fm[2]) !== 1)
    throw new UnreadableEcg("WFDB records with several samples per frame are not supported");
  if (fm[3] && Number(fm[3]) !== 0) throw new UnreadableEcg("WFDB records with sample skew are not supported");
  const gm = /^([-+0-9.eE]+)?(?:\((-?\d+)\))?(?:\/(.+))?$/.exec(gainSpec ?? "");
  if (gainSpec !== undefined && !gm) throw new UnreadableEcg(`WFDB header: bad gain field '${gainSpec}'`);
  const gain = gm?.[1] ? Number(gm[1]) : 0;
  const zero = adcZero !== undefined ? Number(adcZero) : 0;
  return {
    file,
    fmt,
    offset: fm[4] ? Number(fm[4]) : 0,
    gain: gain === 0 ? DEFAULT_GAIN : gain,
    baseline: gm?.[2] !== undefined ? Number(gm[2]) : zero,
    units: gm?.[3] ?? "mV",
    name: parts.slice(8).join(" "),
  };
}

function decode(bytes: Uint8Array, fmt: number, count: number): Int32Array {
  const out = new Int32Array(count);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const width: Record<number, number> = { 16: 2, 61: 2, 80: 1, 24: 3, 32: 4 };
  const need = fmt === 212 ? Math.ceil((count * 3) / 2) : count * width[fmt];
  if (bytes.length < need) throw new UnreadableEcg("WFDB .dat file is shorter than its header says");
  for (let i = 0; i < count; i++) {
    if (fmt === 16) out[i] = view.getInt16(2 * i, true);
    else if (fmt === 61) out[i] = view.getInt16(2 * i, false);
    else if (fmt === 80) out[i] = bytes[i] - 128;
    else if (fmt === 32) out[i] = view.getInt32(4 * i, true);
    else if (fmt === 24) out[i] = ((bytes[3 * i] | (bytes[3 * i + 1] << 8) | (bytes[3 * i + 2] << 16)) << 8) >> 8;
    else {
      const b = 3 * (i >> 1);
      const v = i % 2 === 0 ? bytes[b] | ((bytes[b + 1] & 0x0f) << 8) : bytes[b + 2] | ((bytes[b + 1] & 0xf0) << 4);
      out[i] = (v << 20) >> 20;
    }
  }
  return out;
}

/** WFDB header plus its .dat file(s), physical = (digital - baseline) / gain as wfdb.rdsamp. */
export function readWfdb(header: InputFile, files: InputFile[]): Ecg {
  const lines = decodeText(header.bytes)
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith("#"));
  if (!lines.length) throw new UnreadableEcg("empty WFDB header");
  const rec = lines[0].split(/\s+/);
  if (rec[0].includes("/")) throw new UnreadableEcg("multi-segment WFDB records are not supported");
  const nsig = Number(rec[1]);
  if (!Number.isInteger(nsig) || nsig < 1) throw new UnreadableEcg("WFDB header: bad signal count");
  const fs = rec[2] !== undefined ? Number.parseFloat(rec[2]) : 250;
  if (Number.isNaN(fs)) throw new UnreadableEcg("WFDB header: bad sampling frequency");
  const specs = lines.slice(1, 1 + nsig).map(parseSignalLine);
  if (specs.length < nsig) throw new UnreadableEcg("WFDB header lists fewer signals than it declares");

  const byName = new Map(files.map((f) => [f.name, f]));
  const signal: Float64Array[] = new Array(nsig);
  const groups = new Map<string, number[]>();
  specs.forEach((s, i) => {
    groups.set(s.file, [...(groups.get(s.file) ?? []), i]);
  });
  let nsamp = rec[3] !== undefined ? Number(rec[3]) : Number.NaN;
  for (const [file, members] of groups) {
    const dat = byName.get(file);
    if (!dat) throw new UnreadableEcg(`WFDB signal file ${file} was not selected; select the .hea and .dat together`);
    const first = specs[members[0]];
    if (members.some((m) => specs[m].fmt !== first.fmt)) {
      throw new UnreadableEcg("mixed formats within one WFDB .dat file are not supported");
    }
    const body = dat.bytes.subarray(first.offset);
    const bytesPerFrame =
      first.fmt === 212
        ? 1.5 * members.length
        : ({ 16: 2, 61: 2, 80: 1, 24: 3, 32: 4 }[first.fmt] ?? 0) * members.length;
    if (Number.isNaN(nsamp)) nsamp = Math.floor(body.length / bytesPerFrame);
    const digital = decode(body, first.fmt, nsamp * members.length);
    members.forEach((m, k) => {
      const s = specs[m];
      const out = new Float64Array(nsamp);
      const scale = toMv(s.units);
      const invalid = INVALID[s.fmt];
      for (let t = 0; t < nsamp; t++) {
        const d = digital[t * members.length + k];
        out[t] = d === invalid ? Number.NaN : ((d - s.baseline) / s.gain) * scale;
      }
      signal[m] = out;
    });
  }
  return { signal, fs, leads: specs.map((s) => canonicalLead(s.name)), source: "wfdb", notes: [] };
}
