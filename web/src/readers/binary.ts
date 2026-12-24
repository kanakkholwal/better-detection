import dicomParser from "dicom-parser";
import { canonicalLead, type Ecg, toMv, UnreadableEcg } from "../core/ecg";
import { pyParseFloat } from "./util";

function ascii(bytes: Uint8Array, start: number, length: number): string {
  let s = "";
  for (let i = start; i < start + length && i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
  return s;
}

/** EDF duration field to 100 ns ticks, parsed exactly as edflib does. */
function durationTicks(field: string): number {
  const m = /^\s*(\d*)(?:\.(\d*))?\s*$/.exec(field);
  if (!m || (!m[1] && !m[2])) throw new UnreadableEcg(`EDF: bad data record duration '${field.trim()}'`);
  return Number(m[1] || "0") * 1e7 + Number(`${m[2] ?? ""}0000000`.slice(0, 7));
}

/** EDF/EDF+C (16-bit) and BDF (24-bit); physical values as edflib/pyedflib compute them. */
export function readEdf(bytes: Uint8Array): Ecg {
  if (bytes.length < 256) throw new UnreadableEcg("EDF file is too short");
  const bdf = bytes[0] === 0xff;
  const width = bdf ? 3 : 2;
  const reserved = ascii(bytes, 192, 44).trim();
  if (reserved.startsWith("EDF+D") || reserved.startsWith("BDF+D")) {
    throw new UnreadableEcg("discontinuous EDF+D recordings are not supported");
  }
  const ns = Number.parseInt(ascii(bytes, 252, 4), 10);
  if (!(ns > 0) || bytes.length < 256 * (ns + 1)) throw new UnreadableEcg("EDF header is incomplete");
  const ticks = durationTicks(ascii(bytes, 244, 8));
  const field = (offset: number, size: number) =>
    Array.from({ length: ns }, (_, i) => ascii(bytes, 256 + offset * ns + i * size, size));
  const labels = field(0, 16);
  const dims = field(16 + 80, 8);
  const num = (offset: number) => field(offset, 8).map((s) => pyParseFloat(s));
  const pmin = num(16 + 80 + 8);
  const pmax = num(16 + 80 + 16);
  const dmin = num(16 + 80 + 24);
  const dmax = num(16 + 80 + 32);
  const perRecord = field(16 + 80 + 40 + 80, 8).map((s) => Number.parseInt(s, 10));
  const recordBytes = perRecord.reduce((a, b) => a + b, 0) * width;
  let records = Number.parseInt(ascii(bytes, 236, 8), 10);
  const headerBytes = 256 * (ns + 1);
  const available = Math.floor((bytes.length - headerBytes) / recordBytes);
  if (!(records >= 0)) records = available;
  if (available < records) throw new UnreadableEcg("EDF file is shorter than its header says");

  const chans = labels.map((_, i) => i).filter((i) => !labels[i].toLowerCase().includes("annotation"));
  if (!chans.length) throw new UnreadableEcg("EDF file has no signals");
  const rates = [...new Set(chans.map((i) => perRecord[i] / (ticks / 1e7)))];
  if (rates.length !== 1) {
    throw new UnreadableEcg(`leads sampled at different rates: [${rates.sort((a, b) => a - b).join(", ")}]`);
  }
  const starts: number[] = [];
  perRecord.reduce((acc, n, i) => {
    starts[i] = acc;
    return acc + n * width;
  }, 0);
  const signal = chans.map((c) => {
    const bitvalue = (pmax[c] - pmin[c]) / (dmax[c] - dmin[c]);
    const offset = pmax[c] / bitvalue - dmax[c];
    const scale = toMv(dims[c]);
    const n = perRecord[c];
    const out = new Float64Array(records * n);
    for (let r = 0; r < records; r++) {
      const base = headerBytes + r * recordBytes + starts[c];
      for (let k = 0; k < n; k++) {
        const p = base + k * width;
        const d = bdf
          ? ((bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16)) << 8) >> 8
          : ((bytes[p] | (bytes[p + 1] << 8)) << 16) >> 16;
        out[r * n + k] = bitvalue * (offset + d) * scale;
      }
    }
    return out;
  });
  return {
    signal,
    fs: rates[0],
    leads: chans.map((i) => canonicalLead(labels[i].trimEnd())),
    source: "edf",
    notes: [],
  };
}

const WAVEFORM_DTYPES: Record<string, [number, (v: DataView, o: number) => number]> = {
  "8 SB": [1, (v, o) => v.getInt8(o)],
  "8 UB": [1, (v, o) => v.getUint8(o)],
  "8 MB": [1, (v, o) => v.getUint8(o)],
  "8 AB": [1, (v, o) => v.getUint8(o)],
  "16 SS": [2, (v, o) => v.getInt16(o, true)],
  "16 US": [2, (v, o) => v.getUint16(o, true)],
  "32 SL": [4, (v, o) => v.getInt32(o, true)],
  "32 UL": [4, (v, o) => v.getUint32(o, true)],
};
const LITTLE_ENDIAN_SYNTAXES = ["1.2.840.10008.1.2", "1.2.840.10008.1.2.1"];

type DataSet = ReturnType<typeof dicomParser.parseDicom>;

function items(ds: DataSet, tag: string): DataSet[] {
  return (ds.elements[tag]?.items ?? []).map((item) => item.dataSet).filter((d): d is DataSet => d !== undefined);
}

function dsFloat(ds: DataSet, tag: string, fallback: number): number {
  const s = ds.string(tag);
  return s === undefined || s === "" ? fallback : pyParseFloat(s);
}

/** DICOM waveform: the rhythm multiplex group (else the longest), as pydicom's waveform_array. */
export function readDicom(bytes: Uint8Array): Ecg {
  let ds: DataSet;
  try {
    ds = dicomParser.parseDicom(bytes);
  } catch (e) {
    throw new UnreadableEcg(`DICOM: ${e instanceof Error ? e.message : String(e)}`);
  }
  const syntax = ds.string("x00020010")?.replace(/\0/g, "").trim() ?? "1.2.840.10008.1.2";
  if (!LITTLE_ENDIAN_SYNTAXES.includes(syntax)) {
    throw new UnreadableEcg(`DICOM transfer syntax ${syntax} is not supported in the browser`);
  }
  const groups = items(ds, "x54000100");
  if (!groups.length) throw new UnreadableEcg("DICOM file has no waveform");
  const labels = groups.map((g) => (g.string("x003a0020") ?? "").toUpperCase());
  const lengths = groups.map((g) => g.uint32("x003a0010") ?? 0);
  // Decision (code): the rhythm strip, not the median beat; else the longest group.
  const gi = labels.includes("RHYTHM") ? labels.indexOf("RHYTHM") : lengths.indexOf(Math.max(...lengths));
  const g = groups[gi];
  const nch = g.uint16("x003a0005") ?? 0;
  const nsamp = lengths[gi];
  const bits = g.uint16("x54001004");
  const interp = (g.string("x54001006") ?? "").trim();
  const data = g.elements.x54001010;
  const dtype = WAVEFORM_DTYPES[`${bits} ${interp}`];
  if (!nch || !nsamp || !data || !dtype) throw new UnreadableEcg("DICOM waveform group is missing required elements");
  const [size, get] = dtype;
  if (data.length < nch * nsamp * size) throw new UnreadableEcg("DICOM waveform data is shorter than declared");
  const view = new DataView(bytes.buffer, bytes.byteOffset + data.dataOffset, nch * nsamp * size);
  const chans = items(g, "x003a0200");
  if (chans.length !== nch) throw new UnreadableEcg("DICOM channel definitions do not match the channel count");
  const signal = chans.map((ch, c) => {
    const units = items(ch, "x003a0211")[0]?.string("x00080100");
    if (units === undefined) throw new UnreadableEcg("DICOM channel has no sensitivity units");
    const scale = toMv(units);
    const sensitivity = dsFloat(ch, "x003a0210", 1.0);
    const correction = dsFloat(ch, "x003a0212", 1.0);
    const baseline = dsFloat(ch, "x003a0213", 0.0);
    const out = new Float64Array(nsamp);
    for (let t = 0; t < nsamp; t++) {
      out[t] = (get(view, (t * nch + c) * size) * sensitivity * correction + baseline) * scale;
    }
    return out;
  });
  const names = chans.map((ch) => canonicalLead(items(ch, "x003a0208")[0]?.string("x00080104") ?? ""));
  const fs = pyParseFloat(g.string("x003a001a") ?? "");
  return { signal, fs, leads: names, source: "dicom", notes: [] };
}
