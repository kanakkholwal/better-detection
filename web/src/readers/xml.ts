import type { Element } from "@xmldom/xmldom";
import { canonicalLead, type Ecg, toMv, UnreadableEcg } from "../core/ecg";
import { base64Decode, childElements, findText, leadingText, localName, pyParseFloat, pyParseInt } from "./util";

export function readMuseXml(root: Element): Ecg {
  const rhythm = childElements(root, "Waveform").filter(
    (w) => (findText(w, "WaveformType") ?? "").trim().toLowerCase() === "rhythm",
  );
  if (!rhythm.length) throw new UnreadableEcg("MUSE XML has no rhythm waveform");
  const wave = rhythm[0];
  const names: string[] = [];
  const columns: Float64Array[] = [];
  for (const lead of childElements(wave, "LeadData")) {
    // Some exports write the scale with a decimal comma ("4,88").
    const perBit = pyParseFloat((findText(lead, "LeadAmplitudeUnitsPerBit", "1") ?? "").replace(/,/g, "."));
    const bytes = base64Decode((findText(lead, "WaveFormData", "") ?? "").split(/\s+/).join(""));
    if (bytes.length % 2) throw new UnreadableEcg("buffer size must be a multiple of element size");
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const scale = toMv(findText(lead, "LeadAmplitudeUnits", "MICROVOLTS") ?? "");
    const col = new Float64Array(bytes.length / 2);
    for (let i = 0; i < col.length; i++) col[i] = view.getInt16(2 * i, true) * perBit * scale;
    columns.push(col);
    names.push(canonicalLead(findText(lead, "LeadID", "") ?? ""));
  }
  if (new Set(columns.map((c) => c.length)).size > 1) throw new UnreadableEcg("MUSE leads have different lengths");
  if (!columns.length) throw new UnreadableEcg("MUSE rhythm waveform has no leads");
  const base = findText(wave, "SampleBase");
  if (base === null) throw new UnreadableEcg("MUSE XML has no SampleBase");
  return { signal: columns, fs: pyParseFloat(base), leads: names, source: "muse_xml", notes: [] };
}

class LzwDecoder {
  private offset = 0;
  private bitCount = 0;
  private bitBuffer = 0;
  private previous: number[] = [];
  private nextCode = 256;
  private readonly maxCode: number;
  private readonly strings = new Map<number, number[]>();
  private current: number[] | null = null;
  private position = 0;

  constructor(
    private readonly buffer: Uint8Array,
    private readonly bits: number,
  ) {
    this.maxCode = (1 << bits) - 2;
    for (let c = 0; c < 256; c++) this.strings.set(c, [c]);
  }

  read(): number {
    if (this.current === null || this.position === this.current.length) {
      this.current = this.readNextString();
      this.position = 0;
    }
    return this.current.length > 0 ? this.current[this.position++] & 0xff : -1;
  }

  private readNextString(): number[] {
    const code = this.readCodepoint();
    if (code < 0 || code > this.maxCode) return [];
    let data = this.strings.get(code);
    if (data === undefined) {
      if (!this.previous.length) throw new UnreadableEcg("corrupt Philips XLI waveform");
      data = [...this.previous, this.previous[0]];
      this.strings.set(code, data);
    }
    if (this.previous.length > 0 && this.nextCode <= this.maxCode) {
      this.strings.set(this.nextCode++, [...this.previous, data[0]]);
    }
    this.previous = data;
    return data;
  }

  private readCodepoint(): number {
    while (this.bitCount <= 24) {
      if (this.offset < this.buffer.length) {
        this.bitBuffer = (this.bitBuffer | (this.buffer[this.offset++] << (24 - this.bitCount))) >>> 0;
        this.bitCount += 8;
      } else if (this.bitCount < this.bits) {
        return -1;
      } else {
        break;
      }
    }
    const code = (this.bitBuffer >>> (32 - this.bits)) & 0xffff;
    this.bitBuffer = (this.bitBuffer << this.bits) >>> 0;
    this.bitCount -= this.bits;
    return code;
  }
}

const s16 = (v: number) => (v << 16) >> 16;

function int16Checked(v: number): number {
  if (v < -32768 || v > 32767) throw new UnreadableEcg(`Python integer ${v} out of bounds for int16`);
  return v;
}

/** Port of sierraecg 0.4.0 xli_decode (LZW, then second-difference deltas). */
export function xliDecode(data: Uint8Array): Int16Array[] {
  const leads: Int16Array[] = [];
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  let offset = 0;
  while (offset < data.length) {
    if (offset + 8 > data.length) throw new UnreadableEcg("truncated Philips XLI chunk header");
    const size = view.getInt32(offset, true);
    const start = view.getInt16(offset + 6, true);
    offset += 8;
    const chunk = data.subarray(offset, offset + Math.max(size, 0));
    offset += size;
    const decoder = new LzwDecoder(chunk, 10);
    const buffer: number[] = [];
    for (let b = decoder.read(); b !== -1; b = decoder.read()) buffer.push(b & 0xff);
    if (buffer.length % 2 === 1) buffer.push(0);
    const half = buffer.length / 2;
    const deltas = new Int16Array(half);
    for (let i = 0; i < half; i++) deltas[i] = s16((buffer[i] << 8) | buffer[half + i]);
    let x = deltas[0];
    let y = deltas[1];
    let last = start;
    for (let i = 2; i < half; i++) {
      const z = y + y - x - last;
      last = deltas[i] - 64;
      deltas[i] = int16Checked(z);
      x = y;
      y = z;
    }
    leads.push(deltas);
  }
  return leads;
}

function byTag(el: Element, tag: string): Element | null {
  return el.getElementsByTagName(tag)[0] ?? null;
}

function need(el: Element | null, tag: string): Element {
  const found = el ? byTag(el, tag) : null;
  if (!found) throw new UnreadableEcg(`Philips XML is missing <${tag}>`);
  return found;
}

/** minidom get_text: direct text children only. */
function text(el: Element): string {
  let out = "";
  for (let n = el.firstChild; n; n = n.nextSibling) if (n.nodeType === 3) out += n.nodeValue ?? "";
  return out;
}

function attr(el: Element, name: string, fallback?: string): string {
  if (el.hasAttribute(name)) return el.getAttribute(name) ?? "";
  if (fallback === undefined) throw new UnreadableEcg(`Philips XML is missing attribute ${name}`);
  return fallback;
}

function leadLabels(signal: Element, parsed: Element): string[] {
  const labels = attr(parsed, "leadlabels", "");
  if (labels !== "") return labels.split(" ").slice(0, pyParseInt(attr(parsed, "numberofleads")));
  const count = pyParseInt(text(need(signal, "numberchannelsallocated")));
  const used = text(need(signal, "acquisitiontype"));
  const std = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];
  return Array.from({ length: count }, (_, i) =>
    ["STD-12", "10-WIRE"].includes(used) && i < 12 ? std[i] : `Channel ${i + 1}`,
  );
}

/** Port of sierraecg.read_file plus ecgmi's resolution handling (microvolts per unit). */
export function readPhilipsXml(root: Element): Ecg {
  const first = (el: Element): Element | undefined =>
    ["signalresolution", "resolution"].includes(localName(el))
      ? el
      : childElements(el).reduce<Element | undefined>((found, c) => found ?? first(c), undefined);
  const resEl = first(root);
  const res = resEl ? leadingText(resEl) : null;
  if (res === null) throw new UnreadableEcg("Philips XML has no signal resolution");

  const top = root.nodeName === "restingecgdata" ? root : need(root, "restingecgdata");
  const info = need(top, "documentinfo");
  const docType = text(need(info, "documenttype"));
  const docVer = text(need(info, "documentversion"));
  if (!["SierraECG", "PhilipsECG"].includes(docType) || !["1.03", "1.04", "1.04.01", "1.04.02"].includes(docVer)) {
    throw new UnreadableEcg(`Files of type ${docType} ${docVer} are unsupported`);
  }
  const signal = need(need(top, "dataacquisition"), "signalcharacteristics");
  const parsed = need(top, "parsedwaveforms");
  const fs = pyParseInt(text(need(signal, "samplingrate")));
  const duration = pyParseInt(attr(parsed, "durationperchannel"));
  const labels = leadLabels(signal, parsed);
  const encoding = attr(parsed, "dataencoding");
  if (encoding !== "Base64") throw new UnreadableEcg(`Waveform data encoding unsupported: ${encoding}`);
  const data = base64Decode(text(parsed));
  const compression = attr(parsed, "compressmethod", attr(parsed, "compression", "Uncompressed"));
  let waves: Int16Array[];
  if (compression === "XLI") {
    waves = xliDecode(data);
  } else if (compression === "Uncompressed") {
    // Decision (code): sierraecg 0.4.0 fails here (it writes into a read-only numpy buffer); this decodes a copy.
    const count = Math.trunc(duration * (fs / 1000));
    const all = new Int16Array(Math.floor(data.length / 2));
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    for (let i = 0; i < all.length; i++) all[i] = view.getInt16(2 * i, true);
    waves = [];
    for (let off = 0; off < labels.length * count; off += count) waves.push(all.slice(off, off + count));
  } else {
    throw new UnreadableEcg(`Waveform data compression algorithm unsupported: ${compression}`);
  }
  if (waves.length < labels.length || labels.length < 6) {
    throw new UnreadableEcg("Philips XML has fewer waveforms than lead labels");
  }
  const [i, ii, iii, avr, avl, avf] = waves;
  // Philips stores III and the augmented leads as residuals; the arithmetic is int16 as in sierraecg.
  for (let t = 0; t < iii.length; t++) iii[t] = s16(ii[t] - i[t]) - iii[t];
  for (let t = 0; t < avr.length; t++) avr[t] = s16(-avr[t]) - Math.floor(s16(i[t] + ii[t]) / 2);
  for (let t = 0; t < avl.length; t++) avl[t] = Math.floor(s16(i[t] - iii[t]) / 2) - avl[t];
  for (let t = 0; t < avf.length; t++) avf[t] = Math.floor(s16(ii[t] + iii[t]) / 2) - avf[t];

  const used = waves.slice(0, labels.length);
  const n = Math.min(...used.map((w) => w.length));
  const resolution = pyParseFloat(res);
  return {
    signal: used.map((w) => Float64Array.from(w.subarray(0, n), (v) => v * resolution * 1e-3)),
    fs,
    leads: labels.map(canonicalLead),
    source: "philips_xml",
    notes: [],
  };
}
