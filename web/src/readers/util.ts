import { DOMParser, type Element } from "@xmldom/xmldom";
import { UnreadableEcg } from "../core/ecg";

/** One user-selected file, fully in memory. */
export interface InputFile {
  name: string;
  bytes: Uint8Array;
}

export function suffix(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(dot).toLowerCase() : "";
}

export function stem(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(0, dot) : name;
}

export function decodeText(bytes: Uint8Array, fallback = "utf-8"): string {
  if (bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) {
    return new TextDecoder("utf-8").decode(bytes.subarray(3));
  }
  if (bytes[0] === 0xff && bytes[1] === 0xfe) return new TextDecoder("utf-16le").decode(bytes.subarray(2));
  if (bytes[0] === 0xfe && bytes[1] === 0xff) return new TextDecoder("utf-16be").decode(bytes.subarray(2));
  let label = fallback;
  const head = new TextDecoder("latin1").decode(bytes.subarray(0, 200));
  const declared = /^<\?xml[^>]*encoding=["']([A-Za-z0-9._-]+)["']/.exec(head);
  if (declared) label = declared[1];
  try {
    return new TextDecoder(label).decode(bytes);
  } catch {
    return new TextDecoder("utf-8").decode(bytes);
  }
}

/** Parses XML without fetching DTDs or expanding external entities. */
export function parseXml(bytes: Uint8Array): Element {
  let doc: ReturnType<DOMParser["parseFromString"]>;
  try {
    doc = new DOMParser({
      onError: (level, message) => {
        if (level !== "warning") throw new Error(message);
      },
    }).parseFromString(decodeText(bytes), "text/xml");
  } catch (e) {
    throw new UnreadableEcg(`invalid XML: ${(e as Error).message.split("\n")[0]}`);
  }
  if (!doc.documentElement) throw new UnreadableEcg("invalid XML: no root element");
  return doc.documentElement;
}

export function localName(el: Element): string {
  return (el.localName ?? el.nodeName.split(":").pop() ?? "").toString();
}

export function childElements(el: Element, name?: string): Element[] {
  const out: Element[] = [];
  for (let n = el.firstChild; n; n = n.nextSibling) {
    if (n.nodeType === 1 && (name === undefined || (n as Element).nodeName === name)) out.push(n as Element);
  }
  return out;
}

/** ElementTree's Element.text: the text before the first child element. */
export function leadingText(el: Element): string | null {
  let text = "";
  let any = false;
  for (let n = el.firstChild; n; n = n.nextSibling) {
    if (n.nodeType === 1) break;
    if (n.nodeType === 3 || n.nodeType === 4) {
      text += n.nodeValue ?? "";
      any = true;
    }
  }
  return any ? text : null;
}

/** ElementTree's findtext(name, default) over direct children. */
export function findText(el: Element, name: string, fallback: string | null = null): string | null {
  const child = childElements(el, name)[0];
  if (!child) return fallback;
  return leadingText(child) ?? "";
}

/** Python's float(): surrounding whitespace allowed, nothing else. */
export function pyParseFloat(s: string | null | undefined): number {
  const t = (s ?? "").trim().toLowerCase();
  if (/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/.test(t)) return Number(t);
  const special = /^([+-]?)(inf|infinity|nan)$/.exec(t);
  if (special) return special[2] === "nan" ? Number.NaN : special[1] === "-" ? -Infinity : Infinity;
  throw new UnreadableEcg(`could not convert string to float: '${s ?? ""}'`);
}

/** Python's int() on a string. */
export function pyParseInt(s: string | null | undefined): number {
  const t = (s ?? "").trim();
  if (!/^[+-]?\d+$/.test(t)) throw new UnreadableEcg(`invalid literal for int() with base 10: '${s ?? ""}'`);
  return Number(t);
}

/** Python's base64.b64decode(validate=False): characters outside the alphabet are dropped. */
export function base64Decode(text: string): Uint8Array {
  const clean = text.replace(/[^A-Za-z0-9+/=]/g, "").replace(/=+$/, "");
  if (clean.length % 4 === 1) throw new UnreadableEcg("invalid base64 data");
  const bin = atob(clean + "=".repeat((4 - (clean.length % 4)) % 4));
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
