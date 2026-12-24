import { completeLimbLeads, type Ecg, UnreadableEcg } from "../core/ecg";
import { readDicom, readEdf } from "./binary";
import { readCsv, readJson } from "./text";
import { type InputFile, localName, parseXml, stem, suffix } from "./util";
import { readWfdb } from "./wfdb";
import { readMuseXml, readPhilipsXml } from "./xml";

export type { InputFile } from "./util";

/** CSV only, as Python's --fs and --units. */
export interface ReadOptions {
  fs?: number | null;
  units?: string;
}

/** A record to score: the primary file (the .hea for WFDB) and every file it may need. */
export interface EcgRecord {
  name: string;
  primary: InputFile;
  files: InputFile[];
}

/** Groups a drop of files into records: each WFDB header takes its .dat files, the rest stand alone. */
export function groupFiles(files: InputFile[]): EcgRecord[] {
  const headers = new Set(files.filter((f) => suffix(f.name) === ".hea").map((f) => stem(f.name)));
  return files
    .filter((f) => suffix(f.name) !== ".dat" || !headers.has(stem(f.name)))
    .map((f) => ({ name: f.name, primary: f, files }));
}

export function sniff(file: InputFile, siblings: InputFile[]): string {
  const ext = suffix(file.name);
  if (ext === ".hea" || ext === ".dat") return "wfdb";
  if (!ext && siblings.some((s) => s.name === `${file.name}.hea`)) return "wfdb";
  if ([".csv", ".tsv", ".txt"].includes(ext)) return "csv";
  if ([".edf", ".bdf"].includes(ext)) return "edf";
  if (ext === ".json") return "json";
  if (ext === ".xml") {
    const tag = localName(parseXml(file.bytes)).toLowerCase();
    return (
      ({ restingecg: "muse_xml", restingecgdata: "philips_xml" } as Record<string, string>)[tag] ??
      `unknown xml <${tag}>`
    );
  }
  const magic = String.fromCharCode(...file.bytes.subarray(128, 132));
  return magic === "DICM" ? "dicom" : "unknown";
}

/** Any supported file to an Ecg in mV with canonical lead names. */
export function readEcg(record: EcgRecord, options: ReadOptions = {}): Ecg {
  const { primary, files } = record;
  const fmt = sniff(primary, files);
  let ecg: Ecg;
  if (fmt === "wfdb") {
    const base = suffix(primary.name) ? stem(primary.name) : primary.name;
    const header = files.find((f) => f.name === `${base}.hea`);
    if (!header) throw new UnreadableEcg(`${base}.hea not selected; select the WFDB .hea and .dat files together`);
    ecg = readWfdb(header, files);
  } else if (fmt === "csv") {
    ecg = readCsv(primary, options.fs ?? null, options.units ?? "mV");
  } else if (fmt === "json") {
    ecg = readJson(primary);
  } else if (fmt === "edf") {
    ecg = readEdf(primary.bytes);
  } else if (fmt === "dicom") {
    ecg = readDicom(primary.bytes);
  } else if (fmt === "muse_xml") {
    ecg = readMuseXml(parseXml(primary.bytes));
  } else if (fmt === "philips_xml") {
    ecg = readPhilipsXml(parseXml(primary.bytes));
  } else {
    throw new UnreadableEcg(`unsupported file: ${primary.name} (${fmt})`);
  }
  return completeLimbLeads(ecg);
}
