from __future__ import annotations

import base64
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MV_PER_UNIT = {"mv": 1.0, "millivolts": 1.0, "uv": 1e-3, "µv": 1e-3, "microvolts": 1e-3, "v": 1e3, "volts": 1e3}
FORMATS = ("wfdb", "csv", "json", "edf", "dicom", "muse_xml", "philips_xml")


class UnreadableECG(ValueError):
    """The file could not be parsed as an ECG; not the same as a negative result."""


@dataclass
class Ecg:
    signal: np.ndarray  # (samples, leads) in mV
    fs: float
    leads: list[str]
    source: str
    notes: list[str] = field(default_factory=list)


def canonical_lead(name: str) -> str:
    """'Lead I (Einthoven)', 'MDC_ECG_LEAD_aVR', 'v1', 'DI' -> I, AVR, V1, I."""
    n = re.sub(r"\(.*?\)", "", str(name)).strip().upper()
    n = re.sub(r"^(MDC_ECG_LEAD_|LEAD[ _]?)", "", n).strip()
    return {"DI": "I", "DII": "II", "DIII": "III"}.get(n, n)


def to_mv(unit: str) -> float:
    try:
        return MV_PER_UNIT[unit.strip().lower()]
    except KeyError:
        raise UnreadableECG(f"unknown unit: {unit}") from None


def complete_limb_leads(ecg: Ecg) -> Ecg:
    """Derive III, aVR, aVL, aVF from I and II when missing; many carts store only 8 leads."""
    idx = {name: i for i, name in enumerate(ecg.leads)}
    if not {"I", "II"} <= idx.keys():
        return ecg
    i, ii = ecg.signal[:, idx["I"]], ecg.signal[:, idx["II"]]
    derived = {"III": ii - i, "AVR": -(i + ii) / 2, "AVL": i - ii / 2, "AVF": ii - i / 2}
    missing = [name for name in derived if name not in idx]
    if missing:
        ecg.signal = np.column_stack([ecg.signal, *(derived[m] for m in missing)])
        ecg.leads = [*ecg.leads, *missing]
        ecg.notes.append(f"derived from I and II: {', '.join(missing)}")
    return ecg


def read_wfdb(path: Path) -> Ecg:
    import wfdb

    signal, meta = wfdb.rdsamp(str(path.with_suffix("") if path.suffix in (".hea", ".dat") else path))
    scale = np.array([to_mv(u) for u in meta["units"]])
    return Ecg(signal * scale, float(meta["fs"]), [canonical_lead(n) for n in meta["sig_name"]], "wfdb")


def read_csv(path: Path, fs: float | None = None, units: str = "mV") -> Ecg:
    """Header row of lead names; an optional first `time` column (seconds) gives the rate, else pass fs."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f, delimiter="\t" if path.suffix == ".tsv" else ","))
    header, body = rows[0], np.array(rows[1:], dtype=np.float64)
    if header[0].strip().lower() in ("time", "t", "time_s", "seconds"):
        fs = fs or float(np.round(1.0 / np.median(np.diff(body[:, 0]))))
        header, body = header[1:], body[:, 1:]
    if fs is None:
        raise UnreadableECG("CSV has no time column; pass the sampling rate")
    return Ecg(body * to_mv(units), float(fs), [canonical_lead(h) for h in header], "csv")


def read_json(path: Path) -> Ecg:
    """{"fs": 500, "units": "uV", "leads": {"I": [...], "II": [...], ...}}"""
    doc = json.loads(path.read_text(encoding="utf-8"))
    try:
        leads = doc["leads"]
        signal = np.column_stack([np.asarray(v, dtype=np.float64) for v in leads.values()])
        names = [canonical_lead(k) for k in leads]
        return Ecg(signal * to_mv(doc.get("units", "mV")), float(doc["fs"]), names, "json")
    except (KeyError, ValueError, TypeError) as e:
        raise UnreadableECG(f"JSON must have fs and equal-length leads: {e}") from None


def read_edf(path: Path) -> Ecg:
    import pyedflib

    with pyedflib.EdfReader(str(path)) as f:
        chans = [i for i in range(f.signals_in_file) if "annotation" not in f.getLabel(i).lower()]
        rates = {f.getSampleFrequency(i) for i in chans}
        if len(rates) != 1:
            raise UnreadableECG(f"leads sampled at different rates: {sorted(rates)}")
        signal = np.column_stack([f.readSignal(i) * to_mv(f.getPhysicalDimension(i)) for i in chans])
        return Ecg(signal, float(rates.pop()), [canonical_lead(f.getLabel(i)) for i in chans], "edf")


def read_dicom(path: Path) -> Ecg:
    import pydicom

    ds = pydicom.dcmread(str(path))
    groups = list(ds.get("WaveformSequence", []))
    if not groups:
        raise UnreadableECG("DICOM file has no waveform")
    labels = [str(g.get("MultiplexGroupLabel", "")).upper() for g in groups]
    # Decision (code): the rhythm strip, not the median beat; else the longest group.
    i = labels.index("RHYTHM") if "RHYTHM" in labels else int(np.argmax([g.NumberOfWaveformSamples for g in groups]))
    chans = groups[i].ChannelDefinitionSequence
    scale = np.array([to_mv(c.ChannelSensitivityUnitsSequence[0].CodeValue) for c in chans])
    names = [canonical_lead(c.ChannelSourceSequence[0].CodeMeaning) for c in chans]
    return Ecg(ds.waveform_array(i) * scale, float(groups[i].SamplingFrequency), names, "dicom")


def _xml_root(path: Path):
    from defusedxml import ElementTree

    return ElementTree.parse(str(path)).getroot()


def read_muse_xml(path: Path) -> Ecg:
    root = _xml_root(path)
    waves = root.findall("Waveform")
    rhythm = [w for w in waves if (w.findtext("WaveformType") or "").strip().lower() == "rhythm"]
    if not rhythm:
        raise UnreadableECG("MUSE XML has no rhythm waveform")
    wave = rhythm[0]
    names, columns = [], []
    for lead in wave.findall("LeadData"):
        # Some exports write the scale with a decimal comma ("4,88").
        per_bit = float(lead.findtext("LeadAmplitudeUnitsPerBit", "1").replace(",", "."))
        raw = np.frombuffer(base64.b64decode("".join(lead.findtext("WaveFormData", "").split())), dtype="<i2")
        columns.append(raw * per_bit * to_mv(lead.findtext("LeadAmplitudeUnits", "MICROVOLTS")))
        names.append(canonical_lead(lead.findtext("LeadID", "")))
    if len({len(c) for c in columns}) != 1:
        raise UnreadableECG("MUSE leads have different lengths")
    return Ecg(np.column_stack(columns), float(wave.findtext("SampleBase")), names, "muse_xml")


def read_philips_xml(path: Path) -> Ecg:
    import sierraecg

    root = _xml_root(path)
    res = next((e.text for e in root.iter() if e.tag.split("}")[-1] in ("signalresolution", "resolution")), None)
    if res is None:
        raise UnreadableECG("Philips XML has no signal resolution")
    leads = sierraecg.read_file(str(path)).leads
    n = min(len(lead.samples) for lead in leads)
    # Philips resolution is in microvolts per unit (5 in every sample file seen).
    signal = np.column_stack([lead.samples[:n].astype(np.float64) for lead in leads]) * float(res) * 1e-3
    return Ecg(signal, float(leads[0].sampling_freq), [canonical_lead(lead.label) for lead in leads], "philips_xml")


def sniff(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".hea", ".dat") or (not suffix and path.with_suffix(".hea").exists()):
        return "wfdb"
    if suffix in (".csv", ".tsv", ".txt"):
        return "csv"
    if suffix in (".edf", ".bdf"):
        return "edf"
    if suffix == ".json":
        return "json"
    if suffix == ".xml":
        tag = _xml_root(path).tag.split("}")[-1].lower()
        return {"restingecg": "muse_xml", "restingecgdata": "philips_xml"}.get(tag, f"unknown xml <{tag}>")
    with path.open("rb") as f:
        if f.read(132)[128:] == b"DICM":
            return "dicom"
    return "unknown"


def read_ecg(path: str | Path, fs: float | None = None, units: str = "mV") -> Ecg:
    """Any supported file -> Ecg in mV with canonical lead names. fs/units apply to CSV only."""
    path = Path(path)
    fmt = sniff(path)
    readers = {
        "wfdb": read_wfdb,
        "json": read_json,
        "edf": read_edf,
        "dicom": read_dicom,
        "muse_xml": read_muse_xml,
        "philips_xml": read_philips_xml,
    }
    if fmt == "csv":
        ecg = read_csv(path, fs, units)
    elif fmt in readers:
        ecg = readers[fmt](path)
    else:
        raise UnreadableECG(f"unsupported file: {path.name} ({fmt})")
    return complete_limb_leads(ecg)
