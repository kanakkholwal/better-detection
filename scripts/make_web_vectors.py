"""Write web/test/vectors: resample_poly cases, prepared (12, 1000) arrays and expected ecgmi.v1 results.

python scripts/make_web_vectors.py    (rerun after changing ecgmi/deploy, then review the diff)
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
from math import gcd
from pathlib import Path

import numpy as np
import pyedflib.highlevel as edf
import wfdb
from pydicom.data import get_testdata_file
from scipy.signal import resample_poly

from ecgmi.deploy.predict import LEADS, MIDetector, UnusableECG, prepare
from ecgmi.deploy.readers import UnreadableECG, read_ecg

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "web" / "test" / "vectors"
FILES = OUT / "files"
NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def rel(path: Path) -> str:
    return path.resolve().relative_to(REPO).as_posix()


def write_resample_cases() -> list[dict]:
    rng = np.random.default_rng(7)
    cases = []
    for fs in (500, 1000, 250, 360, 128):
        n = 10 * fs
        t = np.arange(n) / fs
        x = np.column_stack(
            [
                0.8 + 0.3 * t + np.sin(2 * np.pi * 1.2 * t),
                -1.5 + np.sin(2 * np.pi * 17.0 * t) + 0.05 * rng.standard_normal(n),
                np.where((t % 0.8) < 0.04, 1.2, 0.0) - 0.2 * t,
            ]
        )
        g = gcd(100, fs)
        y = resample_poly(x, 100 // g, fs // g, axis=0, padtype="line")
        stem = OUT / "resample" / f"fs{fs}"
        stem.parent.mkdir(parents=True, exist_ok=True)
        x.astype("<f8").tofile(f"{stem}.in.f64")
        y.astype("<f8").tofile(f"{stem}.out.f64")
        cases.append(
            {
                "fs": fs,
                "up": 100 // g,
                "down": fs // g,
                "n_in": n,
                "n_out": len(y),
                "channels": x.shape[1],
                "input": rel(Path(f"{stem}.in.f64")),
                "output": rel(Path(f"{stem}.out.f64")),
            }
        )
    return cases


def resample_to(sig: np.ndarray, fs: int) -> np.ndarray:
    g = gcd(500, fs)
    return resample_poly(sig, fs // g, 500 // g, axis=0, padtype="line")


def write_json(name: str, fs: float, units: str, leads: dict[str, np.ndarray]) -> Path:
    path = FILES / f"{name}.json"
    doc = {"fs": fs, "units": units, "leads": {k: np.round(v, 3).tolist() for k, v in leads.items()}}
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def write_csv(name: str, header: list[str], rows: np.ndarray, fmt: str) -> Path:
    path = FILES / f"{name}.csv"
    lines = [",".join(header)] + [",".join(fmt % v for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_muse(name: str, sig: np.ndarray, fs: int) -> Path:
    """8 stored leads (limb leads III, aVR, aVL, aVF derived), decimal comma scale, a median beat first."""
    per_bit = 4.88

    def lead_xml(label: str, column: np.ndarray) -> str:
        data = base64.b64encode(np.round(column * 1000 / per_bit).astype("<i2").tobytes()).decode()
        wrapped = "\n".join(data[i : i + 76] for i in range(0, len(data), 76))
        return (
            f"<LeadData><LeadID>{label}</LeadID><LeadAmplitudeUnitsPerBit>4,88</LeadAmplitudeUnitsPerBit>"
            f"<LeadAmplitudeUnits>MICROVOLTS</LeadAmplitudeUnits><WaveFormData>\n{wrapped}\n</WaveFormData></LeadData>"
        )

    keep = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    rhythm = "".join(lead_xml(k, sig[:, NAMES.index(k)]) for k in keep)
    median = "".join(lead_xml(k, sig[:600, NAMES.index(k)]) for k in keep)
    xml = (
        '<?xml version="1.0" encoding="ISO-8859-1"?>\n<!DOCTYPE RestingECG SYSTEM "restecg.dtd">\n<RestingECG>'
        f"<Waveform><WaveformType>Median</WaveformType><SampleBase>{fs}</SampleBase>{median}</Waveform>"
        f"<Waveform><WaveformType>Rhythm</WaveformType><SampleBase>{fs}</SampleBase>{rhythm}</Waveform>"
        "</RestingECG>\n"
    )
    path = FILES / f"{name}.xml"
    path.write_bytes(xml.encode("latin-1"))
    return path


def write_edf(name: str, sig: np.ndarray, fs: int) -> Path:
    path = FILES / f"{name}.edf"
    headers = [edf.make_signal_header(k, "uV", fs, -10000.0, 10000.0) for k in NAMES]
    edf.write_edf(str(path), [sig[:, i] * 1000 for i in range(sig.shape[1])], headers)
    return path


def by_name(sig: np.ndarray) -> dict[str, np.ndarray]:
    return {k: sig[:, i] for i, k in enumerate(NAMES)}


def synthetic_cases() -> list[dict]:
    """(name, files, read options) for files written from a real PTB-XL record."""
    FILES.mkdir(parents=True, exist_ok=True)
    sig, _ = wfdb.rdsamp(str(REPO / "tests" / "fixtures" / "ptbxl" / "00009_hr"))
    lower = [n.lower() for n in NAMES]
    longer = np.vstack([sig, sig[:1000]])
    wfdb.wrsamp(
        "synth_212",
        500,
        ["mV"] * 12,
        lower,
        p_signal=longer,
        fmt=["212"] * 12,
        adc_gain=[200.0] * 12,
        baseline=[0] * 12,
        write_dir=str(FILES),
    )
    sig360 = resample_to(sig, 360)
    wfdb.wrsamp(
        "synth_360_uv",
        360,
        ["uV"] * 12,
        NAMES,
        p_signal=sig360 * 1000,
        fmt=["16"] * 12,
        adc_gain=[1.0] * 12,
        baseline=[0] * 12,
        write_dir=str(FILES),
    )
    half = sig[::2]
    t = np.arange(len(half)) / 250
    csv_time = write_csv("synth_250_time_uv", ["time", *NAMES], np.column_stack([t, half * 1000]), "%.4f")
    csv_dii = write_csv("synth_500_names", ["DI", "DII", "Lead III", *NAMES[3:]], sig, "%.4f")
    sig128 = resample_to(sig, 128)
    mdc = {f"MDC_ECG_LEAD_{k}": sig128[:, i] * 1000 for i, k in enumerate(NAMES)}
    clipped = sig128.copy()
    clipped[:, 1] = np.minimum(clipped[:, 1], 0.4 * clipped[:, 1].max())
    swapped = sig128.copy()
    swapped[:, [0, 3]] *= -1
    flat = sig128.copy()
    flat[:, NAMES.index("V3")] = 0.25
    files = {
        "synth_212": [FILES / "synth_212.hea", FILES / "synth_212.dat"],
        "synth_360_uv": [FILES / "synth_360_uv.hea", FILES / "synth_360_uv.dat"],
        "synth_250_time_uv": [csv_time],
        "synth_500_names": [csv_dii],
        "synth_128_mdc": [write_json("synth_128_mdc", 128, "uV", mdc)],
        "synth_muse_8lead": [write_muse("synth_muse_8lead", sig, 500)],
        "synth_edf": [write_edf("synth_edf", sig, 500)],
        "warn_clipped": [write_json("warn_clipped", 128, "mV", by_name(clipped))],
        "warn_units": [write_json("warn_units", 128, "mV", by_name(sig128 * 1000))],
        "warn_lead_i_inverted": [write_json("warn_lead_i_inverted", 128, "mV", by_name(swapped))],
        "err_flat": [write_json("err_flat", 128, "mV", by_name(flat))],
        "err_short": [write_json("err_short", 128, "mV", by_name(sig128[:640]))],
        "err_rate": [write_json("err_rate", 50, "mV", by_name(sig128[:500]))],
        "err_units": [write_json("err_units", 128, "mm", by_name(sig128[:4]))],
        "err_missing": [write_json("err_missing", 128, "mV", {k: sig128[:, i] for i, k in enumerate(NAMES[:11])})],
    }
    opts = {"synth_250_time_uv": {"units": "uV"}, "synth_500_names": {"fs": 500}}
    return [{"name": k, "files": v, "read": opts.get(k, {})} for k, v in files.items()]


def fixture_cases() -> list[dict]:
    tests = REPO / "tests"
    cases = [
        {"name": p.stem, "files": [p, p.with_suffix(".dat")], "read": {}, "golden": tests / "golden" / f"{p.stem}.json"}
        for p in sorted((tests / "fixtures" / "ptbxl").glob("*.hea"))
    ]
    cases += [
        {"name": p.stem, "files": [p], "read": {}, "golden": tests / "golden" / f"{p.stem}.json"}
        for p in sorted((tests / "fixtures" / "philips").glob("*.xml"))
    ]
    FILES.mkdir(parents=True, exist_ok=True)
    dcm = FILES / "waveform_ecg.dcm"
    shutil.copyfile(get_testdata_file("waveform_ecg.dcm"), dcm)
    golden = tests / "golden" / "dicom_waveform_ecg.json"
    cases.append({"name": "dicom_waveform_ecg", "files": [dcm], "read": {}, "golden": golden})
    reweighted = {"operating_point": "balanced", "prevalence": 0.05}
    cases.append({"name": "00271_hr_balanced", "files": cases[1]["files"], "read": {}, "run": reweighted})
    return cases


def write_prepared(name: str, path: Path, read: dict) -> str | None:
    try:
        ecg = read_ecg(path, fs=read.get("fs"), units=read.get("units", "mV"))
        x = prepare(ecg.signal, ecg.fs, ecg.leads, ["mV"] * len(ecg.leads))
    except (UnreadableECG, UnusableECG):
        return None
    out = OUT / "prepared" / f"{name}.f32"
    out.parent.mkdir(parents=True, exist_ok=True)
    x.astype("<f4").tofile(out)
    assert x.shape == (len(LEADS), 1000)
    return rel(out)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    detector = MIDetector()
    cases = []
    for case in fixture_cases() + synthetic_cases():
        name, read, files = case["name"], case["read"], case["files"]
        run = case.get("run") or ({"prevalence": 0.3} if name == "synth_212" else {})
        if "golden" in case:
            expected = rel(case["golden"])
        else:
            result = detector.analyze_file(files[0], fs=read.get("fs"), units=read.get("units", "mV"), **run)
            result["input"].pop("file")
            out = OUT / "expected" / f"{name}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            expected = rel(out)
        cases.append(
            {
                "name": name,
                "files": [rel(p) for p in files],
                "read": read,
                "run": run,
                "expected": expected,
                "prepared": write_prepared(name, files[0], read),
            }
        )
        print(name)
    index = {"resample": write_resample_cases(), "cases": cases}
    (OUT / "vectors.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
