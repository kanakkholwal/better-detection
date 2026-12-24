"""Score 12-lead ECG files for MI on CPU, without torch; prints one ecgmi.v1 JSON object per file.

python -m ecgmi.deploy.predict FILE [FILE ...] [--model M.onnx] [--fs 500 --units uV for CSV]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from math import gcd
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
FS = 100
SAMPLES = 1000
MV_PER_UNIT = {"mv": 1.0, "uv": 1e-3, "µv": 1e-3, "v": 1e3}
MIN_LEAD_STD_MV = 1e-3

# Decision (product): E03 (multilabel). Ties E01-E04 on AUC, best calibrated, and the only one that also
# gives infarct location and a differential. Copy of experiments/E03_multilabel_inception/model.onnx.
DEFAULT_MODEL = Path(__file__).resolve().parent / "model.onnx"
SCHEMA = "ecgmi.v1"
DISCLAIMER = (
    "Research use only, not a diagnosis. Trained on PTB-XL (one German centre, 1989-1996); "
    "MI labels include old infarcts, so a flag does not mean acute MI."
)
REGION_LABELS = ("anterior", "inferior", "lateral", "posterior")


class UnusableECG(ValueError):
    """The recording cannot be scored; not the same as a negative result."""


def prepare(signal: np.ndarray, fs: float, leads: list[str], units: list[str]) -> np.ndarray:
    """(T, channels) in any order, unit and rate -> (12, 1000) float32 mV at 100 Hz."""
    signal = np.asarray(signal, dtype=np.float64)
    index = {name.strip().upper(): i for i, name in enumerate(leads)}
    missing = [lead for lead in LEADS if lead not in index]
    if missing:
        raise UnusableECG(f"missing leads: {', '.join(missing)}")

    order = [index[lead] for lead in LEADS]
    try:
        scale = np.array([MV_PER_UNIT[units[i].strip().lower()] for i in order])
    except KeyError as e:
        raise UnusableECG(f"unknown unit: {e.args[0]}") from None
    if fs != int(fs) or fs < FS:
        raise UnusableECG(f"sampling rate must be a whole number >= {FS} Hz, got {fs}")

    fs = int(fs)
    needed = SAMPLES * fs // FS
    if signal.shape[0] < needed:
        raise UnusableECG(f"need 10 s, got {signal.shape[0] / fs:.1f} s")
    x = signal[:needed, order] * scale
    if not np.isfinite(x).all():
        raise UnusableECG("signal contains NaN or Inf")
    flat = [lead for lead, s in zip(LEADS, x.std(axis=0), strict=True) if s < MIN_LEAD_STD_MV]
    if flat:
        raise UnusableECG(f"flat leads: {', '.join(flat)}")

    if fs != FS:
        g = gcd(FS, fs)
        # Default zero padding rings at both ends when a lead has a DC offset.
        x = resample_poly(x, FS // g, fs // g, axis=0, padtype="line")
    return x[:SAMPLES].T.astype(np.float32)


def quality_warnings(x: np.ndarray, raw: np.ndarray) -> list[str]:
    """Non-fatal problems. x: prepared (12, 1000) mV; raw: (T, 12) mV at the input rate, LEADS order."""
    warnings = []
    p2p = np.median(np.ptp(x, axis=1))
    if p2p > 8:
        warnings.append(f"amplitudes look too large (median {p2p:.1f} mV peak-to-peak): check units")
    elif p2p < 0.15:
        warnings.append(f"amplitudes look too small (median {p2p:.2f} mV peak-to-peak): check units")
    at_rail = np.mean((raw == raw.max(axis=0)) | (raw == raw.min(axis=0)), axis=0)
    clipped = [lead for lead, f in zip(LEADS, at_rail, strict=True) if f > 0.02]
    if clipped:
        warnings.append(f"signal looks clipped in: {', '.join(clipped)}")
    centred = x - np.median(x, axis=1, keepdims=True)
    dominant = np.sign(centred[np.arange(12), np.abs(centred).argmax(axis=1)])
    # Classic LA/RA sign; misses swaps when aVL is negative (vertical axis), since swapped aVR = aVL.
    if dominant[LEADS.index("I")] < 0 and dominant[LEADS.index("AVR")] > 0:
        warnings.append("lead I inverted with upright aVR: possible arm electrode swap or dextrocardia")
    return warnings


class MIDetector:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL, threads: int = 1):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.path = Path(model_path)
        self._session = ort.InferenceSession(str(self.path), opts, providers=["CPUExecutionProvider"])
        meta = self._session.get_modelmeta().custom_metadata_map
        self.task: str = meta["task"]
        self.thresholds: dict[str, float] = json.loads(meta["thresholds"])
        self.labels: list[str] = json.loads(meta.get("labels", '["MI"]'))
        self.model_id: str = meta.get("model_id", self.path.stem)
        self.calibrated = "calibration" in meta
        self.val_prevalence = float(meta["val_prevalence"]) if "val_prevalence" in meta else None
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def _run(self, output: str, x: np.ndarray, batch_size: int) -> np.ndarray:
        return np.concatenate(
            [self._session.run([output], {"ecg_mv": x[i : i + batch_size]})[0] for i in range(0, len(x), batch_size)]
        )

    def probabilities(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """P(MI) for x: (N, 12, 1000) float32 mV at 100 Hz."""
        return self._run("probability", x, batch_size)

    def label_probabilities(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """(N, len(labels)); column 0 is P(MI). Binary models have only that column."""
        if len(self.labels) == 1:
            return self.probabilities(x, batch_size)[:, None]
        return self._run("label_probabilities", x, batch_size)

    def tier(self, p: float, operating_point: str = "screen") -> str:
        """likely >= rule_in (95% val specificity) > possible >= operating point > unlikely."""
        rule_in = self.thresholds.get("rule_in", self.thresholds["balanced"])
        return "likely" if p >= rule_in else "possible" if p >= self.thresholds[operating_point] else "unlikely"

    def model_info(self) -> dict:
        return {
            "id": self.model_id,
            "task": self.task,
            "sha256": self.sha256,
            "calibrated": self.calibrated,
            "val_prevalence": self.val_prevalence,
        }

    def analyze(self, ecg, operating_point: str = "screen", prevalence: float | None = None) -> dict:
        """ecgmi.v1 result for one readers.Ecg; unusable signals give quality.usable=false and mi=null."""
        result = {
            "schema": SCHEMA,
            "input": {
                "format": ecg.source,
                "fs": ecg.fs,
                "duration_s": round(len(ecg.signal) / ecg.fs, 2),
                "leads": ecg.leads,
                "notes": list(ecg.notes),
            },
            "quality": {"usable": False, "errors": [], "warnings": []},
            "mi": None,
            "location": None,
            "differential": None,
            "model": self.model_info(),
            "disclaimer": DISCLAIMER,
        }
        units = ["mV"] * len(ecg.leads)
        try:
            x = prepare(ecg.signal, ecg.fs, ecg.leads, units)
        except UnusableECG as e:
            result["quality"]["errors"].append(str(e))
            return result
        if len(ecg.signal) > SAMPLES * ecg.fs / FS:
            result["input"]["notes"].append("only the first 10 s were scored")
        index = {name: i for i, name in enumerate(ecg.leads)}
        raw = ecg.signal[: int(SAMPLES * ecg.fs / FS), [index[lead] for lead in LEADS]]
        result["quality"] = {"usable": True, "errors": [], "warnings": quality_warnings(x, raw)}

        p = self.label_probabilities(x[None])[0]
        mi = float(p[0])
        result["mi"] = {
            "probability": round(mi, 4),
            "tier": self.tier(mi, operating_point),
            "flagged": bool(mi >= self.thresholds[operating_point]),
            "operating_point": operating_point,
            "thresholds": {k: round(v, 4) for k, v in self.thresholds.items()},
        }
        if prevalence is not None and self.val_prevalence:
            k = (prevalence / (1 - prevalence)) / (self.val_prevalence / (1 - self.val_prevalence))
            odds = mi / max(1 - mi, 1e-9) * k
            result["mi"]["probability_at_prevalence"] = {
                "prevalence": prevalence,
                "probability": round(odds / (1 + odds), 4),
            }
        named = {name: round(float(v), 4) for name, v in zip(self.labels, p, strict=True)}
        if any(r in named for r in REGION_LABELS):
            result["location"] = {r: named[r] for r in REGION_LABELS if r in named}
        other = {k: v for k, v in named.items() if k != "MI" and k not in REGION_LABELS}
        result["differential"] = other or None
        return result

    def analyze_file(self, path: str | Path, fs: float | None = None, units: str = "mV", **kw) -> dict:
        from .readers import UnreadableECG, read_ecg

        try:
            ecg = read_ecg(path, fs=fs, units=units)
        except (UnreadableECG, OSError, ValueError) as e:
            return {
                "schema": SCHEMA,
                "input": {"file": str(path)},
                "quality": {"usable": False, "errors": [f"unreadable: {e}"], "warnings": []},
                "mi": None,
                "location": None,
                "differential": None,
                "model": self.model_info(),
                "disclaimer": DISCLAIMER,
            }
        result = self.analyze(ecg, **kw)
        result["input"] = {"file": str(path), **result["input"]}
        return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", help="WFDB (.hea or no extension), CSV, JSON, EDF, DICOM, MUSE/Philips XML")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--operating-point", default="screen", choices=("screen", "balanced"))
    ap.add_argument("--prevalence", type=float, help="also report P(MI) re-weighted to this prior")
    ap.add_argument("--fs", type=float, help="CSV without a time column: sampling rate in Hz")
    ap.add_argument("--units", default="mV", help="CSV only: mV, uV or V")
    args = ap.parse_args()

    detector = MIDetector(args.model)
    failed = False
    for path in args.files:
        result = detector.analyze_file(
            path, fs=args.fs, units=args.units, operating_point=args.operating_point, prevalence=args.prevalence
        )
        failed |= not result["quality"]["usable"]
        print(json.dumps(result))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
