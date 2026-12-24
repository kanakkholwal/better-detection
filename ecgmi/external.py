"""Score models on PhysioNet Challenge 2021 sets none of them trained on, with thresholds fixed on PTB-XL.

python -m ecgmi.external DATA_DIR MODEL [MODEL ...] [--datasets ptb cpsc_2018_extra ningbo]
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np

from .deploy.predict import LEADS, MIDetector, UnusableECG, prepare
from .deploy.readers import UnreadableECG, read_ecg
from .evaluate import _auc, auc_ci, calibration, flag_table, matched_thresholds, model_path

DATASETS = ("ptb", "cpsc_2018_extra", "ningbo")
# SNOMED CT codes from the challenge's dx_mapping tables. MI matches PTB-XL's MI superclass: any infarct, old or new.
MI = {"164865005", "57054005", "54329005", "164867002"}
NORMAL = {"426783006"}
GROUPS = {
    "ST/T change, no MI": {
        "429622005",
        "164931005",
        "164934002",
        "59931005",
        "164930006",
        "164861001",
        "426434006",
        "425419005",
        "425623009",
        "413444003",
        "413844008",
    },
    "conduction, no MI": {
        "164909002",
        "733534002",
        "251120003",
        "59118001",
        "713427006",
        "713426002",
        "445118002",
        "445211001",
        "6374002",
    },
    "hypertrophy, no MI": {"164873001", "89792004", "266249003"},
    "AF, no MI": {"164889003", "195080001", "426749004", "282825002", "314208002"},
    "paced, no MI": {"10370003", "251268003", "251266004"},
    "Q wave abnormal, no MI": {"164917005"},
}


def read_dx(hea: Path) -> set[str]:
    for line in hea.read_text(encoding="utf-8", errors="replace").splitlines():
        # Earlier challenge releases (e.g. the Kaggle Ningbo mirror) write "#Dx:" without the space.
        key, _, value = line.lstrip("#").strip().partition(":")
        if line.startswith("#") and key.strip() == "Dx":
            return {c.strip() for c in value.split(",") if c.strip()}
    return set()


def load(root: Path, dataset: str) -> tuple[np.ndarray, list[set[str]], Counter]:
    """First 10 s of every usable record as (N, 12, 1000) mV; refused records are counted, not scored."""
    cache = Path(os.environ.get("ECGMI_CACHE", root / "cache")) / f"{dataset}.npz"
    heas = sorted((root / dataset).rglob("*.hea"))
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if int(z["n_headers"]) == len(heas):
            dx = [set(s.split(",")) - {""} for s in z["dx"]]
            return z["x"], dx, Counter(dict(zip(z["reasons"], z["counts"], strict=True)))
    xs, dx, refused = [], [], Counter()
    for i, hea in enumerate(heas):
        try:
            ecg = read_ecg(hea)
            xs.append(prepare(ecg.signal, ecg.fs, ecg.leads, ["mV"] * len(ecg.leads)))
            dx.append(read_dx(hea))
        except (UnreadableECG, UnusableECG, OSError, ValueError) as e:
            refused[str(e).split(":")[0]] += 1
        if (i + 1) % 2000 == 0:
            print(f"[external] {dataset}: read {i + 1}/{len(heas)}", flush=True)
    x = np.stack(xs) if xs else np.zeros((0, len(LEADS), 1000), np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache,
        x=x,
        dx=np.array([",".join(sorted(d)) for d in dx]),
        n_headers=len(heas),
        reasons=np.array(list(refused) or [""]),
        counts=np.array(list(refused.values()) or [0]),
    )
    return x, dx, refused


def groups(dx: list[set[str]]) -> dict[str, np.ndarray]:
    mi = np.array([bool(d & MI) for d in dx])
    out = {
        "MI (sensitivity)": mi,
        "all non-MI (FPR)": ~mi,
        "normal sinus only (FPR)": np.array([d == NORMAL for d in dx]),
    }
    for name, codes in GROUPS.items():
        out[name + " (FPR)"] = np.array([bool(d & codes) for d in dx]) & ~mi
    return out


def report(detector: MIDetector, x: np.ndarray, dx: list[set[str]], seed: int = 0) -> str:
    p = detector.probabilities(x)
    g = groups(dx)
    mi = g["MI (sensitivity)"]
    rng = np.random.default_rng(seed)
    samples = [rng.integers(0, len(p), len(p)) for _ in range(2000)]
    auc, lo, hi = auc_ci(mi, p, samples)
    brier, ece = calibration(mi.astype(float), p)
    vs_normal = mi | g["normal sinus only (FPR)"]
    return (
        "\n".join(
            [
                f"  AUC MI vs all non-MI, record bootstrap 95% CI: {auc:.4f} [{lo:.4f}, {hi:.4f}]",
                f"  AUC MI vs normal sinus only: {_auc(mi[vs_normal], p[vs_normal]):.4f}",
                f"  calibration at this set's prevalence ({mi.mean():.3f}): Brier {brier:.4f}, ECE {ece:.4f}",
                "  thresholds fixed on PTB-XL validation (the real-world test):",
                flag_table(p, g, detector.thresholds).round(3).to_string(),
                "  thresholds set on this set for matched sensitivity (comparison only):",
                flag_table(p, g, matched_thresholds(p, mi)).round(3).to_string(),
            ]
        )
        + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data_dir", type=Path, help="folder written by scripts/download_external.py")
    ap.add_argument("models", nargs="+", help="experiment folders or .onnx files")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    args = ap.parse_args()
    for dataset in args.datasets:
        x, dx, refused = load(args.data_dir, dataset)
        n_mi = sum(bool(d & MI) for d in dx)
        print(f"\n=== {dataset}: {len(x)} scored, {n_mi} MI; refused {sum(refused.values())} {dict(refused)}")
        for arg in args.models:
            print(f"\n{arg}")
            print(report(MIDetector(model_path(arg)), x, dx), end="")


if __name__ == "__main__":
    main()
