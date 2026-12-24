"""Compare models on fold-10 patients none of them trained on (E00's training patients excluded).

python -m ecgmi.evaluate experiments/E00_mi_vs_norm_prod experiments/E01_... [--data-root DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data.ptbxl import REGIONS, SUPERCLASSES, label_matrix, load_labels, load_signals, locate_ptbxl
from .data.splits import TEST_FOLD, unseen_by_prod
from .deploy.predict import MIDetector

MATCHED_SENSITIVITY = (0.90, 0.95)
BOOTSTRAP = 2000


def subgroups(df: pd.DataFrame) -> dict[str, np.ndarray]:
    mi = df["MI"].to_numpy()
    groups = {"MI (sensitivity)": mi, "all non-MI (FPR)": ~mi}
    for name in SUPERCLASSES[1:]:
        groups[f"{name}, no MI (FPR)"] = df[name].to_numpy() & ~mi
    stage = df["infarction_stadium1"].fillna("not recorded")
    for s in sorted(stage[mi].unique()):
        groups[f"MI {s} (sensitivity)"] = mi & (stage == s).to_numpy()
    return groups


def flag_table(p: np.ndarray, groups: dict[str, np.ndarray], thresholds: dict[str, float]) -> pd.DataFrame:
    """Flag rate per subgroup: sensitivity on MI rows, false-positive rate on the rest."""
    rows = {
        name: {"n": int(mask.sum())}
        | {f"flagged@{op}": (p[mask] >= t).mean() if mask.any() else np.nan for op, t in thresholds.items()}
        for name, mask in groups.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def matched_thresholds(p: np.ndarray, mi: np.ndarray) -> dict[str, float]:
    """Thresholds hitting each sensitivity on these rows. Chosen on test: for comparing models only."""
    return {f"sens{t:.2f}": float(np.quantile(p[mi], 1 - t)) for t in MATCHED_SENSITIVITY}


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def label_table(P: np.ndarray, df: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Per-label AUC; for regions also AUC among MI records, i.e. localisation once MI is known."""
    Y = label_matrix(df, labels)
    mi = Y[:, 0] == 1
    rows = {
        n: {
            "n_pos": int(Y[:, j].sum()),
            "AUC vs all": _auc(Y[:, j], P[:, j]),
            "AUC within MI": _auc(Y[mi, j], P[mi, j]) if n in REGIONS else np.nan,
        }
        for j, n in enumerate(labels)
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float, float]:
    """Brier score and expected calibration error over equal-width bins."""
    which = np.minimum((p * bins).astype(int), bins - 1)
    ece = sum(
        abs(y[which == b].mean() - p[which == b].mean()) * (which == b).mean()
        for b in range(bins)
        if (which == b).any()
    )
    return float(np.mean((p - y) ** 2)), float(ece)


def patient_bootstrap(df: pd.DataFrame, seed: int = 0) -> list[np.ndarray]:
    """Row indices of BOOTSTRAP resamples drawn by patient, since one patient can have several ECGs."""
    pids = df["patient_id"].to_numpy()
    unique, inverse = np.unique(pids, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))]) for _ in range(BOOTSTRAP)]


def auc_ci(mi: np.ndarray, p: np.ndarray, samples: list[np.ndarray]) -> tuple[float, float, float]:
    boot = [_auc(mi[s], p[s]) for s in samples]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return _auc(mi, p), float(lo), float(hi)


def format_report(detector: MIDetector, df: pd.DataFrame, X: np.ndarray) -> str:
    P = detector.label_probabilities(X)
    p, mi = P[:, 0], df["MI"].to_numpy()
    norm = df["NORM"].to_numpy() & ~mi
    lines = [
        f"  task={detector.task}",
        f"  AUC MI vs all non-MI: {_auc(mi, p):.4f}",
        f"  AUC MI vs NORM only:  {_auc(mi[mi | norm], p[mi | norm]):.4f}",
        "  calibration of P(MI) (prevalence {:.3f}): Brier {:.4f}, ECE {:.4f}".format(mi.mean(), *calibration(mi, p)),
        "  thresholds set on validation:",
        flag_table(p, subgroups(df), detector.thresholds).round(3).to_string(),
        "  thresholds set on these rows for matched sensitivity (comparison only):",
        flag_table(p, subgroups(df), matched_thresholds(p, mi)).round(3).to_string(),
    ]
    if len(detector.labels) > 1:
        lines += ["  per-label AUC:", label_table(P, df, detector.labels).round(3).to_string()]
    return "\n".join(lines) + "\n"


def model_path(arg: str) -> Path:
    path = Path(arg)
    return path / "model.onnx" if path.is_dir() else path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+", help="experiment folders or .onnx files")
    ap.add_argument("--data-root", help="existing PTB-XL folder; downloaded if omitted")
    ap.add_argument("--full-fold", action="store_true", help="all of fold 10; unfair to E00, which trained on part")
    args = ap.parse_args()

    root = locate_ptbxl(args.data_root)
    df = load_labels(root)
    rows = df["strat_fold"] == TEST_FOLD
    df = df[rows] if args.full_fold else df[rows & unseen_by_prod(df, root)]
    X = load_signals(df, root)
    mi = df["MI"].to_numpy()
    scope = "all patients" if args.full_fold else "patients unseen by E00"
    print(f"fold {TEST_FOLD}, {scope}: {len(df)} ECGs, {df['patient_id'].nunique()} patients, {int(mi.sum())} MI")

    samples = patient_bootstrap(df)
    first = None
    for arg in args.models:
        detector = MIDetector(model_path(arg))
        p = detector.probabilities(X)
        auc, lo, hi = auc_ci(mi, p, samples)
        print(f"\n{arg}\n  AUC MI vs all non-MI, patient bootstrap 95% CI: {auc:.4f} [{lo:.4f}, {hi:.4f}]")
        if first is None:
            first = (arg, p)
        else:
            diff = [_auc(mi[s], p[s]) - _auc(mi[s], first[1][s]) for s in samples]
            dlo, dhi = np.nanpercentile(diff, [2.5, 97.5])
            print(f"  minus {first[0]}: {auc - _auc(mi, first[1]):+.4f} [{dlo:+.4f}, {dhi:+.4f}]")
        print(format_report(detector, df, X), end="")


if __name__ == "__main__":
    main()
