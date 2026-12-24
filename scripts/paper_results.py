"""Compute every number and figure the manuscript reports into manuscript/results.json and manuscript/figures/.

python scripts/paper_results.py --ptbxl DIR --external DIR [--out manuscript]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, roc_curve  # noqa: E402

from ecgmi.config import EXPERIMENTS  # noqa: E402
from ecgmi.data.ptbxl import load_labels, load_signals, locate_ptbxl  # noqa: E402
from ecgmi.data.splits import TEST_FOLD, unseen_by_prod  # noqa: E402
from ecgmi.deploy.predict import MIDetector  # noqa: E402
from ecgmi.evaluate import _auc, calibration, matched_thresholds, patient_bootstrap, subgroups  # noqa: E402
from ecgmi.external import DATASETS, groups, load  # noqa: E402

MAIN = [
    "E00_mi_vs_norm_prod",
    "E01_mi_vs_rest_inception",
    "E02_mi_vs_rest_inception_mv",
    "E03_multilabel_inception",
    "E04_multilabel_noaux_inception",
]
SEEDS = {
    "mi_vs_rest": ["E01_mi_vs_rest_inception"]
    + [f"E{n:02d}_mi_vs_rest_inception_seed{s}" for n, s in ((5, 1), (7, 2), (9, 3), (11, 4))],
    "multilabel": ["E03_multilabel_inception"]
    + [f"E{n:02d}_multilabel_inception_seed{s}" for n, s in ((6, 1), (8, 2), (10, 3), (12, 4))],
}
FPR_GROUPS = [
    "all non-MI",
    "NORM",
    "STTC",
    "HYP",
    "CD",
    "normal sinus only",
    "ST/T change",
    "conduction",
    "hypertrophy",
]


def ci(values: list[float]) -> list[float]:
    if not values:
        return [float("nan"), float("nan")]
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def evaluate_set(
    name: str, x: np.ndarray, mi: np.ndarray, masks: dict[str, np.ndarray], samples: list[np.ndarray], models: list[str]
) -> dict:
    detectors = {m: MIDetector(EXPERIMENTS / m / "model.onnx") for m in models}
    probs = {m: d.probabilities(x) for m, d in detectors.items()}
    thresholds = {m: d.thresholds for m, d in detectors.items()}
    ensemble = np.mean([probs[m] for m in SEEDS["multilabel"] if m in probs], axis=0)
    if all(m in probs for m in SEEDS["multilabel"]):
        probs["ensemble_multilabel_5seeds"] = ensemble
    normal_key = "NORM, no MI (FPR)" if "NORM, no MI (FPR)" in masks else "normal sinus only (FPR)"
    out = {"n": int(len(mi)), "n_mi": int(mi.sum()), "models": {}}
    for m, p in probs.items():
        thr = matched_thresholds(p, mi)["sens0.90"]
        vs_normal = mi | masks[normal_key]
        row = {
            "auc": round(_auc(mi, p), 4),
            "auc_ci": ci([_auc(mi[s], p[s]) for s in samples]),
            "auc_vs_normal": round(_auc(mi[vs_normal], p[vs_normal]), 4) if masks[normal_key].any() else None,
            "auprc": round(float(average_precision_score(mi, p)), 4),
            "brier_ece": [round(v, 4) for v in calibration(mi.astype(float), p)],
            "fpr_at_sens90": {
                k.split(",")[0].replace(" (FPR)", ""): round(float((p[v] >= thr).mean()), 3)
                for k, v in masks.items()
                if "FPR" in k and v.any()
            },
        }
        if m in thresholds:
            row["at_val_thresholds"] = {
                op: {"sens": round(float((p[mi] >= t).mean()), 3)}
                | {
                    k.split(",")[0].replace(" (FPR)", ""): round(float((p[v] >= t).mean()), 3)
                    for k, v in masks.items()
                    if "FPR" in k and v.any()
                }
                for op, t in thresholds[m].items()
            }
        if m != "E00_mi_vs_norm_prod" and "E00_mi_vs_norm_prod" in probs:
            base = probs["E00_mi_vs_norm_prod"]
            diff = [_auc(mi[s], p[s]) - _auc(mi[s], base[s]) for s in samples]
            row["minus_E00"] = [round(_auc(mi, p) - _auc(mi, base), 4), *ci(diff)]
        out["models"][m] = row
    for task, names in SEEDS.items():
        aucs = [out["models"][n]["auc"] for n in names if n in out["models"]]
        if len(aucs) == len(names):
            out[f"seeds_{task}"] = {"mean": round(float(np.mean(aucs)), 4), "sd": round(float(np.std(aucs, ddof=1)), 4)}
    out["_probs"] = probs
    out["_mi"] = mi
    out["_masks"] = masks
    return out


def label_aucs(model: str, x: np.ndarray, df) -> dict:
    """Per-label AUC of a multi-label model; regions also among MI records only (localisation given MI)."""
    from ecgmi.evaluate import label_table

    detector = MIDetector(EXPERIMENTS / model / "model.onnx")
    table = label_table(detector.label_probabilities(x), df, detector.labels)
    return {
        k: {c: (None if np.isnan(v) else round(float(v), 4)) for c, v in row.items()}
        for k, row in table.to_dict(orient="index").items()
    }


def calibration_ablation(model: str, root, df) -> dict:
    """Fold-10 ECE of raw, temperature-scaled and Platt-scaled P(MI); raw logits recovered by inverting Platt."""
    from scipy.optimize import minimize_scalar

    from ecgmi.data.splits import official_folds

    detector = MIDetector(EXPERIMENTS / model / "model.onnx")
    cal = json.loads(detector._session.get_modelmeta().custom_metadata_map["calibration"])
    a, b = cal["scale"][0], cal["bias"][0]
    _, val, test = official_folds(df)

    def raw_logits(mask):
        p = np.clip(detector.probabilities(load_signals(df[mask], root)), 1e-7, 1 - 1e-7)
        return (np.log(p / (1 - p)) - b) / a

    zv, zt = raw_logits(val), raw_logits(test)
    yv, yt = df.loc[val, "MI"].to_numpy().astype(float), df.loc[test, "MI"].to_numpy().astype(float)

    def nll(t):
        q = np.clip(1 / (1 + np.exp(-zv / t)), 1e-7, 1 - 1e-7)
        return -np.mean(yv * np.log(q) + (1 - yv) * np.log(1 - q))

    t = float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    out = {"T": round(t, 3), "platt_params": [round(a, 3), round(b, 3)]}
    for name, q in (("raw", sig(zt)), ("temperature", sig(zt / t)), ("platt", sig(a * zt + b))):
        out[name] = [round(v, 4) for v in calibration(yt, q)]
    return out


def figures(results: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})

    sets = [s for s in ("ptbxl_fold10", "ningbo", "cpsc_2018_extra") if s in results]
    groups_shown = {
        "ptbxl_fold10": ["NORM", "STTC", "HYP", "CD"],
        "ningbo": ["normal sinus only", "ST/T change", "conduction", "hypertrophy"],
        "cpsc_2018_extra": ["ST/T change", "conduction", "hypertrophy", "AF"],
    }
    fig, axes = plt.subplots(1, len(sets), figsize=(7.16, 2.1), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), sets, strict=True):
        keys = [k for k in groups_shown[s] if k in results[s]["models"]["E03_multilabel_inception"]["fpr_at_sens90"]]
        idx = np.arange(len(keys))
        for off, (m, label, color) in zip(
            (-0.2, 0.2),
            (("E00_mi_vs_norm_prod", "MI vs NORM", "0.65"), ("E03_multilabel_inception", "MI vs all", "0.15")),
            strict=True,
        ):
            vals = [results[s]["models"][m]["fpr_at_sens90"][k] for k in keys]
            ax.bar(idx + off, vals, 0.38, label=label, color=color)
        ax.set_xticks(idx, [k.replace(" sinus only", "").replace(" change", "") for k in keys], rotation=20)
        ax.set_title({"ptbxl_fold10": "PTB-XL fold 10", "ningbo": "Ningbo", "cpsc_2018_extra": "CPSC-Extra"}[s])
        ax.set_ylim(0, 1)
    np.atleast_1d(axes)[0].set_ylabel("False-positive rate at 90% sens.")
    np.atleast_1d(axes)[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(folder / "fpr_by_diagnosis.pdf")
    plt.close(fig)

    names = {"ptbxl_fold10": "PTB-XL fold 10", "cpsc_2018_extra": "CPSC-Extra", "ningbo": "Ningbo", "ptb": "PTB"}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for s, style in zip(("ptbxl_fold10", "cpsc_2018_extra", "ningbo", "ptb"), ("-", "--", ":", "-."), strict=True):
        if s not in results:
            continue
        p, mi = results[s]["_probs"]["E03_multilabel_inception"], results[s]["_mi"]
        fpr, tpr, _ = roc_curve(mi, p)
        auc = results[s]["models"]["E03_multilabel_inception"]["auc"]
        axes[0].plot(fpr, tpr, style, color="0.1", lw=1, label=f"{names[s]} (AUC {auc:.3f})")
        bins = np.linspace(0, 1, 11)
        which = np.minimum(np.digitize(p, bins) - 1, 9)
        xs = [p[which == b].mean() for b in range(10) if (which == b).sum() >= 20]
        ys = [mi[which == b].mean() for b in range(10) if (which == b).sum() >= 20]
        axes[1].plot(xs, ys, style, marker="o", ms=2.5, color="0.1", lw=1, label=names[s])
    axes[0].plot([0, 1], [0, 1], color="0.75", lw=0.6)
    axes[0].set(xlabel="False-positive rate", ylabel="Sensitivity", title="ROC, MI vs all")
    axes[1].plot([0, 1], [0, 1], color="0.75", lw=0.6)
    axes[1].set(xlabel="Predicted probability of MI", ylabel="Observed MI fraction", title="Calibration")
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.08))
    fig.tight_layout()
    fig.savefig(folder / "roc_calibration.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--external", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("manuscript"))
    ap.add_argument("--figures-only", action="store_true", help="redraw figures from E00/E03; no bootstrap, no json")
    args = ap.parse_args()

    models = [
        m for m in MAIN + SEEDS["mi_vs_rest"][1:] + SEEDS["multilabel"][1:] if (EXPERIMENTS / m / "model.onnx").exists()
    ]
    models += sorted(p.name for p in EXPERIMENTS.glob("E*_xresnet*") if (p / "model.onnx").exists())
    if args.figures_only:
        models = ["E00_mi_vs_norm_prod", "E03_multilabel_inception"]
    n_boot = 0 if args.figures_only else 2000
    root = locate_ptbxl(args.ptbxl)
    df = load_labels(root)
    results = {}
    for name, rows in (
        ("ptbxl_fold10", df["strat_fold"] == TEST_FOLD),
        ("ptbxl_unseen_by_e00", (df["strat_fold"] == TEST_FOLD) & unseen_by_prod(df, root)),
    ):
        sub = df[rows]
        print(f"[paper] {name}: {len(sub)} ECGs", flush=True)
        results[name] = evaluate_set(
            name,
            load_signals(sub, root),
            sub["MI"].to_numpy(),
            subgroups(sub),
            patient_bootstrap(sub)[:n_boot],
            models,
        )
    fold10 = df[df["strat_fold"] == TEST_FOLD]
    x10 = load_signals(fold10, root)
    if args.figures_only:
        for ds in DATASETS:
            x, dx, _ = load(args.external, ds)
            masks = groups(dx)
            results[ds] = evaluate_set(ds, x, masks["MI (sensitivity)"], masks, [], models)
        figures(results, args.out / "figures")
        print(f"[paper] redrew figures in {args.out / 'figures'}")
        return
    results["labels"] = {m: label_aucs(m, x10, fold10) for m in models if "multilabel" in m and "seed" not in m}
    results["calibration_ablation"] = calibration_ablation("E03_multilabel_inception", root, df)
    rng = np.random.default_rng(0)
    for ds in DATASETS:
        x, dx, _ = load(args.external, ds)
        masks = groups(dx)
        print(f"[paper] {ds}: {len(x)} ECGs", flush=True)
        samples = [rng.integers(0, len(x), len(x)) for _ in range(n_boot)]
        results[ds] = evaluate_set(ds, x, masks["MI (sensitivity)"], masks, samples, models)

    figures(results, args.out / "figures")
    clean = {k: {kk: vv for kk, vv in v.items() if not str(kk).startswith("_")} for k, v in results.items()}
    (args.out / "results.json").write_text(json.dumps(clean, indent=1))
    print(f"[paper] wrote {args.out / 'results.json'} and figures")


if __name__ == "__main__":
    main()
