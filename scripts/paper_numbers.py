"""Turn manuscript/results.json (+ latency.json, PTB-XL counts, Platt parameters) into manuscript/numbers.tex macros.

python scripts/paper_numbers.py --ptbxl DIR [--dir manuscript]
Use in LaTeX as \\R{auc/int/E03}; rates are percentages with one decimal, AUCs three decimals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecgmi.config import EXPERIMENTS
from ecgmi.data.ptbxl import load_labels, locate_ptbxl
from ecgmi.data.splits import official_folds
from ecgmi.deploy.predict import MIDetector

SETS = {
    "int": "ptbxl_fold10",
    "unseen": "ptbxl_unseen_by_e00",
    "ptb": "ptb",
    "cpsc": "cpsc_2018_extra",
    "ningbo": "ningbo",
}
GROUPS = {
    "all non-MI": "all",
    "NORM": "NORM",
    "STTC": "STTC",
    "HYP": "HYP",
    "CD": "CD",
    "normal sinus only": "normal",
    "ST/T change": "STT",
    "conduction": "cond",
    "hypertrophy": "hyp",
    "AF": "AF",
    "paced": "paced",
    "Q wave abnormal": "Q",
}


def alias(model: str) -> str:
    return "ens" if model.startswith("ensemble") else model.split("_")[0]


def pct(v: float) -> str:
    return f"{100 * v:.1f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--dir", type=Path, default=Path("manuscript"))
    args = ap.parse_args()
    res = json.loads((args.dir / "results.json").read_text())
    macros: dict[str, str] = {}

    for short, key in SETS.items():
        if key not in res:
            continue
        r = res[key]
        macros[f"n/{key}"] = f"{r['n']:,}".replace(",", "{,}")
        macros[f"nmi/{key}"] = f"{r['n_mi']:,}".replace(",", "{,}")
        macros[f"prev/{key}"] = pct(r["n_mi"] / r["n"])
        for task in ("mi_vs_rest", "multilabel"):
            if f"seeds_{task}" in r:
                macros[f"seedmean/{short}/{task}"] = f"{r[f'seeds_{task}']['mean']:.3f}"
                macros[f"seedsd/{short}/{task}"] = f"{r[f'seeds_{task}']['sd']:.3f}"
        for model, m in r["models"].items():
            a = alias(model)
            macros[f"auc/{short}/{a}"] = f"{m['auc']:.3f}"
            macros[f"auclo/{short}/{a}"] = f"{m['auc_ci'][0]:.3f}"
            macros[f"auchi/{short}/{a}"] = f"{m['auc_ci'][1]:.3f}"
            if m.get("auc_vs_normal") is not None:
                macros[f"aucn/{short}/{a}"] = f"{m['auc_vs_normal']:.3f}"
            macros[f"auprc/{short}/{a}"] = f"{m['auprc']:.3f}"
            macros[f"brier/{short}/{a}"] = f"{m['brier_ece'][0]:.3f}"
            macros[f"ece/{short}/{a}"] = f"{m['brier_ece'][1]:.3f}"
            for g, v in m["fpr_at_sens90"].items():
                macros[f"fpr90/{short}/{a}/{GROUPS.get(g, g)}"] = pct(v)
            for op, vals in m.get("at_val_thresholds", {}).items():
                for g, v in vals.items():
                    macros[
                        f"{'sens' if g == 'sens' else 'fpr'}/{short}/{a}/{op}"
                        + ("" if g == "sens" else f"/{GROUPS.get(g, g)}")
                    ] = pct(v)
            if "minus_E00" in m:
                d, lo, hi = m["minus_E00"]
                macros[f"d/{short}/{a}"], macros[f"dlo/{short}/{a}"], macros[f"dhi/{short}/{a}"] = (
                    f"{d:+.3f}",
                    f"{lo:+.3f}",
                    f"{hi:+.3f}",
                )
    for model, table in res.get("labels", {}).items():
        for label, row in table.items():
            macros[f"lab/{alias(model)}/{label}"] = f"{row['AUC vs all']:.3f}"
            if row.get("AUC within MI") is not None:
                macros[f"labmi/{alias(model)}/{label}"] = f"{row['AUC within MI']:.3f}"
            macros[f"labn/{alias(model)}/{label}"] = str(int(row["n_pos"]))
    abl = res.get("calibration_ablation", {})
    for name in ("raw", "temperature", "platt"):
        if name in abl:
            macros[f"cal/{name}/brier"], macros[f"cal/{name}/ece"] = (f"{abl[name][0]:.3f}", f"{abl[name][1]:.3f}")
    if "T" in abl:
        macros["cal/T"] = f"{abl['T']:.2f}"
    external = [k for k in ("ptb", "cpsc_2018_extra", "ningbo") if k in res]
    ship = "E03_multilabel_inception"
    for other in ("ensemble_multilabel_5seeds", "E13_multilabel_xresnet101"):
        diffs = [
            res[k]["models"][other]["auc"] - res[k]["models"][ship]["auc"]
            for k in external
            if other in res[k]["models"]
        ]
        if diffs:
            a = alias(other)
            macros[f"d/ext/{a}/min"], macros[f"d/ext/{a}/max"] = f"{min(diffs):+.3f}", f"{max(diffs):+.3f}"
            macros[f"d/ext/{a}/worst"] = f"{-min(diffs):.3f}"
    ext = sum(res[k]["n"] for k in external)
    macros["n/external"] = f"{ext:,}".replace(",", "{,}")

    root = locate_ptbxl(args.ptbxl)
    df = load_labels(root)
    train, val, test = official_folds(df)

    # Paired fold-10 AUC difference of other models against the shipped one (E03), bootstrapped by patient.
    import numpy as np

    from ecgmi.data.ptbxl import load_signals
    from ecgmi.evaluate import _auc, patient_bootstrap

    fold10 = df[test]
    x10, mi10 = load_signals(fold10, root), fold10["MI"].to_numpy()
    ship = MIDetector(EXPERIMENTS / "E03_multilabel_inception" / "model.onnx").probabilities(x10)
    samples = patient_bootstrap(fold10)
    seeds = ["E03_multilabel_inception"] + [
        f"E{n:02d}_multilabel_inception_seed{k}" for n, k in ((6, 1), (8, 2), (10, 3), (12, 4))
    ]
    others = {f.name: f for f in sorted(EXPERIMENTS.glob("E*_xresnet*")) if (f / "model.onnx").exists()}
    others["ensemble"] = None
    for name, folder in others.items():
        if folder is None:
            p = np.mean([MIDetector(EXPERIMENTS / n / "model.onnx").probabilities(x10) for n in seeds], axis=0)
        else:
            p = MIDetector(folder / "model.onnx").probabilities(x10)
        diffs = [_auc(mi10[i], p[i]) - _auc(mi10[i], ship[i]) for i in samples]
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
        a = alias(name)
        macros[f"dx/int/{a}"] = f"{_auc(mi10, p) - _auc(mi10, ship):+.3f}"
        macros[f"dxlo/int/{a}"], macros[f"dxhi/int/{a}"] = f"{lo:+.3f}", f"{hi:+.3f}"
    for name, mask in (("train", train), ("val", val)):
        macros[f"n/{name}"] = f"{int(mask.sum()):,}".replace(",", "{,}")
        macros[f"prev/{name}"] = pct(df.loc[mask, "MI"].mean())

    cal = json.loads(
        MIDetector(EXPERIMENTS / "E03_multilabel_inception" / "model.onnx")
        ._session.get_modelmeta()
        .custom_metadata_map["calibration"]
    )
    macros["platt/bmin"], macros["platt/bmax"] = f"{min(cal['bias']):.2f}", f"{max(cal['bias']):.2f}"
    macros["platt/amin"], macros["platt/amax"] = f"{min(cal['scale']):.2f}", f"{max(cal['scale']):.2f}"
    macros["platt/mi/a"], macros["platt/mi/b"] = f"{cal['scale'][0]:.2f}", f"{cal['bias'][0]:.2f}"
    cfg = json.loads((EXPERIMENTS / "E03_multilabel_inception" / "config.json").read_text())
    macros["platt/mi/neglogw"] = f"{-np.log(cfg['pos_weight'][0]):.2f}"
    macros["platt/mi/w"] = f"{cfg['pos_weight'][0]:.2f}"

    lat = args.dir / "latency.json"
    if lat.exists():
        for model, v in json.loads(lat.read_text()).items():
            if isinstance(v, dict):
                macros[f"lat/{alias(model)}"] = f"{v['median_ms']:.1f}"
                macros[f"mb/{alias(model)}"] = f"{v['onnx_mb']:.1f}"

    # Typeset signs as math so -0.010 prints with a true minus sign.
    macros = {k: (f"${v[0]}${v[1:]}" if v[:1] in "+-" and v[1:2].isdigit() else v) for k, v in macros.items()}
    lines = [f"\\expandafter\\def\\csname r@{k}\\endcsname{{{v}}}" for k, v in sorted(macros.items())]
    (args.dir / "numbers.tex").write_text(
        "% Generated by scripts/paper_numbers.py; do not edit.\n" + "\n".join(lines) + "\n"
    )
    print(f"{len(macros)} macros written to {args.dir / 'numbers.tex'}")


if __name__ == "__main__":
    main()
