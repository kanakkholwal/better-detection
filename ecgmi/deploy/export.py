"""Re-export experiments to ONNX with calibration and thresholds from fold 9 (E00: its own val split).

python -m ecgmi.deploy.export experiments/E03_multilabel_inception [...] [--data-root DIR]
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
from scipy.optimize import minimize

from ..config import INPUT_LENGTH, NUM_LEADS, PROD_EXPERIMENT
from ..models import build_model
from .predict import MIDetector

TARGET_VAL_SENSITIVITY = {"screen": 0.97, "balanced": 0.95}
# Decision (product): "likely MI" needs the specificity a confirmatory test would; 95% on validation.
RULE_IN_VAL_SPECIFICITY = 0.95


class Normalize(nn.Module):
    """Per-record, per-lead: baseline removed; with zscore also divided by the lead's std (E00's input)."""

    def __init__(self, zscore: bool):
        super().__init__()
        self.zscore = zscore

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x - x.mean(dim=-1, keepdim=True)
        if self.zscore:
            x = x / (x.square().mean(dim=-1, keepdim=True).sqrt() + 1e-8)
        return x


class Deployable(nn.Module):
    def __init__(self, model: nn.Module, zscore: bool, scale: np.ndarray, bias: np.ndarray):
        super().__init__()
        self.normalize = Normalize(zscore)
        self.model = model
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.register_buffer("bias", torch.tensor(bias, dtype=torch.float32))

    def forward(self, ecg_mv: torch.Tensor):
        p = torch.sigmoid(self.model(self.normalize(ecg_mv)) * self.scale + self.bias)
        return p[:, 0] if len(self.scale) == 1 else (p[:, 0], p)


def fit_platt(y: np.ndarray, logits: np.ndarray) -> tuple[float, float]:
    """(a, b) minimising validation log loss of sigmoid(a * logit + b). Monotone: AUC and ranking unchanged.

    Decision (code): Platt, not temperature; pos_weight shifts logits by ~log(neg/pos), which a scale cannot undo.
    """

    def nll(ab: np.ndarray) -> float:
        z = ab[0] * logits + ab[1]
        return float(np.mean(np.logaddexp(0, z) - y * z))

    return tuple(float(v) for v in minimize(nll, x0=np.array([1.0, 0.0]), method="L-BFGS-B").x)


def threshold_at_sensitivity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Highest threshold that still flags at least `target` of the positives."""
    pos = np.sort(p[y == 1])
    return float(pos[int(np.floor((1 - target) * len(pos) + 1e-9))])


def threshold_at_specificity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Lowest threshold that flags at most 1 - `target` of the negatives."""
    neg = np.sort(p[y == 0])
    return float(np.nextafter(neg[max(int(np.ceil(target * len(neg))) - 1, 0)], 1.0))


def export_onnx(
    model: nn.Module,
    zscore: bool,
    task: str,
    labels: list[str],
    y_val: np.ndarray,
    logits_val: np.ndarray,
    path: Path,
    model_id: str,
) -> dict:
    """One file that takes raw mV and returns calibrated probabilities; P(MI) is always the first output.

    y_val, logits_val: (N, len(labels)) on the validation set.
    """
    scale, bias = np.array([fit_platt(y_val[:, k], logits_val[:, k]) for k in range(len(labels))]).T
    net = Deployable(model.cpu().eval(), zscore, scale, bias).eval()
    outputs = ["probability"] if len(labels) == 1 else ["probability", "label_probabilities"]
    program = torch.onnx.export(
        # verbose=False: its progress lines contain emoji that crash a cp1252 (Windows) stdout.
        net,
        (torch.randn(2, NUM_LEADS, INPUT_LENGTH),),
        dynamo=True,
        verbose=False,
        input_names=["ecg_mv"],
        output_names=outputs,
        dynamic_shapes={"ecg_mv": {0: torch.export.Dim("batch")}},
    )
    y, p = y_val[:, 0], 1 / (1 + np.exp(-(logits_val[:, 0] * scale[0] + bias[0])))
    thresholds = {k: threshold_at_sensitivity(y, p, t) for k, t in TARGET_VAL_SENSITIVITY.items()}
    thresholds["rule_in"] = max(threshold_at_specificity(y, p, RULE_IN_VAL_SPECIFICITY), thresholds["balanced"])
    meta = {
        "task": task,
        "model_id": model_id,
        "normalization": "zscore" if zscore else "baseline_only",
        "labels": labels,
        "thresholds": thresholds,
        "calibration": {"method": "platt", "scale": scale.tolist(), "bias": bias.tolist()},
        "val_prevalence": float(y.mean()),
    }
    proto = program.model_proto
    onnx.helper.set_model_props(proto, {k: v if isinstance(v, str) else json.dumps(v) for k, v in meta.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(proto, str(path))

    x = torch.randn(5, NUM_LEADS, INPUT_LENGTH) * 0.3 + 0.1
    with torch.no_grad():
        want = net(x)
    want = (want if len(labels) == 1 else want[1]).numpy().reshape(5, -1)
    gap = np.abs(MIDetector(path).label_probabilities(x.numpy()) - want).max()
    if gap > 1e-4:
        raise RuntimeError(f"ONNX output differs from torch by {gap:.2e}")
    print(f"[export] {path} a={np.round(scale, 3).tolist()} b={np.round(bias, 3).tolist()} thresholds={thresholds}")
    return meta


def export_e00() -> None:
    """E00 kept only val probabilities; logits are recovered from them."""
    import pandas as pd

    model = build_model("Inception")
    state = torch.load(PROD_EXPERIMENT / "checkpoints" / "Inception.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    val = pd.read_csv(PROD_EXPERIMENT / "predictions" / "val_predictions.csv")
    p = np.clip(val["p_Inception"].to_numpy(), 1e-7, 1 - 1e-7)
    export_onnx(
        model,
        True,
        "mi_vs_norm",
        ["MI"],
        val["y"].to_numpy()[:, None].astype(float),
        np.log(p / (1 - p))[:, None],
        PROD_EXPERIMENT / "model.onnx",
        PROD_EXPERIMENT.name,
    )


def export_experiment(folder: Path, data_root: str | None) -> None:
    from ..data.ptbxl import label_matrix, load_labels, load_signals, locate_ptbxl
    from ..data.splits import official_folds
    from ..train import logits

    cfg = json.loads((folder / "config.json").read_text())
    model = build_model(cfg["model"], len(cfg["labels"]))
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    root = locate_ptbxl(data_root or cfg.get("data_root"))
    df = load_labels(root)
    _, val, _ = official_folds(df)
    zscore = not cfg["keep_amplitude"]
    x = Normalize(zscore)(torch.from_numpy(load_signals(df[val], root)))
    export_onnx(
        model,
        zscore,
        cfg["task"],
        cfg["labels"],
        label_matrix(df[val], cfg["labels"]),
        logits(model, x),
        folder / "model.onnx",
        folder.name,
    )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiments", nargs="+", type=Path)
    ap.add_argument("--data-root", help="existing PTB-XL folder; default: the one in each config.json")
    args = ap.parse_args()
    for folder in args.experiments:
        if folder.resolve() == PROD_EXPERIMENT.resolve():
            export_e00()
        else:
            export_experiment(folder, args.data_root)


if __name__ == "__main__":
    main()
