"""Train on PTB-XL folds 1-8, early-stop on fold 9, export ONNX, report on fold 10 into experiments/<name>/.

python -m ecgmi.train --task mi_vs_rest|multilabel|multilabel_noaux [--model Inception] [--keep-amplitude]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from . import config as C
from .data.ptbxl import TASKS, label_matrix, label_names, load_labels, load_signals, locate_ptbxl
from .data.splits import TEST_FOLD, official_folds
from .deploy.export import Normalize, export_onnx
from .deploy.predict import MIDetector
from .evaluate import format_report
from .models import MODELS, build_model

# Posterior is ~0.5% positive; an unclipped neg/pos weight (~200) swamps the MI loss.
MAX_POS_WEIGHT = 10.0


def make_loader(ds: TensorDataset, shuffle: bool, batch_size: int = C.BATCH_SIZE) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(C.SEED)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=gen if shuffle else None,
    )


def predict(model: nn.Module, ds: TensorDataset, dev: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(model(xb.to(dev))).cpu().numpy() for xb, _ in make_loader(ds, False)])


def logits(model: nn.Module, x: torch.Tensor, batch_size: int = C.BATCH_SIZE) -> np.ndarray:
    """Raw head outputs on CPU, (N, n_outputs); x is already normalised."""
    model.cpu().eval()
    with torch.no_grad():
        return np.concatenate([model(x[i : i + batch_size]).numpy() for i in range(0, len(x), batch_size)])


def fit(
    model: nn.Module, train_ds: TensorDataset, val_ds: TensorDataset, pos_weight: np.ndarray, log=print
) -> tuple[nn.Module, dict]:
    """Decision (code): early stopping and LR schedule follow val MI AUC only; other heads ride along."""
    dev = C.device()
    model.to(dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(pos_weight).to(dev))
    opt = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=C.REDUCE_LR_FACTOR, patience=C.REDUCE_LR_PATIENCE, min_lr=C.MIN_LR
    )
    train_loader = make_loader(train_ds, True)
    y_val = val_ds.tensors[1][:, 0].numpy()
    history: dict[str, list] = {"train_loss": [], "val_mi_auc": [], "lr": []}
    best = {"auc": -1.0, "epoch": 0, "state": None}
    log(f"[train] device={dev} pos_weight={np.round(pos_weight, 3).tolist()}")
    for epoch in range(1, C.EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
        auc = float(roc_auc_score(y_val, predict(model, val_ds, dev)[:, 0]))
        lr = opt.param_groups[0]["lr"]
        for key, value in (("train_loss", total / len(train_ds)), ("val_mi_auc", auc), ("lr", lr)):
            history[key].append(value)
        log(
            f"[train] epoch {epoch:02d}/{C.EPOCHS} train_loss={history['train_loss'][-1]:.4f} "
            f"val_mi_auc={auc:.4f} lr={lr:.2e}"
        )
        sched.step(auc)
        if auc > best["auc"]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = {"auc": auc, "epoch": epoch, "state": state}
        elif epoch - best["epoch"] >= C.PATIENCE:
            log(f"[train] early stop at epoch {epoch}, best epoch {best['epoch']} val_mi_auc={best['auc']:.4f}")
            break
    model.load_state_dict(best["state"])
    return model.cpu().eval(), {"best_epoch": best["epoch"], "best_val_mi_auc": best["auc"], "history": history}


def next_experiment_dir(stem: str) -> Path:
    taken = [int(m.group(1)) for p in C.EXPERIMENTS.glob("E*_*") if (m := re.match(r"E(\d+)_", p.name))]
    return C.EXPERIMENTS / f"E{max(taken, default=0) + 1:02d}_{stem}"


def provenance(root: Path) -> dict:
    def git(*args: str) -> str:
        run = subprocess.run(["git", *args], cwd=C.REPO, capture_output=True, text=True)
        return run.stdout.strip() if run.returncode == 0 else "unknown"

    return {
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "ptbxl_csv_sha1": hashlib.sha1((root / "ptbxl_database.csv").read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if C.device().type == "cuda" else platform.processor(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--model", default="Inception", choices=tuple(MODELS))
    ap.add_argument("--keep-amplitude", action="store_true", help="remove baseline only, skip the z-score")
    ap.add_argument("--data-root", help="existing PTB-XL folder; downloaded if omitted")
    ap.add_argument("--out", type=Path, help="experiment folder; default experiments/E<next>_<task>_<model>")
    ap.add_argument("--seed", type=int, default=C.SEED, help="init and shuffle seed; repeat runs measure variance")
    args = ap.parse_args()
    # make_loader and set_determinism read C.SEED at call time.
    C.SEED = args.seed

    stem = f"{args.task}_{args.model.lower()}" + ("_mv" if args.keep_amplitude else "")
    stem += "" if args.seed == 42 else f"_seed{args.seed}"
    out = args.out or next_experiment_dir(stem)
    out.mkdir(parents=True, exist_ok=False)
    log_file = (out / "train.log").open("w", encoding="utf-8")

    def log(line: str) -> None:
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    C.set_determinism(C.SEED)
    root = locate_ptbxl(args.data_root)
    df = load_labels(root)
    X = load_signals(df, root)
    labels = label_names(args.task)
    Y = label_matrix(df, labels)
    train, val, test = official_folds(df)

    normalize = Normalize(zscore=not args.keep_amplitude)

    def dataset(mask: np.ndarray) -> TensorDataset:
        return TensorDataset(normalize(torch.from_numpy(X[mask])), torch.from_numpy(Y[mask]))

    pos = Y[train].mean(axis=0)
    pos_weight = np.clip((1 - pos) / np.maximum(pos, 1e-6), None, MAX_POS_WEIGHT).astype(np.float32)
    val_ds = dataset(val)
    model, result = fit(build_model(args.model, len(labels)), dataset(train), val_ds, pos_weight, log)
    torch.save(model.state_dict(), out / "model.pt")
    meta = export_onnx(
        model,
        normalize.zscore,
        args.task,
        labels,
        Y[val],
        logits(model, val_ds.tensors[0]),
        out / "model.onnx",
        out.name,
    )

    (out / "history.json").write_text(json.dumps(result.pop("history"), indent=1))
    cfg = vars(args) | {
        "out": str(out),
        "labels": labels,
        "pos_weight": pos_weight.tolist(),
        "thresholds": meta["thresholds"],
        "calibration": meta["calibration"],
        **result,
        **provenance(root),
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))

    text = f"{out.name} on all of fold {TEST_FOLD} (n={int(test.sum())})\n" + format_report(
        MIDetector(out / "model.onnx"), df[test], X[test]
    )
    (out / "report.txt").write_text(text, encoding="utf-8")
    log(text)


if __name__ == "__main__":
    main()
