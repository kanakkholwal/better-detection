import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import wfdb

from ecgmi.config import PROD_EXPERIMENT, REPO
from ecgmi.deploy.export import export_onnx
from ecgmi.deploy.predict import LEADS
from ecgmi.models import build_model

MV = ["mV"] * 12


def synthetic_ecg(kind: str, rng: np.random.Generator, fs: int = 100, seconds: int = 10) -> np.ndarray:
    t = np.arange(fs * seconds) / fs
    phase = (t * rng.uniform(1.0, 1.4) + rng.uniform()) % 1.0

    def bump(c, w, a):
        return a * np.exp(-(((phase - c) / w) ** 2))

    beat = bump(0.2, 0.03, 0.1) + bump(0.35, 0.015, 1.0) + bump(0.6, 0.05, 0.25)
    x = np.outer(beat, rng.uniform(0.5, 1.2, 12))
    if kind == "MI":
        x[:, 6:10] += np.outer(bump(0.47, 0.06, 0.6), np.ones(4))
    elif kind == "STTC":
        x[:, 6:10] -= np.outer(bump(0.6, 0.05, 0.6), np.ones(4))
    return x + rng.normal(0, 0.01, x.shape)


def write_record(folder: Path, name: str, x: np.ndarray, fs: int = 100, leads=LEADS, units=MV) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(
        name, fs=fs, units=list(units), sig_name=list(leads), p_signal=x, fmt=["16"] * x.shape[1], write_dir=str(folder)
    )
    return folder / name


def cli(module: str, *args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", module, *map(str, args)], cwd=REPO, capture_output=True, text=True, encoding="utf-8"
    )


@pytest.fixture(scope="session")
def ptbxl(tmp_path_factory) -> Path:
    """180 synthetic records: MI (anterior or inferolateral), NORM, STTC; two per patient, 10 folds."""
    root, rng, rows = tmp_path_factory.mktemp("ptbxl"), np.random.default_rng(0), []
    codes = {"MI": ("AMI", "ILMI"), "NORM": ("NORM",), "STTC": ("ISC_",)}
    for i in range(180):
        kind = ("MI", "NORM", "STTC")[i % 3]
        write_record(root / "records100", f"{i:05d}", synthetic_ecg(kind, rng))
        rows.append(
            {
                "ecg_id": i + 1,
                "patient_id": i // 2 * 1.0,
                "scp_codes": str({codes[kind][i % len(codes[kind])]: 100.0}),
                "strat_fold": i // 2 % 10 + 1,
                "filename_lr": f"records100/{i:05d}",
                "infarction_stadium1": "Stadium I" if kind == "MI" else None,
            }
        )
    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)
    scp = {"AMI": "MI", "ILMI": "MI", "NORM": "NORM", "ISC_": "STTC"}
    pd.DataFrame({"": scp.keys(), "diagnostic": 1.0, "diagnostic_class": scp.values()}).to_csv(
        root / "scp_statements.csv", index=False
    )
    return root


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ECGMI_CACHE", str(tmp_path / "cache"))


@pytest.fixture(scope="session")
def e00_onnx(tmp_path_factory):
    """E00's Inception checkpoint exported fresh, so tests never depend on a stale committed file."""
    model = build_model("Inception")
    state = torch.load(PROD_EXPERIMENT / "checkpoints" / "Inception.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    val = pd.read_csv(PROD_EXPERIMENT / "predictions" / "val_predictions.csv")
    p = np.clip(val["p_Inception"].to_numpy(), 1e-7, 1 - 1e-7)
    path = tmp_path_factory.mktemp("e00") / "model.onnx"
    y = val["y"].to_numpy()[:, None].astype(float)
    export_onnx(model, True, "mi_vs_norm", ["MI"], y, np.log(p / (1 - p))[:, None], path, "E00")
    return path
