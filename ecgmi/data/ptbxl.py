from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import KAGGLE_SLUG
from .cache import load_signals_cached

SUPERCLASSES = ("MI", "NORM", "STTC", "HYP", "CD")
# Decision (architecture): regions come from the codes, not PTB-XL's diagnostic_subclass, which files
# ILMI/IPLMI/IPMI under IMI and leaves 201 lateral and 17 posterior records instead of 1193 and 101.
REGIONS = {
    "anterior": {"AMI", "ASMI", "ALMI", "INJAS", "INJAL"},
    "inferior": {"IMI", "ILMI", "IPLMI", "IPMI", "INJIN", "INJIL"},
    "lateral": {"LMI", "ALMI", "ILMI", "IPLMI", "INJAL", "INJLA", "INJIL"},
    "posterior": {"PMI", "IPMI", "IPLMI"},
}
TASKS = ("mi_vs_rest", "multilabel", "multilabel_noaux")


def locate_ptbxl(data_root: str | Path | None = None) -> Path:
    """Folder holding ptbxl_database.csv; downloads the Kaggle copy when no folder is given."""
    if data_root is not None:
        return Path(data_root)
    import kagglehub

    for dirpath, _, files in os.walk(kagglehub.dataset_download(KAGGLE_SLUG)):
        if "ptbxl_database.csv" in files:
            return Path(dirpath)
    raise FileNotFoundError("ptbxl_database.csv not found in the Kaggle download")


def load_scp(root: Path) -> pd.DataFrame:
    scp = pd.read_csv(root / "scp_statements.csv")
    scp[scp.columns[0]] = scp[scp.columns[0]].astype(str)
    return scp[scp["diagnostic"] == 1].copy()


def load_labels(root: Path) -> pd.DataFrame:
    """Metadata indexed by ecg_id, with one bool column per superclass; codes of any likelihood count."""
    df = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id").sort_index()
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    scp = load_scp(root)
    superclass = dict(zip(scp.iloc[:, 0], scp["diagnostic_class"], strict=True))
    present = df["scp_codes"].apply(lambda codes: {superclass.get(str(c)) for c in codes})
    for name in SUPERCLASSES:
        df[name] = present.apply(lambda s, name=name: name in s)
    return df


def label_names(task: str) -> list[str]:
    if task == "mi_vs_rest":
        return ["MI"]
    if task not in TASKS:
        raise ValueError(f"unknown task {task}")
    return ["MI", *REGIONS, *(SUPERCLASSES[1:] if task == "multilabel" else ())]


def label_matrix(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    codes = df["scp_codes"].apply(lambda c: set(map(str, c)))
    cols = [codes.apply(lambda c, s=REGIONS[n]: bool(c & s)) if n in REGIONS else df[n] for n in names]
    return np.stack([c.to_numpy(dtype=np.float32) for c in cols], axis=1)


def load_signals(df: pd.DataFrame, root: Path) -> np.ndarray:
    """(N, 12, 1000) float32 mV at 100 Hz, unnormalized, in df's order."""
    return load_signals_cached(df.index, root).transpose(0, 2, 1)
