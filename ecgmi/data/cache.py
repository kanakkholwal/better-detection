from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import INPUT_LENGTH, NUM_LEADS


def cache_dir(root: Path) -> Path:
    return Path(os.environ.get("ECGMI_CACHE", root.parent / "ptbxl_signal_cache"))


def read_wfdb_100hz(root: Path, rel_paths: list[str]) -> np.ndarray:
    import wfdb

    X = np.zeros((len(rel_paths), INPUT_LENGTH, NUM_LEADS), dtype=np.float32)
    for i, rel in enumerate(rel_paths):
        sig, meta = wfdb.rdsamp(str(root / rel))
        if meta["fs"] != 100 or sig.shape != (INPUT_LENGTH, NUM_LEADS):
            raise ValueError(f"{rel}: expected 100 Hz ({INPUT_LENGTH}, {NUM_LEADS}), got {meta['fs']} Hz {sig.shape}")
        X[i] = sig
        if (i + 1) % 2000 == 0:
            print(f"[cache] read {i + 1}/{len(rel_paths)} records", flush=True)
    return X


def load_all_signals(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """(ecg_ids, (N, 1000, 12) mV memmap) for every record; reads WFDB only on the first call.

    Keyed on the CSV's hash, so a different PTB-XL release never reuses another's cache.
    """
    csv = root / "ptbxl_database.csv"
    key = hashlib.sha1(csv.read_bytes()).hexdigest()[:16]
    folder = cache_dir(root)
    ids_path, x_path = folder / f"ids100_{key}.npy", folder / f"signals100_{key}.npy"
    if not x_path.exists():
        df = pd.read_csv(csv, index_col="ecg_id").sort_index()
        X = read_wfdb_100hz(root, df["filename_lr"].tolist())
        folder.mkdir(parents=True, exist_ok=True)
        # Write then rename: an interrupted build must not leave a truncated cache behind.
        for path, arr in ((ids_path, df.index.to_numpy()), (x_path, X)):
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, arr)
            tmp.replace(path)
    return np.load(ids_path), np.load(x_path, mmap_mode="r")


def load_signals_cached(ecg_ids: pd.Index, root: Path) -> np.ndarray:
    """(len(ecg_ids), 1000, 12) float32 mV, in the order given."""
    ids, X = load_all_signals(root)
    want = ecg_ids.to_numpy()
    pos = np.minimum(np.searchsorted(ids, want), len(ids) - 1)
    if not np.array_equal(ids[pos], want):
        raise KeyError("ecg_id not in signal cache")
    return np.asarray(X[pos], dtype=np.float32)
