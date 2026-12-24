from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from ..config import PROD_EXPERIMENT, SEED
from .ptbxl import load_scp

VAL_FOLD, TEST_FOLD = 9, 10
PROD_TEST_FRAC = PROD_VAL_FRAC = 0.15


def official_folds(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean train (folds 1-8), val (9) and test (10) masks; PTB-XL's folds never split a patient."""
    fold, pids = df["strat_fold"].to_numpy(), df["patient_id"].to_numpy()
    test, val = fold == TEST_FOLD, fold == VAL_FOLD
    train = ~(test | val)
    for a, b in ((train, val), (train, test), (val, test)):
        assert set(pids[a]).isdisjoint(pids[b]), "folds share patients"
    return train, val, test


def mi_vs_norm_label(df: pd.DataFrame, scp: pd.DataFrame) -> pd.Series:
    """E00's label: 1 = MI codes only, 0 = NORM codes only, NaN = neither or both (dropped)."""
    code = scp.columns[0]
    mi = set(scp.loc[scp["diagnostic_class"] == "MI", code])
    norm = set(scp.loc[scp["diagnostic_class"] == "NORM", code])
    keys = df["scp_codes"].apply(lambda c: set(map(str, c)))
    has_mi, has_norm = keys.apply(lambda k: bool(k & mi)), keys.apply(lambda k: bool(k & norm))
    return pd.Series(np.where(has_mi & ~has_norm, 1.0, np.where(has_norm & ~has_mi, 0.0, np.nan)), index=df.index)


def patient_shuffle_split(groups: np.ndarray, test_frac: float, val_frac: float, seed: int):
    """E00's two-stage GroupShuffleSplit; returns train, val, test row indices."""
    idx = np.arange(len(groups))
    trainval, test = next(GroupShuffleSplit(1, test_size=test_frac, random_state=seed).split(idx, groups=groups))
    rel = val_frac / (1.0 - test_frac)
    tr, va = next(GroupShuffleSplit(1, test_size=rel, random_state=seed + 1).split(trainval, groups=groups[trainval]))
    return trainval[tr], trainval[va], test


def unseen_by_prod(df: pd.DataFrame, root) -> pd.Series:
    """Rows whose patient E00 used for neither training nor validation."""
    cohort = mi_vs_norm_label(df, load_scp(root)).dropna()
    prod = df.loc[cohort.index]
    pids = prod["patient_id"].to_numpy()
    tr, va, _ = patient_shuffle_split(pids, PROD_TEST_FRAC, PROD_VAL_FRAC, SEED)
    # Another PTB-XL release reshuffles the split and would silently leak training patients.
    saved = pd.read_csv(PROD_EXPERIMENT / "predictions" / "val_predictions.csv")["y"].to_numpy()
    if not np.array_equal(cohort.to_numpy(dtype=int)[va], saved):
        raise RuntimeError("cannot reproduce E00's split; use the PTB-XL copy it was trained on")
    return ~df["patient_id"].isin(set(pids[tr]) | set(pids[va]))
