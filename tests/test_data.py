import numpy as np
import pandas as pd
import pytest

from ecgmi.data import cache, splits
from ecgmi.data.ptbxl import label_matrix, label_names, load_labels, load_scp


def test_regions_come_from_codes_and_overlap():
    df = pd.DataFrame(
        {
            "scp_codes": [{"ILMI": 100.0}, {"IPLMI": 50.0}, {"ASMI": 100.0}, {"NORM": 100.0}],
            "MI": [True, True, True, False],
            "NORM": [False, False, False, True],
            "STTC": False,
            "HYP": False,
            "CD": False,
        }
    )
    names = label_names("multilabel")
    y = pd.DataFrame(label_matrix(df, names), columns=names)
    assert y[["inferior", "lateral", "posterior", "anterior"]].values.tolist() == [
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [0, 0, 0, 1],
        [0, 0, 0, 0],
    ]
    assert y["MI"].tolist() == [1, 1, 1, 0] and y["NORM"].tolist() == [0, 0, 0, 1]
    assert label_names("mi_vs_rest") == ["MI"] and "STTC" not in label_names("multilabel_noaux")


def test_cache_matches_wfdb_and_skips_it_on_reuse(ptbxl, monkeypatch):
    df = pd.read_csv(ptbxl / "ptbxl_database.csv", index_col="ecg_id")
    subset = df.iloc[[7, 2, 40]]
    want = cache.read_wfdb_100hz(ptbxl, subset["filename_lr"].tolist())
    np.testing.assert_array_equal(cache.load_signals_cached(subset.index, ptbxl), want)

    def no_wfdb(*_):
        raise AssertionError("cache was not reused")

    monkeypatch.setattr(cache, "read_wfdb_100hz", no_wfdb)
    np.testing.assert_array_equal(cache.load_signals_cached(subset.index, ptbxl), want)
    with pytest.raises(KeyError):
        cache.load_signals_cached(pd.Index([99999]), ptbxl)


def test_changed_csv_builds_a_new_cache(ptbxl, tmp_path):
    cache.load_all_signals(ptbxl)
    csv = ptbxl / "ptbxl_database.csv"
    original = csv.read_bytes()
    try:
        csv.write_bytes(original + b"\n")
        cache.load_all_signals(ptbxl)
    finally:
        csv.write_bytes(original)
    assert len(list((tmp_path / "cache").glob("signals100_*.npy"))) == 2


def test_unseen_by_prod_checks_the_split_and_excludes_its_patients(ptbxl, tmp_path, monkeypatch):
    df = load_labels(ptbxl)
    with pytest.raises(RuntimeError, match="cannot reproduce"):
        splits.unseen_by_prod(df, ptbxl)

    cohort = splits.mi_vs_norm_label(df, load_scp(ptbxl)).dropna()
    pids = df.loc[cohort.index, "patient_id"].to_numpy()
    tr, va, _ = splits.patient_shuffle_split(pids, 0.15, 0.15, 42)
    (tmp_path / "predictions").mkdir()
    pd.DataFrame({"y": cohort.to_numpy(dtype=int)[va]}).to_csv(tmp_path / "predictions" / "val_predictions.csv")
    monkeypatch.setattr(splits, "PROD_EXPERIMENT", tmp_path)
    unseen = df[splits.unseen_by_prod(df, ptbxl)]
    assert set(unseen["patient_id"]).isdisjoint(pids[np.r_[tr, va]])
    assert unseen["STTC"].any()


def test_official_folds_never_share_patients(ptbxl):
    train, val, test = splits.official_folds(load_labels(ptbxl))
    assert not (train & val).any() and not (train & test).any() and (train | val | test).all()
