import numpy as np
import wfdb
from conftest import synthetic_ecg

from ecgmi.deploy.predict import LEADS, MIDetector
from ecgmi.external import groups, load, read_dx, report


def write_cinc(folder, name, kind, dx, seconds=10, fs=500):
    folder.mkdir(parents=True, exist_ok=True)
    x = synthetic_ecg(kind, np.random.default_rng(len(name)), fs=fs, seconds=seconds)
    wfdb.wrsamp(
        name,
        fs=fs,
        units=["mV"] * 12,
        sig_name=list(LEADS),
        p_signal=x,
        fmt=["16"] * 12,
        write_dir=str(folder),
        comments=["Age: 60", f"Dx: {','.join(dx)}"],
    )


def test_load_groups_and_report(tmp_path, monkeypatch, e00_onnx):
    monkeypatch.setenv("ECGMI_CACHE", str(tmp_path / "cache"))
    g1 = tmp_path / "ptb" / "g1"
    write_cinc(g1, "S0001", "MI", ["164865005"])
    write_cinc(g1, "S0002", "NORM", ["426783006"])
    write_cinc(g1, "S0003", "STTC", ["426783006", "429622005"])
    write_cinc(g1, "S0004", "MI", ["164867002", "164909002"])
    write_cinc(g1, "S0005", "NORM", ["426783006"], seconds=6)
    assert read_dx(g1 / "S0003.hea") == {"426783006", "429622005"}
    old_style = tmp_path / "old.hea"
    old_style.write_text("JS1 12 500 5000\n#Age: 58\n#Dx: 427084000,55827005\n")
    assert read_dx(old_style) == {"427084000", "55827005"}

    x, dx, refused = load(tmp_path, "ptb")
    assert x.shape == (4, 12, 1000) and sum(refused.values()) == 1
    g = groups(dx)
    assert g["MI (sensitivity)"].tolist() == [True, False, False, True]
    assert g["normal sinus only (FPR)"].tolist() == [False, True, False, False]
    assert g["ST/T change, no MI (FPR)"].tolist() == [False, False, True, False]
    assert not g["conduction, no MI (FPR)"][3], "an MI record never counts as a false positive"

    again = load(tmp_path, "ptb")
    np.testing.assert_array_equal(again[0], x)
    assert "ST/T change, no MI (FPR)" in report(MIDetector(e00_onnx), x, dx)
