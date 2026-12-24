import json

import numpy as np
import pytest
from conftest import cli, synthetic_ecg, write_record

from ecgmi.data.ptbxl import label_names
from ecgmi.deploy.predict import MIDetector


@pytest.mark.parametrize("task, flags", [("mi_vs_rest", []), ("mi_vs_rest", ["--keep-amplitude"]), ("multilabel", [])])
def test_train_cli_end_to_end(ptbxl, tmp_path, task, flags):
    out = tmp_path / "run"
    run = cli("ecgmi.train", "--task", task, "--data-root", ptbxl, "--model", "SimpleCNN", "--out", out, *flags)
    assert run.returncode == 0, run.stderr
    report = (out / "report.txt").read_text(encoding="utf-8")
    assert "STTC, no MI (FPR)" in report and "MI Stadium I (sensitivity)" in report
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["labels"] == label_names(task) and cfg["ptbxl_csv_sha1"]

    detector = MIDetector(out / "model.onnx")
    assert detector.task == task and detector.labels == label_names(task)
    x = np.stack([synthetic_ecg("MI", np.random.default_rng(7)).T]).astype(np.float32)
    P = detector.label_probabilities(x)
    assert P.shape == (1, len(label_names(task)))
    np.testing.assert_allclose(detector.probabilities(x), P[:, 0], atol=1e-6)
    normalization = detector._session.get_modelmeta().custom_metadata_map["normalization"]
    assert normalization == ("baseline_only" if "--keep-amplitude" in flags else "zscore")

    if task == "multilabel":
        assert "AUC within MI" in report
        record = write_record(tmp_path, "rec", synthetic_ecg("MI", np.random.default_rng(9)))
        row = json.loads(cli("ecgmi.deploy.predict", record, "--model", out / "model.onnx").stdout)
        assert list(row["location"]) == ["anterior", "inferior", "lateral", "posterior"]
        assert list(row["differential"]) == ["NORM", "STTC", "HYP", "CD"]


def test_train_refuses_to_overwrite_an_experiment(ptbxl, tmp_path):
    (tmp_path / "run").mkdir()
    run = cli("ecgmi.train", "--task", "mi_vs_rest", "--data-root", ptbxl, "--out", tmp_path / "run")
    assert run.returncode != 0 and "FileExistsError" in run.stderr
