import json

import numpy as np
import pytest
from conftest import MV, cli, synthetic_ecg, write_record

from ecgmi.deploy.predict import LEADS, UnusableECG, prepare


def test_lead_order_and_units_do_not_change_the_input():
    x = synthetic_ecg("MI", np.random.default_rng(2))
    want = prepare(x, 100, list(LEADS), MV)
    perm = np.random.default_rng(3).permutation(12)
    got = prepare(x[:, perm] * 1000, 100, [LEADS[i].lower() for i in perm], ["uV"] * 12)
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_resampling_keeps_offset_and_shape():
    a = prepare(synthetic_ecg("MI", np.random.default_rng(4), fs=100) + 2.0, 100, list(LEADS), MV)
    b = prepare(synthetic_ecg("MI", np.random.default_rng(4), fs=500) + 2.0, 500, list(LEADS), MV)
    assert b.shape == (12, 1000)
    assert np.abs(a - b).max() < 0.1


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda x: (x[:900], 100, list(LEADS), MV), "need 10 s"),
        (lambda x: (x[:, :11], 100, list(LEADS[:11]), MV), "missing leads: V6"),
        (lambda x: (np.where(np.arange(12) == 3, 0.0, x), 100, list(LEADS), MV), "flat leads: AVR"),
        (lambda x: (np.where(x == x.max(), np.nan, x), 100, list(LEADS), MV), "NaN"),
        (lambda x: (x, 100, list(LEADS), ["adu"] * 12), "unknown unit"),
        (lambda x: (x, 50, list(LEADS), MV), "sampling rate"),
    ],
)
def test_unusable_recordings_are_refused(change, message):
    with pytest.raises(UnusableECG, match=message):
        prepare(*change(synthetic_ecg("NORM", np.random.default_rng(5))))


def test_predict_cli_reports_bad_records_and_keeps_going(tmp_path, e00_onnx):
    x = synthetic_ecg("NORM", np.random.default_rng(6), fs=500)
    good = write_record(tmp_path, "good", x, fs=500)
    short = write_record(tmp_path, "short", x[:2000], fs=500)
    run = cli("ecgmi.deploy.predict", short, tmp_path / "absent.hea", good, "--model", e00_onnx)
    rows = [json.loads(line) for line in run.stdout.splitlines()]
    assert run.returncode == 1, run.stderr
    assert [r["quality"]["usable"] for r in rows] == [False, False, True]
    assert "need 10 s" in rows[0]["quality"]["errors"][0] and rows[0]["mi"] is None
    assert rows[1]["quality"]["errors"][0].startswith("unreadable")
    mi = rows[2]["mi"]
    assert rows[2]["schema"] == "ecgmi.v1" and mi["flagged"] == (mi["probability"] >= mi["thresholds"]["screen"])
    assert rows[2]["model"]["calibrated"] and len(rows[2]["model"]["sha256"]) == 64
