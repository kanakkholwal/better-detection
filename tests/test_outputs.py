from pathlib import Path

import numpy as np
import pytest

from ecgmi.deploy.export import fit_platt, threshold_at_sensitivity, threshold_at_specificity
from ecgmi.deploy.predict import LEADS, MIDetector, quality_warnings
from ecgmi.deploy.readers import read_ecg

PTBXL = Path(__file__).parent / "fixtures" / "ptbxl"


def test_platt_recovers_scale_and_offset():
    rng = np.random.default_rng(0)
    true_logit = rng.normal(0, 2, 20000)
    y = (rng.uniform(size=true_logit.size) < 1 / (1 + np.exp(-true_logit))).astype(float)
    # What pos_weight does: inflate and shift; the fit must map back to a=1/3, b=-1.1/3.
    a, b = fit_platt(y, true_logit * 3 + 1.1)
    assert a == pytest.approx(1 / 3, rel=0.05) and b == pytest.approx(-1.1 / 3, abs=0.05)


def test_thresholds_hit_their_targets():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=5000) < 0.3).astype(int)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    t_sens = threshold_at_sensitivity(y, p, 0.95)
    t_spec = threshold_at_specificity(y, p, 0.95)
    assert (p[y == 1] >= t_sens).mean() >= 0.95 > (p[y == 1] >= np.nextafter(t_sens, 1)).mean()
    assert (p[y == 0] >= t_spec).mean() <= 0.05 < (p[y == 0] >= np.nextafter(t_spec, 0) - 1e-6).mean()


def test_tiers_follow_thresholds_and_prevalence_reweights(e00_onnx):
    detector = MIDetector(e00_onnx)
    t = detector.thresholds
    assert t["screen"] <= t["balanced"] <= t["rule_in"]
    assert [detector.tier(v) for v in (t["rule_in"], t["screen"], t["screen"] - 1e-6)] == [
        "likely",
        "possible",
        "unlikely",
    ]
    result = detector.analyze_file(PTBXL / "00009_hr.hea", prevalence=detector.val_prevalence)
    assert result["mi"]["probability_at_prevalence"]["probability"] == pytest.approx(
        result["mi"]["probability"], abs=1e-4
    )
    lower = detector.analyze_file(PTBXL / "00009_hr.hea", prevalence=0.05)["mi"]["probability_at_prevalence"]
    assert lower["probability"] < result["mi"]["probability"]


def ordered(record: str) -> np.ndarray:
    ecg = read_ecg(PTBXL / f"{record}.hea")
    return ecg.signal[:5000, [ecg.leads.index(lead) for lead in LEADS]]


def warnings_for(raw: np.ndarray) -> list[str]:
    from ecgmi.deploy.predict import prepare

    return quality_warnings(prepare(raw, 500, list(LEADS), ["mV"] * 12), raw)


@pytest.mark.parametrize("record", ["00009_hr", "00271_hr", "01157_hr"])
def test_clean_recordings_get_no_warnings(record):
    assert warnings_for(ordered(record)) == []


def test_quality_warnings_catch_units_clipping_and_arm_swap():
    raw = ordered("00009_hr")
    assert "check units" in warnings_for(raw * 1000)[0]
    assert any("clipped" in w for w in warnings_for(np.clip(raw, None, np.quantile(raw, 0.9, axis=0))))
    # LA/RA swap: I inverts, II and III exchange, aVR and aVL exchange. 00271 has an upright aVL.
    raw = ordered("00271_hr")
    swapped = raw.copy()
    swapped[:, 0] = -raw[:, 0]
    swapped[:, [1, 2]] = raw[:, [2, 1]]
    swapped[:, [3, 4]] = raw[:, [4, 3]]
    assert any("electrode swap" in w for w in warnings_for(swapped))


def test_result_schema_for_every_real_fixture_format(e00_onnx):
    from pydicom.data import get_testdata_file

    detector = MIDetector(e00_onnx)
    files = [
        PTBXL / "01157_hr.hea",
        Path(__file__).parent / "fixtures" / "philips" / "philips_1_04_demo.xml",
        get_testdata_file("waveform_ecg.dcm"),
    ]
    for f in files:
        r = detector.analyze_file(f)
        assert r["quality"]["usable"], (f, r["quality"])
        assert set(r) == {"schema", "input", "quality", "mi", "location", "differential", "model", "disclaimer"}
        assert r["mi"]["tier"] in ("likely", "possible", "unlikely") and 0 <= r["mi"]["probability"] <= 1
