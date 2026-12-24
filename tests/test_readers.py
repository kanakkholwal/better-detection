import base64
import json
from pathlib import Path

import numpy as np
import pytest
import wfdb

from ecgmi.deploy.predict import LEADS, prepare
from ecgmi.deploy.readers import UnreadableECG, canonical_lead, read_ecg

FIXTURES = Path(__file__).parent / "fixtures"
PTBXL = FIXTURES / "ptbxl" / "01157_hr"


def reference() -> tuple[np.ndarray, float, list[str]]:
    signal, meta = wfdb.rdsamp(str(PTBXL))
    return signal, float(meta["fs"]), [canonical_lead(n) for n in meta["sig_name"]]


def by_lead(ecg) -> np.ndarray:
    return ecg.signal[:, [ecg.leads.index(lead) for lead in LEADS]]


def assert_plausible_12_lead(ecg) -> None:
    """Real-file checks on the scored 10 s: all 12 leads, mV-scale amplitudes, Einthoven's III = II - I.

    Philips files end with a 1 mV calibration pulse per lead at 10.7 s, which breaks Einthoven there.
    """
    x = by_lead(ecg)[: int(10 * ecg.fs)]
    peak_to_peak = np.ptp(x, axis=0)
    assert set(LEADS) <= set(ecg.leads)
    assert 0.3 < np.median(peak_to_peak) < 6, f"not mV-scale: {peak_to_peak}"
    i, ii, iii = x[:, 0], x[:, 1], x[:, 2]
    assert np.sqrt(np.mean((iii - (ii - i)) ** 2)) < 0.05 * np.sqrt(np.mean(iii**2))
    assert prepare(ecg.signal, ecg.fs, ecg.leads, ["mV"] * len(ecg.leads)).shape == (12, 1000)


def test_canonical_lead_names():
    names = ["Lead I (Einthoven)", "MDC_ECG_LEAD_aVR", "v1", "DIII", "Lead aVF"]
    assert [canonical_lead(n) for n in names] == ["I", "AVR", "V1", "III", "AVF"]


def test_wfdb_fixture_reads_in_mv():
    signal, fs, leads = reference()
    ecg = read_ecg(PTBXL.with_suffix(".hea"))
    assert ecg.fs == fs == 500 and ecg.leads == leads
    np.testing.assert_allclose(ecg.signal, signal)


def test_csv_with_time_column_in_microvolts(tmp_path):
    signal, fs, leads = reference()
    t = np.arange(len(signal)) / fs
    rows = ["time," + ",".join(leads)] + [
        ",".join(f"{v:.6f}" for v in [ti, *s * 1000]) for ti, s in zip(t, signal, strict=True)
    ]
    path = tmp_path / "ecg.csv"
    path.write_text("\n".join(rows))
    ecg = read_ecg(path, units="uV")
    assert ecg.fs == 500
    np.testing.assert_allclose(by_lead(ecg), signal[:, [leads.index(lead) for lead in LEADS]], atol=1e-6)


def test_csv_without_rate_is_refused(tmp_path):
    path = tmp_path / "ecg.csv"
    path.write_text("I,II\n0.1,0.2\n")
    with pytest.raises(UnreadableECG, match="sampling rate"):
        read_ecg(path)


def test_json_any_lead_order(tmp_path):
    signal, fs, leads = reference()
    order = list(reversed(range(12)))
    doc = {"fs": fs, "units": "uV", "leads": {leads[i].lower(): (signal[:, i] * 1000).tolist() for i in order}}
    path = tmp_path / "ecg.json"
    path.write_text(json.dumps(doc))
    ecg = read_ecg(path)
    np.testing.assert_allclose(by_lead(ecg), signal[:, [leads.index(lead) for lead in LEADS]], atol=1e-9)


def test_edf_round_trip(tmp_path):
    pyedflib = pytest.importorskip("pyedflib")
    signal, fs, leads = reference()
    path = tmp_path / "ecg.edf"
    headers = [
        {
            "label": name,
            "dimension": "uV",
            "sample_frequency": fs,
            "physical_min": -10000.0,
            "physical_max": 10000.0,
            "digital_min": -32768,
            "digital_max": 32767,
        }
        for name in leads
    ]
    pyedflib.highlevel.write_edf(str(path), [s * 1000 for s in signal.T], headers)
    ecg = read_ecg(path)
    assert ecg.fs == 500
    step_mv = 20000 / 65535 / 1000
    np.testing.assert_allclose(by_lead(ecg), signal[:, [leads.index(lead) for lead in LEADS]], atol=step_mv)


def write_muse(path: Path, signal: np.ndarray, fs: float, leads: list[str], uv_per_bit: float = 4.88) -> None:
    """GE MUSE layout: median beat first, then an 8-lead rhythm strip; decimal-comma scale."""
    keep = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    lead_xml = []
    for name in keep:
        raw = np.round(signal[:, leads.index(name)] * 1000 / uv_per_bit).astype("<i2")
        lead_xml.append(
            f"<LeadData><LeadID>{name}</LeadID><LeadAmplitudeUnitsPerBit>{str(uv_per_bit).replace('.', ',')}"
            f"</LeadAmplitudeUnitsPerBit><LeadAmplitudeUnits>MICROVOLTS</LeadAmplitudeUnits>"
            f"<WaveFormData>{base64.b64encode(raw.tobytes()).decode()}</WaveFormData></LeadData>"
        )
    median = "<Waveform><WaveformType>Median</WaveformType><SampleBase>500</SampleBase></Waveform>"
    rhythm = (
        f"<Waveform><WaveformType>Rhythm</WaveformType><SampleBase>{int(fs)}</SampleBase>{''.join(lead_xml)}</Waveform>"
    )
    path.write_text(f'<?xml version="1.0" encoding="ISO-8859-1"?><RestingECG>{median}{rhythm}</RestingECG>')


def test_muse_xml_rhythm_strip_and_derived_limb_leads(tmp_path):
    signal, fs, leads = reference()
    path = tmp_path / "muse.xml"
    write_muse(path, signal, fs, leads)
    ecg = read_ecg(path)
    assert ecg.source == "muse_xml" and ecg.fs == 500 and any("derived" in n for n in ecg.notes)
    want = signal[:, [leads.index(lead) for lead in LEADS]]
    # Derived leads carry the rounding of two stored leads.
    np.testing.assert_allclose(by_lead(ecg), want, atol=2 * 4.88e-3)


def test_real_dicom_sample():
    pytest.importorskip("pydicom")
    from pydicom.data import get_testdata_file

    ecg = read_ecg(get_testdata_file("waveform_ecg.dcm"))
    assert ecg.source == "dicom" and ecg.fs == 1000 and len(ecg.leads) == 12
    assert_plausible_12_lead(ecg)


@pytest.mark.parametrize("name", ["philips_1_03.xml", "philips_1_04_demo.xml"])
def test_real_philips_samples(name):
    pytest.importorskip("sierraecg")
    ecg = read_ecg(FIXTURES / "philips" / name)
    assert ecg.source == "philips_xml" and ecg.fs == 500
    assert_plausible_12_lead(ecg)


def test_unknown_file_is_refused(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"\0" * 200)
    with pytest.raises(UnreadableECG, match="unsupported"):
        read_ecg(path)
