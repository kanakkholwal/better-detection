import io
import json
import zipfile
from pathlib import Path

import pytest
import wfdb
from fastapi.testclient import TestClient

from ecgmi.api import app

PTBXL = Path(__file__).parent / "fixtures" / "ptbxl"
GOLDEN = Path(__file__).parent / "golden"
client = TestClient(app)


def wfdb_files(record: str) -> list[tuple]:
    return [("files", (f"{record}{ext}", (PTBXL / f"{record}{ext}").read_bytes())) for ext in (".hea", ".dat")]


def test_health_and_model():
    assert client.get("/v1/health").json()["status"] == "ok"
    info = client.get("/v1/model").json()
    assert info["labels"][0] == "MI" and set(info["thresholds"]) == {"screen", "balanced", "rule_in"}


def test_wfdb_pair_matches_golden():
    r = client.post("/v1/analyze", files=wfdb_files("01157_hr"))
    assert r.status_code == 200, r.text
    got, want = r.json(), json.loads((GOLDEN / "01157_hr.json").read_text())
    assert got["mi"]["probability"] == pytest.approx(want["mi"]["probability"], abs=2e-4)
    assert got["mi"]["tier"] == want["mi"]["tier"] and got["request_id"]


def test_zip_and_philips_xml():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in (f[1][:2] for f in wfdb_files("00009_hr")):
            z.writestr(f"nested/dir/{name}", data)
    r = client.post("/v1/analyze", files=[("files", ("ecg.zip", buf.getvalue()))])
    assert r.status_code == 200 and r.json()["mi"]["tier"] == "unlikely"
    xml = (Path(__file__).parent / "fixtures" / "philips" / "philips_1_04_demo.xml").read_bytes()
    r = client.post("/v1/analyze", files=[("files", ("../../evil.xml", xml))])
    assert r.status_code == 200 and r.json()["input"]["format"] == "philips_xml"


def test_json_body_any_lead_order_and_units():
    signal, meta = wfdb.rdsamp(str(PTBXL / "00271_hr"))
    leads = {name: (signal[:, i] * 1000).tolist() for i, name in reversed(list(enumerate(meta["sig_name"])))}
    r = client.post("/v1/analyze/json", json={"fs": 500, "units": "uV", "leads": leads})
    want = json.loads((GOLDEN / "00271_hr.json").read_text())
    assert r.status_code == 200, r.text
    assert r.json()["mi"]["probability"] == pytest.approx(want["mi"]["probability"], abs=2e-4)


def test_bad_inputs_are_refused_not_scored():
    assert client.post("/v1/analyze", files=[("files", ("x.exe", b"MZ"))]).status_code == 415
    r = client.post("/v1/analyze/json", json={"fs": 500, "leads": {"I": [0.0] * 10, "II": [0.0] * 9}})
    assert r.status_code == 422
    short = client.post(
        "/v1/analyze/json",
        json={"fs": 500, "leads": {lead: [0.1, 0.2] * 100 for lead in ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]}},
    ).json()
    assert short["quality"]["usable"] is False and short["mi"] is None
