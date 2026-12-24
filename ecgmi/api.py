"""HTTP API returning ecgmi.v1 JSON. Research use only.

uvicorn ecgmi.api:app --host 0.0.0.0 --port 8000     (ECGMI_MODEL=path.onnx to override the shipped model)
"""

from __future__ import annotations

import os
import tempfile
import uuid
import zipfile
from pathlib import Path, PurePath
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from .deploy.predict import DEFAULT_MODEL, MIDetector
from .deploy.readers import Ecg, UnreadableECG, canonical_lead, complete_limb_leads, to_mv

MAX_UPLOAD_BYTES = int(os.environ.get("ECGMI_MAX_UPLOAD_MB", "20")) * 1024 * 1024
ALLOWED_SUFFIXES = {".hea", ".dat", ".mat", ".csv", ".tsv", ".txt", ".json", ".edf", ".bdf", ".dcm", ".xml", ""}

detector = MIDetector(os.environ.get("ECGMI_MODEL", DEFAULT_MODEL))
app = FastAPI(title="ecgmi", version="0.2.0", description=__doc__)
OperatingPoint = Literal["screen", "balanced"]
Prevalence = Annotated[float | None, Query(gt=0, lt=1, description="also report P(MI) re-weighted to this prior")]


class JsonEcg(BaseModel):
    fs: float = Field(gt=0, examples=[500])
    units: str = Field("mV", examples=["mV", "uV"])
    leads: dict[str, list[float]] = Field(description="lead name -> samples; at least 10 s; any order")


def _with_request_id(result: dict) -> dict:
    return {"request_id": str(uuid.uuid4()), **result}


@app.get("/v1/health")
def health() -> dict:
    return {"status": "ok", "model": detector.model_id}


@app.get("/v1/model")
def model() -> dict:
    return detector.model_info() | {"labels": detector.labels, "thresholds": detector.thresholds}


def _save_uploads(files: list[UploadFile], folder: Path) -> list[Path]:
    """Writes uploads (or one zip's members) flat into folder; rejects path tricks and oversize bodies."""
    saved, total = [], 0
    for upload in files:
        data = upload.file.read(MAX_UPLOAD_BYTES + 1)
        total += len(data)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"upload larger than {MAX_UPLOAD_BYTES // 2**20} MB")
        name = PurePath(upload.filename or "upload").name
        if name.lower().endswith(".zip"):
            zpath = folder / "upload.zip"
            zpath.write_bytes(data)
            with zipfile.ZipFile(zpath) as z:
                members = [m for m in z.infolist() if not m.is_dir()]
                if sum(m.file_size for m in members) > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "zip expands beyond the upload limit")
                for m in members:
                    target = folder / PurePath(m.filename).name
                    target.write_bytes(z.read(m))
                    saved.append(target)
            zpath.unlink()
            continue
        if PurePath(name).suffix.lower() not in ALLOWED_SUFFIXES:
            raise HTTPException(415, f"unsupported file type: {name}")
        (folder / name).write_bytes(data)
        saved.append(folder / name)
    return saved


def _primary(paths: list[Path]) -> Path:
    """The file to read: a WFDB header if present, else the single non-signal file."""
    headers = [p for p in paths if p.suffix.lower() == ".hea"]
    if len(headers) == 1:
        return headers[0]
    others = [p for p in paths if p.suffix.lower() not in (".dat", ".mat")]
    if len(others) != 1:
        raise HTTPException(422, "send one ECG: a single file, or a WFDB .hea with its signal file")
    return others[0]


@app.post("/v1/analyze")
def analyze_upload(
    files: Annotated[list[UploadFile], File(description="one ECG file, a WFDB .hea + .dat pair, or a zip of either")],
    operating_point: OperatingPoint = "screen",
    prevalence: Prevalence = None,
    fs: Annotated[float | None, Query(gt=0, description="CSV without a time column")] = None,
    units: Annotated[str, Query(description="CSV only")] = "mV",
) -> dict:
    with tempfile.TemporaryDirectory(prefix="ecgmi-") as tmp:
        path = _primary(_save_uploads(files, Path(tmp)))
        result = detector.analyze_file(path, fs=fs, units=units, operating_point=operating_point, prevalence=prevalence)
    result["input"]["file"] = path.name
    return _with_request_id(result)


@app.post("/v1/analyze/json")
def analyze_json(body: JsonEcg, operating_point: OperatingPoint = "screen", prevalence: Prevalence = None) -> dict:
    lengths = {len(v) for v in body.leads.values()}
    if len(lengths) != 1:
        raise HTTPException(422, "all leads must have the same number of samples")
    try:
        scale = to_mv(body.units)
    except UnreadableECG as e:
        raise HTTPException(422, str(e)) from None
    signal = np.column_stack([np.asarray(v, dtype=np.float64) for v in body.leads.values()]) * scale
    ecg = complete_limb_leads(Ecg(signal, body.fs, [canonical_lead(k) for k in body.leads], "json"))
    return _with_request_id(detector.analyze(ecg, operating_point=operating_point, prevalence=prevalence))
