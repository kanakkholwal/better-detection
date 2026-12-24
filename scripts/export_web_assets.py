"""Copy the shipped ONNX model into web/public with its metadata as model.json for the browser app.

python scripts/export_web_assets.py [--model ecgmi/deploy/model.onnx]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import onnxruntime as ort

from ecgmi.deploy.predict import DEFAULT_MODEL, MIDetector

PUBLIC = Path(__file__).resolve().parents[1] / "web" / "public"


def metadata(path: Path) -> dict:
    """Same defaults as MIDetector; onnxruntime-web does not expose custom metadata."""
    detector = MIDetector(path)
    raw = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
    return {
        "task": detector.task,
        "model_id": detector.model_id,
        "normalization": raw.get("normalization"),
        "labels": detector.labels,
        "thresholds": detector.thresholds,
        "calibration": json.loads(raw["calibration"]) if "calibration" in raw else None,
        "val_prevalence": detector.val_prevalence,
        "sha256": detector.sha256,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = ap.parse_args()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.model, PUBLIC / "model.onnx")
    meta = metadata(PUBLIC / "model.onnx")
    (PUBLIC / "model.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{PUBLIC / 'model.onnx'} sha256={meta['sha256']}")


if __name__ == "__main__":
    main()
