"""Write tests/golden/*.json: the shipped model's ecgmi.v1 output for each real fixture file.

python scripts/make_golden.py    (rerun after changing ecgmi/deploy/model.onnx, then review the diff)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydicom.data import get_testdata_file

from ecgmi.deploy.predict import MIDetector

TESTS = Path(__file__).resolve().parents[1] / "tests"


def fixtures() -> dict[str, Path]:
    ptbxl, philips = TESTS / "fixtures" / "ptbxl", TESTS / "fixtures" / "philips"
    files = {p.stem: p for p in sorted(ptbxl.glob("*.hea"))}
    files |= {p.stem: p for p in sorted(philips.glob("*.xml"))}
    files["dicom_waveform_ecg"] = Path(get_testdata_file("waveform_ecg.dcm"))
    return files


def golden(detector: MIDetector, path: Path) -> dict:
    result = detector.analyze_file(path)
    result["input"].pop("file")
    return result


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    detector = MIDetector()
    out = TESTS / "golden"
    out.mkdir(exist_ok=True)
    for name, path in fixtures().items():
        (out / f"{name}.json").write_text(json.dumps(golden(detector, path), indent=2) + "\n")
        print(name)


if __name__ == "__main__":
    main()
