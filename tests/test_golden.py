import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_golden import fixtures, golden  # noqa: E402

from ecgmi.deploy.predict import MIDetector  # noqa: E402

GOLDEN = Path(__file__).parent / "golden"


def assert_close(got, want, path="$"):
    if isinstance(want, dict):
        assert set(got) == set(want), path
        for k in want:
            assert_close(got[k], want[k], f"{path}.{k}")
    elif isinstance(want, list):
        assert len(got) == len(want), path
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            assert_close(g, w, f"{path}[{i}]")
    elif isinstance(want, float):
        assert got == pytest.approx(want, abs=2e-4), path
    else:
        assert got == want, path


@pytest.mark.parametrize("name", sorted(fixtures()))
def test_shipped_model_reproduces_golden_output(name):
    """Any change to the shipped model, preprocessing or schema shows up here; rerun make_golden.py on purpose."""
    want = json.loads((GOLDEN / f"{name}.json").read_text())
    assert_close(golden(MIDetector(), fixtures()[name]), want)
