"""Median single-ECG CPU latency (one thread, ONNX Runtime, model only) for each experiment given.

python scripts/bench_latency.py experiments/E03_multilabel_inception [...] [--out manuscript/latency.json]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from ecgmi.deploy.predict import MIDetector


def bench(path: Path, runs: int = 300, warmup: int = 30) -> dict:
    detector = MIDetector(path / "model.onnx" if path.is_dir() else path, threads=1)
    x = (np.random.default_rng(0).normal(0, 0.3, (1, 12, 1000))).astype(np.float32)
    for _ in range(warmup):
        detector.label_probabilities(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        detector.label_probabilities(x)
        times.append((time.perf_counter() - t0) * 1000)
    size_mb = (path / "model.onnx" if path.is_dir() else path).stat().st_size / 2**20
    return {
        "median_ms": round(float(np.median(times)), 2),
        "p90_ms": round(float(np.percentile(times, 90)), 2),
        "onnx_mb": round(size_mb, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = {"cpu": platform.processor(), "cores": os.cpu_count()} | {m.name: bench(m) for m in args.models}
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
