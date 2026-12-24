"""Download PhysioNet Challenge 2021 subsets used for external validation (headers, then signals).

python scripts/download_external.py OUT_DIR [--datasets ptb cpsc_2018_extra ningbo]
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet.org/files/challenge-2021/1.0.3/training"
DATASETS = ("ptb", "cpsc_2018_extra", "ningbo")
WORKERS = 8


def fetch(url: str, dest: Path, tries: int = 4) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)


def groups(dataset: str) -> list[str]:
    """Group folders (g1, g2, ...) from the directory index; there is no top-level RECORDS file."""
    with urllib.request.urlopen(f"{BASE}/{dataset}/", timeout=60) as r:
        names = set(re.findall(r'href="(g\d+)/"', r.read().decode()))
    return sorted(names, key=lambda g: int(g[1:]))


def download(dataset: str, out: Path) -> None:
    records = []
    for group in groups(dataset):
        with urllib.request.urlopen(f"{BASE}/{dataset}/{group}/RECORDS", timeout=60) as r:
            records += [f"{group}/{name.strip()}" for name in r.read().decode().splitlines() if name.strip()]
    print(f"[{dataset}] {len(records)} records", flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        for ext in (".hea", ".mat"):
            jobs = [
                pool.submit(fetch, f"{BASE}/{dataset}/{rec}{ext}", out / dataset / f"{rec}{ext}") for rec in records
            ]
            for i, job in enumerate(jobs, 1):
                job.result()
                if i % 2000 == 0 or i == len(jobs):
                    print(f"[{dataset}] {ext} {i}/{len(jobs)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    args = ap.parse_args()
    for dataset in args.datasets:
        download(dataset, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
