"""Download the public billing datasets used for external validation (see docs/dataset_sources.md).

Files go to data/external/ (git-ignored). SHA-256 checksums are verified against the values
recorded when the experiments were run.

Usage:
    python scripts/download_external.py            # FOCUS 100k sample + Microsoft FOCUS example (~215 MB)
    python scripts/download_external.py --full     # also the full FOCUS sample (~500 MB gzip, ~4 GB CSV)
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "external"
DATASETS = {
    "focus_sample_100000.csv.gz": (
        "https://raw.githubusercontent.com/FinOps-Open-Cost-and-Usage-Spec/FOCUS-Sample-Data/main/FOCUS-1.0/focus_sample_100000.csv.gz",
        "76e9158659d40cdef0fecfe6fbc8b874a438ef9fb440205b9190ed1600bf6f8a",
    ),
    "ms_EA-Cost-FOCUS_1.0.csv": (
        "https://media.githubusercontent.com/media/microsoft/finops-toolkit/dev/src/open-data/dataset-examples/EA-Cost-FOCUS_1.0.csv",
        "9b192e205da384caecb627e8a4281a0229195d96a8be24bce66057b25c6a8603",
    ),
}
FULL = {
    "focus_data_table.csv.gz": (
        "https://media.githubusercontent.com/media/FinOps-Open-Cost-and-Usage-Spec/FOCUS-Sample-Data/main/FOCUS-1.0/focus_data_table.csv.gz",
        "c198cda74cbde4b11b9be289815bda7e9ac62042f1d023ad9bc8fbf7bff1018c",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in {**DATASETS, **(FULL if args.full else {})}.items():
        path = OUT / name
        if not path.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(url, path)
        digest = sha256(path)
        status = "OK" if digest == expected else f"CHECKSUM CHANGED (got {digest})"
        print(f"{name}: {path.stat().st_size / 1e6:.1f} MB  sha256 {status}")


if __name__ == "__main__":
    main()
