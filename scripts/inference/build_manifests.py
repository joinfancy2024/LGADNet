#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create fixed-size inference manifests from a flat FITS directory.

The manifest files contain one FITS filename per line. No files are moved or
copied. predict_shards.py --part N reads outputs/manifests/part_NNNN.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import FITS_DIR, MANIFEST_DIR  # noqa: E402

PART_SIZE = 10_000


def main() -> int:
    if not FITS_DIR.is_dir():
        raise FileNotFoundError(f"FITS directory not found: {FITS_DIR}")

    if not MANIFEST_DIR.exists():
        MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for old in MANIFEST_DIR.glob("part_*.txt"):
        old.unlink()

    names = sorted(
        p.name for p in FITS_DIR.iterdir()
        if p.is_file() and p.name.endswith((".fits", ".fits.gz"))
    )
    n_parts = (len(names) + PART_SIZE - 1) // PART_SIZE
    for part in range(n_parts):
        chunk = names[part * PART_SIZE:(part + 1) * PART_SIZE]
        (MANIFEST_DIR / f"part_{part:04d}.txt").write_text(
            "\n".join(chunk) + "\n"
        )

    print(f"FITS files: {len(names):,}", flush=True)
    print(f"manifests: {n_parts} parts of up to {PART_SIZE:,} files", flush=True)
    print(f"output: {MANIFEST_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
