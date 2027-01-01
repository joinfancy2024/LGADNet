#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge all DR12 streaming prediction parts.

No filtering, no deduplication: concatenate all successful data rows in
sorted part order.  Files ending in ``_failed.csv.gz`` are excluded because
their header contains only the failure columns.
"""
from __future__ import annotations

import gzip
import os
import sys
import time
from pathlib import Path

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import MERGED_DIR, STREAM_DIR  # noqa: E402

STREAM = STREAM_DIR
OUTDIR = MERGED_DIR
OUT = OUTDIR / "dr12_predictions.csv.gz"
SUMMARY = OUTDIR / "merge_summary.txt"
CHUNK = 8 * 1024 * 1024


def main() -> None:
    if not STREAM.is_dir():
        raise SystemExit(f"stream directory not found: {STREAM}")
    parts = sorted(
        p for p in STREAM.glob("*.csv.gz")
        if not p.name.endswith("_failed.csv.gz")
    )
    if not parts:
        raise SystemExit(f"no parts found under {STREAM}")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise SystemExit(f"output already exists: {OUT}")
    tmp = OUT.with_name(OUT.name + ".tmp")
    if tmp.exists():
        raise SystemExit(f"temporary output already exists: {tmp}")

    t0 = time.time()
    total_rows = 0
    total_bytes = 0
    with gzip.open(parts[0], "rb") as f:
        header = f.readline()
    if not header:
        raise SystemExit(f"empty first part: {parts[0]}")

    with gzip.open(tmp, "wb", compresslevel=6) as out:
        out.write(header)
        for idx, p in enumerate(parts, 1):
            with gzip.open(p, "rb") as f:
                h = f.readline()
                if h != header:
                    raise SystemExit(f"header mismatch in {p}")
                last = b""
                while True:
                    chunk = f.read(CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    total_bytes += len(chunk)
                    total_rows += chunk.count(b"\n")
                    last = chunk[-1:]
                if last and last != b"\n":
                    out.write(b"\n")
                    total_rows += 1
            if idx % 100 == 0 or idx == len(parts):
                print(f"{idx}/{len(parts)} parts, rows={total_rows:,}, "
                      f"elapsed={time.time()-t0:.1f}s", flush=True)

    os.replace(tmp, OUT)
    elapsed = time.time() - t0
    text = (
        f"output: {OUT}\n"
        f"parts: {len(parts)}\n"
        f"data_rows: {total_rows}\n"
        f"uncompressed_data_bytes: {total_bytes}\n"
        f"compressed_size_bytes: {OUT.stat().st_size}\n"
        f"elapsed_seconds: {elapsed:.1f}\n"
        f"columns: {header.decode('utf-8').strip()}\n"
    )
    SUMMARY.write_text(text)
    print(text, flush=True)
    print("MERGE_DONE", flush=True)


if __name__ == "__main__":
    main()
