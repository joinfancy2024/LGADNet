#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the Liu et al. (2026) comparison table for the current catalog.

Liu reference input (single file, original published catalog):
    data/liu2026/CEMP_catalog.csv
    Read directly from the NADC release; uses the Liu columns
    combined_obsid, Teff, logg, FeH, CFe.

Current inputs:
    outputs/merged_uid/epochs_uid.csv.gz  (obsid -> uid)
    outputs/merged_uid/sources_uid.csv.gz (current uid parameters)

Output:
    outputs/liu_compare/liu_vs_ours_fate.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import LIU_CATALOG, LIU_COMPARE_DIR, MERGED_UID_DIR  # noqa: E402

EPOCHS_CSV = MERGED_UID_DIR / "epochs_uid.csv.gz"
SOURCES_CSV = MERGED_UID_DIR / "sources_uid.csv.gz"
DEFAULT_OUT = LIU_COMPARE_DIR / "liu_vs_ours_fate.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare-out", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # Liu+2026 original published catalog (NADC release).
    liu = pd.read_csv(
        LIU_CATALOG, usecols=["combined_obsid", "Teff", "logg", "FeH", "CFe"]
    )
    liu = liu.rename(columns={"combined_obsid": "obsid"})
    liu["obsid"] = liu["obsid"].astype("int64")
    liu = liu.drop_duplicates("obsid")
    print(f"Liu catalog rows: {len(liu)}")

    # Resolve obsid -> current uid using the current merged_uid mapping.
    want = set(liu["obsid"])
    rows = []
    for chunk in pd.read_csv(
        EPOCHS_CSV, usecols=["obsid", "uid"],
        dtype={"uid": str}, chunksize=2_000_000,
    ):
        hit = chunk[chunk["obsid"].isin(want)]
        if len(hit):
            rows.append(hit)
    obsmap = pd.concat(rows, ignore_index=True).drop_duplicates("obsid")
    print(f"obsid->uid mapped: {len(obsmap)} / {len(liu)}")

    m = liu.merge(obsmap, on="obsid", how="inner")
    n_unmatched = len(liu) - len(m)
    if n_unmatched:
        print(f"Liu obsids without current DR12 uid: {n_unmatched} (excluded from comparison)")
    assert len(m) > 0, "no matched Liu obsids"

    src = pd.read_csv(
        SOURCES_CSV,
        usecols=["uid", "LOGG", "TEFF", "C_FE", "FE_H", "is_cemp"],
        dtype={"uid": str},
    )
    m = m.merge(src, on="uid", how="left")
    assert m["FE_H"].notna().all(), "missing current parameters"
    m["fate"] = np.where(m["is_cemp"].fillna(False), "kept", "excluded")

    out = m[[
        "obsid", "uid",
        "LOGG", "TEFF", "C_FE", "FE_H",
        "logg", "Teff", "CFe", "FeH",
        "fate",
    ]].copy()
    args.compare_out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.compare_out, index=False)
    print(f"wrote {args.compare_out}  rows={len(out)}  "
          f"cemp={int(m['is_cemp'].fillna(False).sum())}")


if __name__ == "__main__":
    main()
