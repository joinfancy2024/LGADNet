#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the Liu et al. (2026) comparison table for the current D9_L2 catalog.

Liu reference input (single file, original published catalog):
    search_A_D9L2/liu_compare/liu2026/CEMP_catalog.csv
    Read directly from the NADC release; uses the Liu columns
    combined_obsid, Teff, logg, FeH, CFe.

Current D9_L2 inputs:
    search_A_D9L2/merged_uid/epochs_uid.csv.gz  (obsid -> uid)
    search_A_D9L2/merged_uid/sources_uid.csv.gz (current uid parameters)

Outputs:
    search_A_D9L2/liu_compare/liu_vs_ours_fate_D9L2.csv
    search_A_D9L2/liu_compare/cemp_uids_D9L2.csv
"""
from __future__ import annotations
import os

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)

LIU_CSV = SEARCH_ROOT / "liu_compare/liu2026/CEMP_catalog.csv"
EPOCHS_CSV = SEARCH_ROOT / "merged_uid/epochs_uid.csv.gz"
SOURCES_CSV = SEARCH_ROOT / "merged_uid/sources_uid.csv.gz"
DEFAULT_OUT = SEARCH_ROOT / "liu_compare/liu_vs_ours_fate_D9L2.csv"
DEFAULT_CEMP_OUT = SEARCH_ROOT / "liu_compare/cemp_uids_D9L2.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare-out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--cemp-out", type=Path, default=DEFAULT_CEMP_OUT)
    return p.parse_args()


def main() -> None:
    # Liu+2026 original published catalog (NADC release).
    liu = pd.read_csv(
        LIU_CSV, usecols=["combined_obsid", "Teff", "logg", "FeH", "CFe"]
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
    )
    m = m.merge(src, on="uid", how="left")
    assert m["FE_H"].notna().all(), "missing current D9_L2 parameters"
    m["fate"] = np.where(m["is_cemp"].fillna(False), "kept", "excluded")

    out = m[[
        "obsid", "uid",
        "LOGG", "TEFF", "C_FE", "FE_H",
        "logg", "Teff", "CFe", "FeH",
        "fate",
    ]].copy()
    args = parse_args()
    args.compare_out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.compare_out, index=False)
    print(f"wrote {args.compare_out}  rows={len(out)}  "
          f"cemp={int(m['is_cemp'].fillna(False).sum())}")

    cemp = (
        m.loc[m["is_cemp"].fillna(False), ["uid"]]
        .drop_duplicates().sort_values("uid")
    )
    cemp.to_csv(args.cemp_out, index=False)
    print(f"wrote {args.cemp_out}  rows={len(cemp)}")


if __name__ == "__main__":
    main()
