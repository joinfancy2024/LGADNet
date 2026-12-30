#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build labelled MP source table from merged D9_L2 candidate-A predictions.

Input:
  search_A_D9L2/merged_uid/sources_uid.csv.gz
  search_A_D9L2/lamost_lrs/table4_lamost_mp_uid_labels.csv.gz
Output:
  search_A_D9L2/merged_uid/mp_sources_uid_feh_lt_m1.csv.gz
"""
import os
from pathlib import Path
import pandas as pd

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
SRC = SEARCH_ROOT / "merged_uid/sources_uid.csv.gz"
T4 = SEARCH_ROOT / "lamost_lrs/table4_lamost_mp_uid_labels.csv.gz"
OUT = SEARCH_ROOT / "merged_uid/mp_sources_uid_feh_lt_m1.csv.gz"
SUMMARY = SEARCH_ROOT / "merged_uid/mp_sources_uid_feh_lt_m1_summary.txt"


def main():
    pieces = []
    for ch in pd.read_csv(SRC, chunksize=500_000, dtype={"uid": str}):
        m = ch[ch["is_mp"]]
        if len(m):
            pieces.append(m)
    mp = pd.concat(pieces, ignore_index=True)
    print(f"MP rows (is_mp): {len(mp):,}", flush=True)

    t4 = pd.read_csv(T4, usecols=["uid", "FE_H", "n_obs_lamost"], dtype={"uid": str})
    t4 = t4.rename(columns={"FE_H": "lamost_feh", "n_obs_lamost": "lamost_n_obs"})
    mp = mp.merge(t4, on="uid", how="left", validate="many_to_one")
    matched = mp["lamost_feh"].notna()
    # feh_ge_m1: 1 if LAMOST merged feh >= -1, 0 if < -1, blank/NaN if no LAMOST match
    mp["feh_ge_m1"] = pd.Series(pd.NA, index=mp.index, dtype="Int8")
    mp.loc[matched, "feh_ge_m1"] = (
        (mp.loc[matched, "lamost_feh"] >= -1.0).astype("int8")
    )

    mp.to_csv(OUT, index=False, compression="gzip")

    lines = [
        f"output_rows: {len(mp):,}",
        f"mp_rows: {len(mp):,}",
        f"is_cemp_1: {int((mp.is_cemp == 1).sum()):,}",
        f"is_cemp_0: {int((mp.is_cemp == 0).sum()):,}",
        f"lamost_matched_rows: {int(matched.sum()):,}",
        f"feh_ge_m1_1: {int((mp.feh_ge_m1 == 1).sum()):,}",
        f"feh_ge_m1_0: {int((mp.feh_ge_m1 == 0).sum()):,}",
        f"lamost_unmatched_rows: {int((~matched).sum()):,}",
        f"columns: {','.join(mp.columns)}",
    ]
    SUMMARY.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(mp.head(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
