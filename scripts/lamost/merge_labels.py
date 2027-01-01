#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge LAMOST low-resolution labels by uid and build the MP source table.

Uses the same S/N^2 weighting as utils.merge_by_uid:
    snr = clip(snrg, 1.0, None)
    w   = snr^2
    weighted_mean = sum(w * x) / sum(w)
Input : outputs/lamost_lrs/lamost_lrs_stellar_by_mp_uid.csv.gz
        outputs/merged_uid/sources_uid.csv.gz
Output: outputs/lamost_lrs/lamost_mp_uid_labels.csv.gz
        outputs/merged_uid/mp_sources_uid.csv.gz
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import LAMOST_LRS_DIR, MERGED_UID_DIR  # noqa: E402
from utils import snr_weighted_group_stats  # noqa: E402

SRC = LAMOST_LRS_DIR / "lamost_lrs_stellar_by_mp_uid.csv.gz"
OUT = LAMOST_LRS_DIR / "lamost_mp_uid_labels.csv.gz"
SRC_UID = MERGED_UID_DIR / "sources_uid.csv.gz"
MP_OUT = MERGED_UID_DIR / "mp_sources_uid.csv.gz"

LAMOST_PARAMS = ["teff", "logg", "feh"]


def main():
    d = pd.read_csv(SRC, dtype={"uid": str})
    print(f"input rows={len(d):,}, unique uid={d.uid.nunique():,}", flush=True)
    n_dup = int(d["obsid"].duplicated().sum())
    if n_dup:
        raise SystemExit(f"duplicated obsid rows: {n_dup}")
    # Only rows with finite values in all three labels and finite snr
    stats = snr_weighted_group_stats(d, "uid", LAMOST_PARAMS)
    d = stats["df"]
    rep_idx = stats["rep_idx"]
    out = pd.DataFrame({
        "uid": stats["group_keys"],
        "n_obs_lamost": stats["counts"],
        "snrg_max": stats["snr_max"],
        "snrg_mean": stats["snr_mean"],
        "rep_obsid": d["obsid"].to_numpy()[rep_idx],
        "ra": d["ra"].to_numpy()[rep_idx],
        "dec": d["dec"].to_numpy()[rep_idx],
        "subclass_rep": d["subclass"].to_numpy()[rep_idx],
        "LOGG": stats["mean"][:, 1],
        "TEFF": stats["mean"][:, 0],
        "FE_H": stats["mean"][:, 2],
    })
    out.to_csv(OUT, index=False, compression="gzip")
    lines = [
        f"input_rows: {len(d):,}",
        f"input_unique_uid: {d.uid.nunique():,}",
        f"output_rows_uid: {len(out):,}",
        f"weight_rule: snr = clip(snrg, 1, None); w = snr^2; weighted mean per uid",
        f"n_obs_gt1: {int((out.n_obs_lamost > 1).sum()):,}",
        f"FE_H_min: {out.FE_H.min():.6f}",
        f"FE_H_median: {out.FE_H.median():.6f}",
        f"FE_H_max: {out.FE_H.max():.6f}",
        f"FE_H_gt_-1: {int((out.FE_H > -1).sum()):,}",
        f"FE_H_ge_-1: {int((out.FE_H >= -1).sum()):,}",
    ]
    print("\n".join(lines), flush=True)
    print(out.head(3).to_string(), flush=True)

    pieces = []
    for ch in pd.read_csv(SRC_UID, chunksize=500_000, dtype={"uid": str}):
        m = ch[ch["is_mp"]]
        if len(m):
            pieces.append(m)
    mp = pd.concat(pieces, ignore_index=True)
    print(f"MP rows (is_mp): {len(mp):,}", flush=True)

    t4 = out[["uid", "FE_H", "n_obs_lamost"]].rename(
        columns={"FE_H": "lamost_feh", "n_obs_lamost": "lamost_n_obs"}
    )
    mp = mp.merge(t4, on="uid", how="left", validate="many_to_one")
    matched = mp["lamost_feh"].notna()
    mp["feh_ge_m1"] = pd.Series(pd.NA, index=mp.index, dtype="Int8")
    mp.loc[matched, "feh_ge_m1"] = (
        (mp.loc[matched, "lamost_feh"] >= -1.0).astype("int8")
    )
    mp.to_csv(MP_OUT, index=False, compression="gzip")

    mp_lines = [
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
    print("\n".join(mp_lines), flush=True)
    print(mp.head(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
