#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deduplicate merged DR12 predictions by LAMOST uid.

Reads the merged prediction table and the LAMOST spectral CSV (obsid, uid),
then aggregates repeated observations with the shared S/N^2 weighting in
scripts/utils.py.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import CSV_DIR, MERGED_DIR, MERGED_UID_DIR  # noqa: E402
from utils import PARAMS, merge_by_uid  # noqa: E402

SRC = MERGED_DIR / "dr12_predictions.csv.gz"
MAP = CSV_DIR / "lamost_dr12_snr5.csv"
OUT = MERGED_UID_DIR


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    src_out = OUT / "sources_uid.csv.gz"
    ep_out = OUT / "epochs_uid.csv.gz"
    if src_out.exists() or ep_out.exists():
        raise SystemExit("output already exists; refusing to overwrite")
    if not SRC.is_file():
        raise SystemExit(f"merged predictions not found: {SRC}")
    if not MAP.is_file():
        raise SystemExit(f"LAMOST CSV not found: {MAP}")

    cols = ["desig", "obsid", "ra", "dec", "snrg", "class"] + PARAMS
    dtypes = {
        "obsid": "int64",
        "snrg": "float32",
        "ra": "float64",
        "dec": "float64",
        **{p: "float32" for p in PARAMS},
    }
    print("reading predictions...", flush=True)
    df = pd.read_csv(SRC, usecols=cols, dtype=dtypes)
    print(f"predictions rows={len(df):,} elapsed={time.time()-t0:.1f}s", flush=True)

    print("reading uid mapping...", flush=True)
    mp = pd.read_csv(
        MAP,
        usecols=["obsid", "uid"],
        dtype={"obsid": "int64", "uid": "string"},
    )
    mp = mp.dropna(subset=["obsid", "uid"])
    n_uid = mp.groupby("obsid")["uid"].nunique()
    conflict = n_uid[n_uid > 1]
    if len(conflict):
        raise SystemExit(
            f"{len(conflict)} obsids map to multiple uids; refusing to merge"
        )
    mp = mp.drop_duplicates("obsid")
    print(f"mapping rows={len(mp):,} unique uid={mp['uid'].nunique():,}", flush=True)

    df = df.merge(mp, on="obsid", how="left", validate="many_to_one")
    miss = int(df["uid"].isna().sum())
    print(f"unmatched uid rows={miss:,}", flush=True)
    if miss:
        raise SystemExit(f"missing uid for {miss} observations; stop before dedup")
    df = df[df["uid"].notna()].reset_index(drop=True)

    print("merging by uid (S/N^2 weighted)...", flush=True)
    src, obs = merge_by_uid(df, "uid")

    src.to_csv(src_out, index=False, compression="gzip")
    obs_cols = ["obsid", "uid", "desig", "snrg", "ra", "dec", "class"] + PARAMS
    obs[[c for c in obs_cols if c in obs.columns]].to_csv(
        ep_out, index=False, compression="gzip"
    )

    emp = src[src["FE_H"] < -3.0]
    lines = [
        f"input_predictions_rows: {len(df)}",
        f"source_rows_uid: {len(src)}",
        f"epoch_rows: {len(obs)}",
        f"n_obs_gt1: {int((src['n_obs'] > 1).sum())}",
        f"class_counts: {src['class'].value_counts().to_dict()}",
        f"is_cemp_sources: {int(src['is_cemp'].sum())}",
        f"is_mp_sources: {int(src['is_mp'].sum())}",
        f"emp_feh_lt_minus3_sources: {len(emp)}",
        f"cemp_and_feh_lt_minus3_sources: {int(((src['is_cemp']) & (src['FE_H'] < -3.0)).sum())}",
        f"elapsed_seconds: {time.time()-t0:.1f}",
    ]
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
