#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deduplicate new D9_L2 DR12 predictions by LAMOST uid (paper caliber).

Reuses the existing S/N^2 weighted merge implementation in
helpers/merge_by_uid.py.  obsid -> uid mapping is read through the
search_A_D9L2 shortcut to catalog_clean/merged_uid/epochs_uid.csv.gz.
"""
from __future__ import annotations
import os

import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
SRC = SEARCH_ROOT / "merged/A_D9L2_dr12_predictions.csv.gz"
MAP = SEARCH_ROOT / "merged_uid/epochs_uid_source.csv.gz"
OUT = SEARCH_ROOT / "merged_uid"
PARAMS = ["LOGG", "TEFF", "C_FE", "FE_H"]


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    src_out = OUT / "sources_uid.csv.gz"
    ep_out = OUT / "epochs_uid.csv.gz"
    summary = OUT / "dedup_summary.txt"
    if src_out.exists() or ep_out.exists():
        raise SystemExit("output already exists; refusing to overwrite")

    spec = importlib.util.spec_from_file_location(
        "merge_uid", SCRIPTS_ROOT / "helpers/merge_by_uid.py"
    )
    mu = importlib.util.module_from_spec(spec)
    sys.modules["merge_uid"] = mu
    spec.loader.exec_module(mu)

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
    mp = mp.drop_duplicates("obsid")
    print(f"mapping rows={len(mp):,} unique uid={mp['uid'].nunique():,}", flush=True)

    df = df.merge(mp, on="obsid", how="left", validate="many_to_one")
    miss = int(df["uid"].isna().sum())
    print(f"unmatched uid rows={miss:,}", flush=True)
    if miss:
        raise SystemExit(f"missing uid for {miss} observations; stop before dedup")
    df = df[df["uid"].notna()].reset_index(drop=True)

    print("merging by uid (S/N^2 weighted)...", flush=True)
    src, obs = mu.merge(df, "uid")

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
        f"epoch_inconsistent_sources: {int((src['flag'] == 'epoch_inconsistent').sum())}",
        f"elapsed_seconds: {time.time()-t0:.1f}",
    ]
    summary.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
