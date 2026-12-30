#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge repeated observations by LAMOST uid, using S/N^2 weighting.

The merge key is the official LAMOST uid (instead of DESIG). The output
contains one source-level table and one observation-level table:
  - weight w = (S/N)^2;
  - is_mp / is_cemp are recomputed after merging;
  - n_obs, cfe_spread, n_cemp_epoch, flag and rep_obsid are retained.

The uid mapping comes from the DR12 v1.0 low-resolution catalogue used for
the spectral download. Set LGADNET_ROOT (and optionally LGADNET_DR12_CATALOG)
to point to the data directory.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
CAT = Path(os.environ.get(
    "LGADNET_DR12_CATALOG", BASE / "dr12_v1.0_LRS_catalogue.csv.gz"
))
PRED = Path(__file__).with_name("dr12_predict_meta.py")
PARAMS = ["LOGG", "TEFF", "C_FE", "FE_H"]

spec = importlib.util.spec_from_file_location("pred_mod", str(PRED))
pred = importlib.util.module_from_spec(spec)
sys.modules["pred_mod"] = pred
spec.loader.exec_module(pred)


def load_stream():
    paths = [p for p in sorted(glob.glob(str(BASE / "stream" / "*.csv.gz"))) if "_failed" not in p]
    print(f"Read {len(paths)} stream shards", flush=True)
    cols = ["desig", "obsid", "ra", "dec", "snrg", "class"] + PARAMS
    frames = []
    for i, f in enumerate(paths):
        d = pd.read_csv(f, usecols=lambda c: c in cols,
                        dtype={"obsid": "int64", "snrg": "float32",
                               "ra": "float64", "dec": "float64",
                               **{p: "float32" for p in PARAMS}})
        frames.append(d)
        if (i + 1) % 200 == 0:
            print(f"  read {i+1}/{len(paths)} shards", flush=True)
    return pd.concat(frames, ignore_index=True)


def merge(df: pd.DataFrame, key: str):
    n = len(df)
    snr = np.clip(df["snrg"].to_numpy(dtype=np.float64), 1.0, None)
    X = np.column_stack([df[p].to_numpy(dtype=np.float64) for p in PARAMS])
    cemp_epoch = (df["class"].to_numpy() == "cemp")

    ok = np.isfinite(X).all(axis=1) & np.isfinite(snr)
    if not ok.all():
        print(f"  drop invalid parameter rows: {int((~ok).sum()):,}", flush=True)
        X, snr, cemp_epoch = X[ok], snr[ok], cemp_epoch[ok]
        df = df.loc[ok].reset_index(drop=True)
        n = len(df)

    w = snr ** 2
    codes, _ = pd.factorize(df[key], sort=False)
    order = np.argsort(codes, kind="stable")
    c = codes[order]
    starts = np.r_[0, np.nonzero(np.diff(c))[0] + 1]
    counts = np.diff(np.r_[starts, n])

    Xs, ws = X[order], w[order]
    snrs = snr[order]
    ce = cemp_epoch[order]
    oids = df["obsid"].to_numpy()[order]
    ras = df["ra"].to_numpy()[order]
    decs = df["dec"].to_numpy()[order]

    def gsum(arr):
        return np.add.reduceat(arr, starts, axis=0)

    W = gsum(ws)
    mean = gsum(ws[:, None] * Xs) / W[:, None]
    snr_max = np.maximum.reduceat(snrs, starts)
    snr_mean = gsum(snrs) / counts
    n_cemp = gsum(ce.astype(np.float64))
    cfe = Xs[:, 2]
    cfe_spread = np.maximum.reduceat(cfe, starts) - np.minimum.reduceat(cfe, starts)

    gidx = np.repeat(np.arange(len(starts)), counts)
    wmax = np.maximum.reduceat(ws, starts)
    cand = np.flatnonzero(ws == wmax[gidx])
    first = cand[np.r_[True, gidx[cand][1:] != gidx[cand][:-1]]]
    rep_obsid = oids[first]
    rep_ra, rep_dec = ras[first], decs[first]

    out = pd.DataFrame({
        key: df[key].to_numpy()[order][starts],
        "n_obs": counts,
        "snr_max": snr_max,
        "snr_mean": snr_mean,
        "LOGG": mean[:, 0], "TEFF": mean[:, 1], "C_FE": mean[:, 2], "FE_H": mean[:, 3],
        "cfe_spread": cfe_spread,
        "n_cemp_epoch": n_cemp.astype(np.int64),
        "rep_obsid": rep_obsid,
        "ra": rep_ra, "dec": rep_dec,
    })
    if "designation" in df.columns:
        out["designation"] = df["designation"].to_numpy()[order][starts]
    out["flag"] = np.where((out.n_obs == 1) | (out.n_cemp_epoch == 0) | (out.n_cemp_epoch == out.n_obs),
                           "consistent", "epoch_inconsistent")
    out = pred.classify_predictions(out)
    return out, df


def main():
    out_dir = BASE / "merged_uid"
    out_dir.mkdir(exist_ok=True)

    df = load_stream()
    print(f"spectra {len(df):,}", flush=True)

    print("read catalogue for obsid -> uid", flush=True)
    cat = pd.read_csv(CAT, usecols=["obsid", "uid", "designation", "ra", "dec"],
                      dtype={"obsid": "int64", "uid": "string", "designation": "string",
                             "ra": "float64", "dec": "float64"})
    print(f"  catalogue rows {len(cat):,}", flush=True)

    cat = cat.drop_duplicates("obsid")
    df = df.merge(cat, on="obsid", how="left", suffixes=("", "_cat"))
    miss = df.uid.isna().sum()
    print(f"  unmatched uid spectra {int(miss):,} ({miss/len(df)*100:.3f}%)", flush=True)
    df = df[df.uid.notna()].reset_index(drop=True)
    print(f"  spectra entering merge {len(df):,}", flush=True)

    src, obs = merge(df, "uid")
    print(f"\nsources {len(src):,} (7,867,831 when merged by DESIG)", flush=True)
    print(f"  with n_obs>1: {int((src.n_obs>1).sum()):,}", flush=True)
    print(f"  CEMP after merge: {int(src.is_cemp.sum()):,} (207,645 when merged by DESIG)", flush=True)
    print(f"  mp-no-cemp {int((src['class']=='mp-no-cemp').sum()):,}", flush=True)
    print(f"  inconsistent sources {int((src['flag']=='epoch_inconsistent').sum()):,}", flush=True)

    src.to_csv(out_dir / "sources_uid.csv.gz", index=False, compression="gzip")
    kobs = obs[["obsid", "uid", "desig", "snrg", "ra", "dec", "class"] + PARAMS]
    kobs.to_csv(out_dir / "epochs_uid.csv.gz", index=False, compression="gzip")
    print("wrote merged_uid/sources_uid.csv.gz and epochs_uid.csv.gz", flush=True)


if __name__ == "__main__":
    main()
