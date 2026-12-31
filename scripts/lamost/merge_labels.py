#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Table 4 for all MP candidate sources: merge LAMOST low-resolution labels to one row per uid.

Uses the same S/N^2 weighting as utils.merge_by_uid:
    snr = clip(snrg, 1.0, None)
    w   = snr^2
    weighted_mean = sum(w * x) / sum(w)
Input : search_A_D9L2/lamost_lrs/lamost_lrs_stellar_by_mp_uid.csv.gz
Output: search_A_D9L2/lamost_lrs/table4_lamost_mp_uid_labels.csv.gz
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pandas as pd

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
SRC = SEARCH_ROOT / "lamost_lrs/lamost_lrs_stellar_by_mp_uid.csv.gz"
OUT = SEARCH_ROOT / "lamost_lrs/table4_lamost_mp_uid_labels.csv.gz"
SUMMARY = SEARCH_ROOT / "lamost_lrs/table4_mp_summary.txt"

LAMOST_PARAMS = ["teff", "logg", "feh"]


def main():
    d = pd.read_csv(SRC, dtype={"uid": str})
    print(f"input rows={len(d):,}, unique uid={d.uid.nunique():,}", flush=True)
    n_dup = int(d["obsid"].duplicated().sum())
    if n_dup:
        raise SystemExit(f"duplicated obsid rows: {n_dup}")
    # Only rows with finite values in all three labels and finite snr
    snr = np.clip(pd.to_numeric(d["snrg"], errors="coerce").to_numpy(np.float64), 1.0, None)
    X = d[LAMOST_PARAMS].to_numpy(np.float64)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(snr)
    if not ok.all():
        print(f"dropping invalid rows: {int((~ok).sum()):,}", flush=True)
        d = d.loc[ok].reset_index(drop=True)
        X = X[ok]; snr = snr[ok]
    w = snr ** 2
    codes, uniques = pd.factorize(d["uid"].to_numpy(), sort=False)
    order = np.argsort(codes, kind="stable")
    c = codes[order]
    starts = np.r_[0, np.nonzero(np.diff(c))[0] + 1]
    counts = np.diff(np.r_[starts, len(c)])
    W = np.add.reduceat(w[order], starts)
    Xs = X[order]
    mean = np.add.reduceat(w[order, None] * Xs, starts, axis=0) / W[:, None]
    snrs = snr[order]
    snr_max = np.maximum.reduceat(snrs, starts)
    snr_mean = np.add.reduceat(snrs, starts) / counts
    # representative observation: highest S/N of the source
    gidx = np.repeat(np.arange(len(starts)), counts)
    wmax = np.maximum.reduceat(w[order], starts)
    cand = np.flatnonzero(w[order] == wmax[gidx])
    first = cand[np.r_[True, gidx[cand][1:] != gidx[cand][:-1]]]
    rep_idx = order[first]
    out = pd.DataFrame({
        "uid": uniques[c[starts]],
        "n_obs_lamost": counts,
        "snrg_max": snr_max,
        "snrg_mean": snr_mean,
        "rep_obsid": d["obsid"].to_numpy()[rep_idx],
        "ra": d["ra"].to_numpy()[rep_idx],
        "dec": d["dec"].to_numpy()[rep_idx],
        "subclass_rep": d["subclass"].to_numpy()[rep_idx],
        "LOGG": mean[:, 1],
        "TEFF": mean[:, 0],
        "FE_H": mean[:, 2],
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
    SUMMARY.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(out.head(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
