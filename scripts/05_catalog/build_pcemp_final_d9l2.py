#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build P_CEMP for the 126,265 reliable CEMP candidates (D9_L2 candidate A).

This reconstructs the inline calculation that produced
search_A_D9L2/uncertainty/p_cemp_final_m1.csv.gz.

Inputs:
  search_A_D9L2/merged_uid/sources_uid.csv.gz
      uid, LOGG, TEFF, C_FE, FE_H, is_cemp
  search_A_D9L2/lamost_lrs/table4_lamost_mp_uid_labels.csv.gz
      uid, FE_H (LAMOST low-resolution [Fe/H], used only to exclude >= -1)
  search_A_D9L2/uncertainty/mp_uid_uncertainties.csv.gz
      uid, LOGG_ERR, TEFF_ERR, C_FE_ERR, FE_H_ERR (all-MP uncertainty table)

Output:
  search_A_D9L2/uncertainty/p_cemp_final_m1.csv.gz
      uid, P_CEMP, C_FE, FE_H, LOGG, TEFF

For each CEMP candidate, draw all four parameters independently from normal
distributions centred on the catalogue values with the three-seed uncertainty
as sigma, apply the CEMP criterion (Aoki et al. 2007; log L derived from
log g and Teff with M = 0.8 Msun), and take the fraction of 2000 draws that
satisfy the criterion as P_CEMP.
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
OUT_DEFAULT = SEARCH_ROOT / "uncertainty/p_cemp_final_m1.csv.gz"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ndraw", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    sources = SEARCH_ROOT / "merged_uid/sources_uid.csv.gz"
    labels = SEARCH_ROOT / "lamost_lrs/table4_lamost_mp_uid_labels.csv.gz"
    unc_path = SEARCH_ROOT / "uncertainty/mp_uid_uncertainties.csv.gz"

    src = pd.read_csv(
        sources,
        usecols=["uid", "LOGG", "TEFF", "C_FE", "FE_H", "is_cemp"],
        dtype={"uid": str},
    )
    cemp = src[src.is_cemp].copy()
    print("source cemp", len(cemp), flush=True)

    lab = pd.read_csv(
        labels, usecols=["uid", "FE_H"], dtype={"uid": str}
    ).rename(columns={"FE_H": "LAMOST_FE_H"})
    m = cemp[["uid"]].merge(lab, on="uid", how="left")
    excl = set(m.loc[m.LAMOST_FE_H >= -1, "uid"])
    final = cemp[~cemp.uid.isin(excl)].copy()
    print("matched", m.LAMOST_FE_H.notna().sum(),
          "excluded >=", -1, len(excl),
          "final", len(final), flush=True)
    assert len(final) == 126265, len(final)

    unc = pd.read_csv(
        unc_path,
        usecols=["uid", "LOGG_ERR", "TEFF_ERR", "C_FE_ERR", "FE_H_ERR"],
        dtype={"uid": str},
    )
    final = final.merge(unc, on="uid", how="left", validate="many_to_one")
    missing = int(final.LOGG_ERR.isna().sum())
    print("missing uncertainty", missing, flush=True)
    assert missing == 0

    rng = np.random.default_rng(args.seed)
    p = np.empty(len(final), dtype=np.float32)
    for start in range(0, len(final), args.chunk):
        ch = final.iloc[start:start + args.chunk]
        n = len(ch)
        z = rng.standard_normal((args.ndraw, n, 4), dtype=np.float32)
        logg = (ch.LOGG.to_numpy(np.float32)[None, :]
                + z[:, :, 0] * ch.LOGG_ERR.to_numpy(np.float32)[None, :])
        teff = (ch.TEFF.to_numpy(np.float32)[None, :]
                + z[:, :, 1] * ch.TEFF_ERR.to_numpy(np.float32)[None, :])
        cfe = (ch.C_FE.to_numpy(np.float32)[None, :]
               + z[:, :, 2] * ch.C_FE_ERR.to_numpy(np.float32)[None, :])
        feh = (ch.FE_H.to_numpy(np.float32)[None, :]
               + z[:, :, 3] * ch.FE_H_ERR.to_numpy(np.float32)[None, :])
        logl = (np.log10(0.8)
                + np.log10(10.0 ** 4.4377 / np.power(10.0, logg))
                + 4.0 * np.log10(np.clip(teff, 100.0, None) / 5772.0))
        thr = np.where(logl <= 2.3, 0.7, 3.0 - logl).astype(np.float32)
        cemp_draw = ((feh < -1.0) & (cfe >= thr))
        p[start:start + n] = cemp_draw.mean(axis=0)
        if start % 25000 == 0:
            print("chunk", start, flush=True)

    final["P_CEMP"] = p
    final[["uid", "P_CEMP", "C_FE", "FE_H", "LOGG", "TEFF"]].to_csv(
        args.out, index=False, compression="gzip"
    )
    print("saved", args.out, "rows", len(final), flush=True)
    print("P_CEMP median", float(np.median(p)),
          "high", int((p >= 0.9).sum()),
          "low", int((p < 0.7).sum()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
