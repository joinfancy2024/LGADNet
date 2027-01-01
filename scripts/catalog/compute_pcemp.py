#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build P_CEMP for the reliable CEMP candidates.

This reconstructs the inline calculation that produced
outputs/uncertainty/p_cemp.csv.gz.

Inputs:
  outputs/merged_uid/sources_uid.csv.gz
      uid, LOGG, TEFF, C_FE, FE_H, is_cemp
  outputs/lamost_lrs/lamost_mp_uid_labels.csv.gz
      uid, FE_H (LAMOST low-resolution [Fe/H], used only to exclude >= -1)
  outputs/uncertainty/mp_uid_uncertainties.csv.gz
      uid, LOGG_ERR, TEFF_ERR, C_FE_ERR, FE_H_ERR (all-MP uncertainty table)

Output:
  outputs/uncertainty/p_cemp.csv.gz
      uid, P_CEMP, C_FE, FE_H, LOGG, TEFF

For each CEMP candidate, draw all four parameters independently from normal
distributions centred on the catalogue values with the three-seed uncertainty
as sigma, apply the CEMP criterion (Aoki et al. 2007; log L derived from
log g and Teff with M = 0.8 Msun), and take the fraction of 2000 draws that
satisfy the criterion as P_CEMP.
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
from config import LAMOST_LRS_DIR, MERGED_UID_DIR, UNCERTAINTY_DIR  # noqa: E402
from utils import aoki_logl_threshold  # noqa: E402

OUT_DEFAULT = UNCERTAINTY_DIR / "p_cemp.csv.gz"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ndraw", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    sources = MERGED_UID_DIR / "sources_uid.csv.gz"
    labels = LAMOST_LRS_DIR / "lamost_mp_uid_labels.csv.gz"
    unc_path = UNCERTAINTY_DIR / "mp_uid_uncertainties.csv.gz"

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
        _, thr = aoki_logl_threshold(logg, teff, clip_teff_min=100.0)
        thr = thr.astype(np.float32)
        cemp_draw = ((feh < -1.0) & (cfe >= thr))
        p[start:start + n] = cemp_draw.mean(axis=0)
        if start % 25000 == 0:
            print("chunk", start, flush=True)

    final["P_CEMP"] = p
    args.out.parent.mkdir(parents=True, exist_ok=True)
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
