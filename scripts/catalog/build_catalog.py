#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble the final released MP/CEMP source catalogue.

Inputs:
  outputs/merged_uid/mp_sources_uid.csv.gz
      MP source table
  outputs/uncertainty/mp_uid_uncertainties.csv.gz
      four-parameter uncertainties for all MP sources
  outputs/uncertainty/p_cemp.csv.gz
      P_CEMP for reliable CEMP candidates

Output:
  release/catalog.csv.gz
      final release table with reliability flags
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import MERGED_UID_DIR, RELEASE_DIR, UNCERTAINTY_DIR  # noqa: E402

cat_path = MERGED_UID_DIR / "mp_sources_uid.csv.gz"
unc_path = UNCERTAINTY_DIR / "mp_uid_uncertainties.csv.gz"
pcemp_path = UNCERTAINTY_DIR / "p_cemp.csv.gz"
out_path = RELEASE_DIR / "catalog.csv.gz"

FINAL_COLUMNS = [
    "uid", "n_obs", "snr_max",
    "LOGG", "TEFF", "C_FE", "FE_H",
    "rep_obsid", "ra", "dec",
    "logLLodot", "cemp_cfe_threshold", "is_mp", "is_cemp", "class",
    "lamost_n_obs", "lamost_feh", "feh_ge_m1",
    "LOGG_ERR", "TEFF_ERR", "C_FE_ERR", "FE_H_ERR",
    "P_CEMP", "is_vmp", "is_emp", "is_cemp_reliable",
]


def main() -> None:
    cat = pd.read_csv(cat_path, dtype={"uid": str})
    unc = pd.read_csv(
        unc_path, dtype={"uid": str},
        usecols=["uid", "LOGG_ERR", "TEFF_ERR", "C_FE_ERR", "FE_H_ERR"],
    )
    pcemp = pd.read_csv(pcemp_path, dtype={"uid": str}, usecols=["uid", "P_CEMP"])

    print("catalog", len(cat), "unc", len(unc), "pcemp", len(pcemp), flush=True)
    assert cat.uid.is_unique and unc.uid.is_unique and pcemp.uid.is_unique
    assert set(cat.uid) == set(unc.uid)

    out = cat.merge(unc, on="uid", how="left", validate="one_to_one")
    assert not out.filter(like="_ERR").isna().any().any()
    out = out.merge(pcemp, on="uid", how="left", validate="one_to_one")

    # Reliable flags use the unified LAMOST screening (feh_ge_m1 != 1).
    rejected = out["feh_ge_m1"].fillna(-1) == 1
    out["is_vmp"] = (out["FE_H"] < -2.0) & (~rejected)
    out["is_emp"] = (out["FE_H"] < -3.0) & (~rejected)
    out["is_cemp_reliable"] = out["is_cemp"].astype(bool) & (~rejected)

    print(
        "is_vmp", int(out.is_vmp.sum()),
        "is_emp", int(out.is_emp.sum()),
        "is_cemp_reliable", int(out.is_cemp_reliable.sum()),
        flush=True,
    )
    missing = [c for c in FINAL_COLUMNS if c not in out.columns]
    assert not missing, f"missing release columns: {missing}"

    out = out[FINAL_COLUMNS]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, compression="gzip")
    print("saved", out_path, len(out), "columns", len(out.columns), flush=True)


if __name__ == "__main__":
    main()
