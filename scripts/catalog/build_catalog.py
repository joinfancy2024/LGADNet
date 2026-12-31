#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble the final released MP/CEMP source catalogue.

Inputs:
  merged_uid/mp_sources_uid_feh_lt_m1.csv.gz
      MP source table (893,626 rows)
  uncertainty/mp_uid_uncertainties.csv.gz
      four-parameter uncertainties for all MP sources
  uncertainty/p_cemp_final_m1.csv.gz
      P_CEMP for the 126,265 reliable CEMP candidates

Output:
  <repository>/release/catalog.csv.gz
      893,626 rows; final release table with reliability flags
"""
import os
import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
cat_path = SEARCH_ROOT / "merged_uid/mp_sources_uid_feh_lt_m1.csv.gz"
unc_path = SEARCH_ROOT / "uncertainty/mp_uid_uncertainties.csv.gz"
pcemp_path = SEARCH_ROOT / "uncertainty/p_cemp_final_m1.csv.gz"
out_path = REPO_ROOT / "release/catalog.csv.gz"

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
    assert len(cat) == 893626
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
    assert int(out.is_vmp.sum()) == 153293
    assert int(out.is_emp.sum()) == 3203
    assert int(out.is_cemp_reliable.sum()) == 126265
    assert int(out.P_CEMP.notna().sum()) == 126265

    missing = [c for c in FINAL_COLUMNS if c not in out.columns]
    assert not missing, f"missing release columns: {missing}"

    out = out[FINAL_COLUMNS]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, compression="gzip")
    print("saved", out_path, len(out), "columns", len(out.columns), flush=True)


if __name__ == "__main__":
    main()
