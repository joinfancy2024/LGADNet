#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build EGP inputs and compute EGP for final CEMPs and training CEMPs.

Single-script EGP workflow:
  1. select the reliable final CEMP sources (representative obsid
     from sources_uid)
  2. select the training CEMP sample (highest-S/N observation per uid)
  3. resolve source_path / z / snrg from the merged DR12 prediction table
  4. compute Placco et al. (2011) EGP:
         -2.5 log10( integral(4200-4400 A) / integral(4425-4520 A) )
     after preprocessing (rest frame, cubic resampling onto the
     3900-8800 A grid, whole-spectrum RMS normalization); no continuum
     fitting and no clipping
  5. write one combined table rep_egp.csv with a `sample` column
     (`final` or `train`)

Output columns:
  sample, uid, obsid, source_path, z, snrg, EGP, EGP_status
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import (  # noqa: E402
    DATASET_DIR,
    EGP_DIR,
    MERGED_DIR,
    MERGED_UID_DIR,
    UNCERTAINTY_DIR,
)
from utils import preprocess_spectrum_file  # noqa: E402

DEFAULT_OUT = EGP_DIR / "rep_egp.csv"

WAVELENGTH_SCOPE = (3900, 8800)
TARGET_WAVELENGTHS = np.arange(WAVELENGTH_SCOPE[0], WAVELENGTH_SCOPE[1] + 1, 1)
EGP_NUMERATOR_RANGE = (4200, 4400)
EGP_DENOMINATOR_RANGE = (4425, 4520)


def get_egp(flux: np.ndarray) -> float:
    w0 = TARGET_WAVELENGTHS[0]
    i_num = slice(EGP_NUMERATOR_RANGE[0] - w0, EGP_NUMERATOR_RANGE[1] - w0)
    i_den = slice(EGP_DENOMINATOR_RANGE[0] - w0, EGP_DENOMINATOR_RANGE[1] - w0)
    num = np.trapezoid(flux[i_num])
    den = np.trapezoid(flux[i_den])
    if not np.isfinite(num) or not np.isfinite(den) or num <= 0 or den <= 0:
        return float("nan")
    return float(-2.5 * np.log10(num / den))


def preprocess_and_egp(spectrum_path: Path, z: float):
    """Preprocessing plus Placco EGP (no continuum fitting or clipping)."""
    flux, reason = preprocess_spectrum_file(spectrum_path, z)
    if flux is None:
        return None, reason
    egp = get_egp(np.asarray(flux, dtype=np.float64))
    if not np.isfinite(egp):
        return None, "egp_non_finite"
    return egp, "success"


def build_manifest() -> pd.DataFrame:
    final = pd.read_csv(
        UNCERTAINTY_DIR / "p_cemp.csv.gz",
        usecols=["uid"], dtype={"uid": str},
    )
    sources = pd.read_csv(
        MERGED_UID_DIR / "sources_uid.csv.gz",
        usecols=["uid", "rep_obsid"], dtype={"uid": str},
    )
    final = final.merge(sources, on="uid", how="left")
    assert final.rep_obsid.notna().all(), "missing rep_obsid"
    final["obsid"] = final["rep_obsid"].astype("int64")
    final = final[["uid", "obsid"]].copy()
    final["sample"] = "final"

    train = pd.read_csv(
        DATASET_DIR / "train_y.csv",
        usecols=["obsid", "uid", "class"],
    )
    train = train[train["class"] == "CEMP"][["uid", "obsid"]].copy()
    train["obsid"] = train["obsid"].astype("int64")
    train["sample"] = "train"

    target_obsids = set(final.obsid) | set(train.obsid)
    print(f"final={len(final)}, train_cemp={len(train)}, "
          f"target_obsids={len(target_obsids)}", flush=True)

    rows = []
    merged_path = MERGED_DIR / "dr12_predictions.csv.gz"
    if not merged_path.is_file():
        raise SystemExit(f"merged prediction table not found: {merged_path}")
    for chunk in pd.read_csv(
        merged_path,
        chunksize=200000,
        usecols=["obsid", "source_path", "z", "snrg"],
        dtype={"obsid": "int64"},
    ):
        hit = chunk[chunk["obsid"].isin(target_obsids)]
        if len(hit):
            rows.append(hit)

    if rows:
        matched = pd.concat(rows, ignore_index=True).drop_duplicates("obsid")
    else:
        matched = pd.DataFrame(columns=["obsid", "source_path", "z", "snrg"])
    print(f"matched merged rows: {len(matched)}", flush=True)

    final_out = final.merge(matched, on="obsid", how="left")
    train_out = train.merge(matched, on="obsid", how="left")
    # One EGP value per training CEMP star: highest-S/N observation of each uid.
    train_out = (
        train_out.sort_values(["uid", "snrg"], ascending=[True, False])
        .drop_duplicates("uid", keep="first")
    )
    for name, d in [("final", final_out), ("train", train_out)]:
        print(f"{name}: rows={len(d)}, unique_uid={d.uid.nunique()}, "
              f"missing path={int(d.source_path.isna().sum())}, "
              f"z missing={int(d.z.isna().sum())}", flush=True)

    combined = pd.concat([final_out, train_out], ignore_index=True)
    return combined[["sample", "uid", "obsid", "source_path", "z", "snrg"]]


def compute_egp(table: pd.DataFrame, workers: int, limit: int) -> pd.DataFrame:
    if limit and limit > 0:
        table = table.head(limit).copy()
    # Compute each obsid once; the same obsid can appear in final and train.
    unique = table.drop_duplicates("obsid").copy()

    def work(row):
        if pd.isna(row.source_path) or pd.isna(row.z):
            return int(row.obsid), float("nan"), "missing_path_or_z"
        egp, st = preprocess_and_egp(Path(str(row.source_path)), float(row.z))
        return int(row.obsid), float("nan") if egp is None else egp, st

    t0 = time.time()
    print(f"computing EGP for {len(unique):,} unique obsids "
          f"with {workers} workers", flush=True)
    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(work, unique.itertuples(index=False)), 1):
            out.append(r)
            if i % 1000 == 0:
                print(f"  {i:,}/{len(unique):,}  {time.time()-t0:.0f}s", flush=True)

    res = pd.DataFrame(out, columns=["obsid", "EGP", "EGP_status"])
    out_df = table.merge(res, on="obsid", how="left", validate="many_to_one")
    out_df = out_df[["sample", "uid", "obsid", "source_path", "z", "snrg",
                     "EGP", "EGP_status"]]
    print(f"success {out_df.EGP.notna().sum():,}/{len(out_df):,}  "
          f"median {out_df.EGP.median():.4f}", flush=True)
    print(out_df.EGP_status.value_counts().to_string(), flush=True)
    return out_df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    table = build_manifest()
    out_df = compute_egp(table, args.workers, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print("saved", args.output, len(out_df), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
