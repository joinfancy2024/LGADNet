#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build EGP inputs and compute EGP for final CEMPs and training CEMPs.

Single-script EGP workflow:
  1. select the 126,265 reliable final CEMP sources (representative obsid
     from sources_uid)
  2. select the training CEMP sample (highest-S/N observation per uid)
  3. resolve source_path / z / snrg by scanning the stream prediction parts
  4. compute Placco et al. (2011) EGP:
         -2.5 log10( integral(4200-4400 A) / integral(4425-4520 A) )
     after D9_L2 preprocessing (rest frame, cubic resampling onto the
     3900-8800 A grid, whole-spectrum RMS normalization); no continuum
     fitting and no clipping
  5. write one combined table rep_egp.csv with a `sample` column
     (`final` or `train`)

Output columns:
  sample, uid, obsid, source_path, z, snrg, EGP, EGP_status
"""
from __future__ import annotations
import os

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import interp1d

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
DEFAULT_OUT = SEARCH_ROOT / "egp/rep_egp.csv"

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
    """D9_L2 preprocessing + Placco EGP (no continuum fitting or clipping)."""
    try:
        with fits.open(spectrum_path, memmap=False) as hdul:
            data = hdul[1].data
            wavelength = np.asarray(data["WAVELENGTH"], dtype=np.float64).ravel()
            flux = np.asarray(data["FLUX"], dtype=np.float64).ravel()
    except Exception:
        return None, "fits_read_error"
    if not np.isfinite(z) or z <= -1.0:
        return None, "invalid_z"

    finite = np.isfinite(wavelength) & np.isfinite(flux) & (wavelength > 0)
    wavelength_rest = wavelength[finite] / (1.0 + float(z))
    flux = flux[finite]
    if wavelength_rest.size < 4:
        return None, "too_few_points"
    order = np.argsort(wavelength_rest)
    wavelength_rest = wavelength_rest[order]
    flux = flux[order]
    wavelength_rest, uidx = np.unique(wavelength_rest, return_index=True)
    flux = flux[uidx]

    mask = ((wavelength_rest >= WAVELENGTH_SCOPE[0])
            & (wavelength_rest <= WAVELENGTH_SCOPE[1]))
    wavelength_rest = wavelength_rest[mask]
    flux = flux[mask]
    if wavelength_rest.size < 4:
        return None, "too_few_points_in_scope"
    try:
        interp = interp1d(
            wavelength_rest, flux, kind="cubic",
            bounds_error=False, fill_value=(flux[0], flux[-1]),
        )
        fint = np.asarray(interp(TARGET_WAVELENGTHS), dtype=np.float64)
    except Exception:
        return None, "interp_error"
    if not np.all(np.isfinite(fint)):
        return None, "non_finite"
    rms = float(np.sqrt(np.mean(fint * fint)))
    if not np.isfinite(rms) or rms <= 0:
        return None, "bad_rms"

    egp = get_egp(fint / rms)
    if not np.isfinite(egp):
        return None, "egp_non_finite"
    return egp, "success"


def build_manifest() -> pd.DataFrame:
    final = pd.read_csv(
        SEARCH_ROOT / "uncertainty/p_cemp_final_m1.csv.gz",
        usecols=["uid"], dtype={"uid": str},
    )
    sources = pd.read_csv(
        SEARCH_ROOT / "merged_uid/sources_uid.csv.gz",
        usecols=["uid", "rep_obsid"], dtype={"uid": str},
    )
    final = final.merge(sources, on="uid", how="left")
    assert final.rep_obsid.notna().all(), "missing rep_obsid"
    final["obsid"] = final["rep_obsid"].astype("int64")
    final = final[["uid", "obsid"]].copy()
    final["sample"] = "final"

    train = pd.read_csv(
        SEARCH_ROOT / "dataset/ds_D9_L2/new_dataset_train_y.csv",
        usecols=["obsid", "uid", "class"],
    )
    train = train[train["class"] == "CEMP"][["uid", "obsid"]].copy()
    train["obsid"] = train["obsid"].astype("int64")
    train["sample"] = "train"

    target_obsids = set(final.obsid) | set(train.obsid)
    print(f"final={len(final)}, train_cemp={len(train)}, "
          f"target_obsids={len(target_obsids)}", flush=True)

    rows = []
    stream_dir = SEARCH_ROOT / "stream"
    files = [p for p in sorted(stream_dir.glob("*.csv.gz"))
             if not p.name.endswith("_failed.csv.gz")]
    for i, path in enumerate(files, 1):
        for chunk in pd.read_csv(
            path, chunksize=200000,
            usecols=["obsid", "source_path", "z", "snrg"],
            dtype={"obsid": "int64"},
        ):
            hit = chunk[chunk["obsid"].isin(target_obsids)]
            if len(hit):
                rows.append(hit)
        if i % 100 == 0:
            print(f"scanned {i}/{len(files)} files, "
                  f"hits={sum(len(x) for x in rows)}", flush=True)

    matched = pd.concat(rows, ignore_index=True).drop_duplicates("obsid")
    print(f"matched stream rows: {len(matched)}", flush=True)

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
