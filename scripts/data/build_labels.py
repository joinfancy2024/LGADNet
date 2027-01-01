#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build spectrum-level reference labels from high-resolution catalogs.

Inputs:
  * LAMOST DR12 SNR>5 catalogue CSV with obsid, spec, coordinates, and
    optional LAMOST pipeline parameters;
  * one or more high-resolution reference catalogues, each containing
    RA, DEC, LOGG, TEFF, C_FE, FE_H;
  * a directory containing FITS files named <spec>.fits.gz.

Outputs:
  * labels/spectrum_labels_usable.csv: filtered labels used downstream.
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
from config import CSV_DIR, FITS_DIR, LABELS_DIR  # noqa: E402

DEFAULT_LAMOST = CSV_DIR / "lamost_dr12_snr5.csv"
DEFAULT_FITS = FITS_DIR
DEFAULT_OUT = LABELS_DIR

CANONICAL = ["RA", "DEC", "LOGG", "TEFF", "C_FE", "FE_H"]
COLUMN_ALIASES = {
    "RA": ["ra", "ra_deg", "ra_obs"],
    "DEC": ["dec", "dec_deg", "dec_obs"],
    "LOGG": ["logg", "log_g", "logg_dex"],
    "TEFF": ["teff", "teff_k", "teff(k)"],
    "C_FE": ["c_fe", "c/fe", "[c/fe]", "cfe"],
    "FE_H": ["fe_h", "fe/h", "[fe/h]", "feh"],
}
LAMOST_COLUMNS = [
    "obsid", "uid", "snrg", "z", "ra", "dec",
    "input_ra", "input_dec", "dist_arcsec", "spec",
]
BAD_OBSIDS = {1169811056}


def match_key(ra: pd.Series, dec: pd.Series) -> pd.Series:
    """Return the coordinate key used by the original label build."""
    return ra.round(6).astype(str) + "_" + dec.round(6).astype(str)


def _find_column(columns: list[str], canonical: str) -> str:
    lookup = {str(c).strip().lower(): c for c in columns}
    for alias in COLUMN_ALIASES[canonical]:
        if alias.lower() in lookup:
            return lookup[alias.lower()]
    raise ValueError(
        f"missing column for {canonical}; available columns: {list(columns)}"
    )


def standardize_catalog(path: Path, source: str) -> pd.DataFrame:
    """Read one reference catalogue and map it to the canonical schema."""
    raw = pd.read_csv(path)
    mapping = {name: _find_column(raw.columns, name) for name in CANONICAL}
    out = raw.rename(columns={v: k for k, v in mapping.items()})[CANONICAL].copy()
    for name in CANONICAL:
        out[name] = pd.to_numeric(out[name], errors="coerce")
    out["source"] = source
    out = out.dropna(subset=CANONICAL)
    out = out.drop_duplicates(subset=CANONICAL + ["source"])
    return out.reset_index(drop=True)


def read_catalogs(specs: list[str]) -> pd.DataFrame:
    frames = []
    for item in specs:
        if "=" not in item:
            raise SystemExit(f"bad --catalog value {item!r}; expected NAME=PATH")
        name, path_text = item.split("=", 1)
        path = Path(path_text).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"catalogue not found for {name}: {path}")
        frames.append(standardize_catalog(path, name))
        print(f"catalog {name}: {len(frames[-1]):,} rows from {path}", flush=True)
    if not frames:
        raise SystemExit("at least one --catalog NAME=PATH is required")
    merged = pd.concat(frames, ignore_index=True)
    return merged


def load_lamost(path: Path) -> pd.DataFrame:
    missing = []
    raw = pd.read_csv(path)
    for col in LAMOST_COLUMNS:
        if col not in raw.columns:
            missing.append(col)
    if missing:
        raise ValueError(
            f"LAMOST catalogue is missing columns: {missing}; "
            f"available columns: {list(raw.columns)}"
        )
    keep = list(LAMOST_COLUMNS)
    if "feh" in raw.columns:
        raw = raw.rename(columns={"feh": "lamost_feh"})
        keep.append("lamost_feh")
    out = raw[keep].copy()
    for name in ["obsid", "snrg", "z", "ra", "dec",
                 "input_ra", "input_dec", "dist_arcsec"]:
        out[name] = pd.to_numeric(out[name], errors="coerce")
    out["uid"] = out["uid"].astype(str)
    out["spec"] = out["spec"].astype(str).str.strip()
    out["obsid"] = out["obsid"].astype("Int64")
    bad_z = out["z"].isna() | (out["z"] == -9999)
    bad_snr = out["snrg"].isna() | (out["snrg"] < 5)
    bad = bad_z | bad_snr
    if bad.any():
        print(f"dropping {int(bad.sum()):,} LAMOST rows with invalid z or SNR < 5", flush=True)
        out = out.loc[~bad].reset_index(drop=True)
    return out


def fits_path(fits_dir: Path, spec: str) -> Path:
    name = str(spec).strip()
    if not name.endswith((".fits.gz", ".fits")):
        name = name + ".fits.gz"
    return fits_dir / name


def build(
    lamost: pd.DataFrame,
    highres: pd.DataFrame,
    fits_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Match reference rows to LAMOST spectra and collapse by obsid."""
    lm = lamost.copy()
    hr = highres.copy()
    lm["match_key"] = match_key(lm["input_ra"], lm["input_dec"])
    hr["match_key"] = match_key(hr["RA"], hr["DEC"])

    matched = lm.merge(hr, on="match_key", how="left", suffixes=("", "_hr"))

    agg = matched.groupby("obsid", sort=False).agg(
        n_entries=("source", "count"),
        sources=("source", lambda s: "+".join(
            sorted({x for x in s.dropna().astype(str) if x})
        )),
        LOGG=("LOGG", "mean"),
        TEFF=("TEFF", "mean"),
        C_FE=("C_FE", "mean"),
        FE_H=("FE_H", "mean"),
    )
    agg["cross_catalog"] = agg["sources"].str.contains(r"\+", regex=True)
    agg = agg.reset_index()

    carry = [c for c in LAMOST_COLUMNS + (["lamost_feh"] if "lamost_feh" in lm else [])]
    base = lm.drop_duplicates("obsid")[carry]
    out = base.merge(agg, on="obsid", how="left", sort=False)
    out["n_entries"] = out["n_entries"].fillna(0).astype(int)
    out["cross_catalog"] = out["cross_catalog"].fillna(False).astype(bool)
    out["sources"] = out["sources"].fillna("")
    out["fits_exists"] = [
        fits_path(fits_dir, spec).is_file() for spec in out["spec"].tolist()
    ]

    reasons = pd.Series("", index=out.index, dtype="object")
    reasons[out["obsid"].isin(BAD_OBSIDS)] = "known_bad_spectrum"
    reasons[(reasons == "") & ~out["fits_exists"]] = "fits_missing"
    missing_labels = (out["n_entries"] == 0)
    for name in ["LOGG", "TEFF", "C_FE", "FE_H"]:
        missing_labels |= ~np.isfinite(out[name].astype(float))
    reasons[(reasons == "") & missing_labels] = "label_missing_or_nonfinite"
    reasons[(reasons == "") & ~(out["TEFF"] > 0)] = "invalid_teff"

    usable_mask = reasons == ""
    usable = out.loc[usable_mask].reset_index(drop=True)
    excluded = out.loc[~usable_mask, ["obsid", "spec", "n_entries"]].copy()
    excluded["reason"] = reasons[~usable_mask].to_numpy()
    excluded = excluded.reset_index(drop=True)
    return out, usable, excluded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lamost-csv", type=Path, default=DEFAULT_LAMOST,
                        help="LAMOST DR12 SNR>5 catalogue CSV")
    parser.add_argument("--catalog", action="append", default=[],
                        metavar="NAME=PATH",
                        help="reference catalogue; repeat for each catalog")
    parser.add_argument("--fits-dir", type=Path, default=DEFAULT_FITS,
                        help="directory of flat FITS files named <spec>.fits.gz")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT,
                        help="output directory for label tables")
    args = parser.parse_args()

    if not args.lamost_csv.is_file():
        raise FileNotFoundError(f"LAMOST CSV not found: {args.lamost_csv}")
    if not args.fits_dir.is_dir():
        raise FileNotFoundError(f"FITS directory not found: {args.fits_dir}")

    lamost = load_lamost(args.lamost_csv)
    highres = read_catalogs(args.catalog)
    out, usable, excluded = build(lamost, highres, args.fits_dir)

    args.outdir.mkdir(parents=True, exist_ok=True)
    usable.to_csv(args.outdir / "spectrum_labels_usable.csv", index=False)

    print(f"highres labels: {len(highres):,}", flush=True)
    print(f"LAMOST spectra: {len(out):,}", flush=True)
    print(f"usable labels: {len(usable):,}", flush=True)
    print(f"excluded: {len(excluded):,}", flush=True)
    if len(excluded):
        print("excluded reasons:", excluded["reason"].value_counts().to_dict(),
              flush=True)
    print(f"saved to {args.outdir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
