#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the normalized spectral dataset from split label tables and FITS files.

Inputs:
  --src-dir   directory with train.csv, val.csv, test.csv
  --fits-dir  directory with flat FITS files named <spec>.fits.gz

Outputs:
  --out-dir/train_x.npy, train_y.csv
  --out-dir/val_x.npy,   val_y.csv
  --out-dir/test_x.npy,  test_y.csv

The input is a rest-frame 3900-8800 A, 1 A grid (4901 points) normalized by the
L2 direction scaled to RMS = 1 (x / ||x||_2 * sqrt(N)); arrays are float32.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import DATASET_DIR, FITS_DIR, SPLIT_DIR  # noqa: E402
from utils import SPECTRAL_WL_GRID, preprocess_spectrum_arrays  # noqa: E402

DEFAULT_SRC = SPLIT_DIR
DEFAULT_FITS = FITS_DIR
DEFAULT_OUT = DATASET_DIR

WL = SPECTRAL_WL_GRID
LEN_SPECTRUM = len(WL)
SPLIT_FILES = {
    "train": "train.csv",
    "val": "val.csv",
    "test": "test.csv",
}
OUTPUT_COLUMNS = [
    "obsid", "uid", "snrg", "z", "ra", "dec",
    "input_ra", "input_dec", "dist_arcsec",
    "n_entries", "sources", "cross_catalog",
    "LOGG", "TEFF", "C_FE", "FE_H",
    "fits_exists", "class",
]
INPUT_COLUMNS = OUTPUT_COLUMNS + ["spec"]


def fits_path(fits_dir: Path, spec: str) -> Path:
    name = str(spec).strip()
    if not name.endswith((".fits.gz", ".fits")):
        name = name + ".fits.gz"
    return fits_dir / name


def read_and_preprocess_spectrum(path: str, z: float) -> np.ndarray:
    """Read FLUX and return the preprocessed spectrum."""
    if not np.isfinite(z):
        raise ValueError(f"non-finite redshift z={z!r}")
    with fits.open(path, memmap=False) as h:
        if len(h) < 2:
            raise ValueError("FITS file has no spectral table extension")
        d = h[1].data
        if d is None or "WAVELENGTH" not in d.names or "FLUX" not in d.names:
            raise ValueError("FITS spectral table lacks WAVELENGTH or FLUX")
        w = np.asarray(d["WAVELENGTH"], float).ravel()
        f = np.asarray(d["FLUX"], float).ravel()

    flux, reason = preprocess_spectrum_arrays(w, f, z)
    if flux is None:
        raise ValueError(reason)
    return flux


_PATHS = None
_ZS = None


def _init(paths, zs):
    global _PATHS, _ZS
    _PATHS = paths
    _ZS = zs


def _worker(chunk):
    out_l2 = []
    bad = []
    for i in chunk:
        try:
            out_l2.append(read_and_preprocess_spectrum(_PATHS[i], _ZS[i]))
        except Exception as exc:
            bad.append((i, str(exc)))
            out_l2.append(np.full(LEN_SPECTRUM, np.nan, dtype=np.float32))
    return np.stack(out_l2), bad


def build_split(split, paths, zs, workers=8):
    n = len(paths)
    l2 = np.empty((n, LEN_SPECTRUM), dtype=np.float32)
    chunks = [list(range(i, min(i + 400, n))) for i in range(0, n, 400)]
    t0 = time.time()
    bad_all = []
    done = 0
    last_report = 0

    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(paths, zs)) as ex:
        for a, bad in ex.map(_worker, chunks):
            s = done
            e = done + len(a)
            l2[s:e] = a
            done = e
            bad_all.extend(bad)
            if done == n or done - last_report >= 4000:
                print(f"{split}: {done}/{n} elapsed {time.time() - t0:.1f}s",
                      flush=True)
                last_report = done

    if bad_all:
        examples = "; ".join(
            f"row={i} ({paths[i]}) error={msg}" for i, msg in bad_all[:5]
        )
        raise RuntimeError(
            f"{split}: {len(bad_all)} spectra failed; examples: {examples}"
        )
    return l2


def preflight(src_dir: Path, fits_dir: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"split directory not found: {src_dir}")
    if not fits_dir.is_dir():
        raise FileNotFoundError(f"FITS directory not found: {fits_dir}")
    if src_dir.resolve() == out_dir.resolve():
        raise ValueError("input and output directories must differ")

    splits: dict[str, pd.DataFrame] = {}
    for split, filename in SPLIT_FILES.items():
        path = src_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"split file not found: {path}")
        df = pd.read_csv(path)
        missing = [c for c in INPUT_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{split}: missing columns: {missing}")

        z = pd.to_numeric(df["z"], errors="coerce")
        if z.isna().any() or not np.isfinite(z.to_numpy(dtype=float)).all():
            raise ValueError(f"{split}: non-finite z values")
        df["z"] = z.astype(float)

        spec = df["spec"].astype("string").str.strip()
        if spec.isna().any() or (spec == "").any():
            raise ValueError(f"{split}: empty spec values")
        df["spec"] = spec

        if df["obsid"].duplicated().any():
            raise ValueError(f"{split}: duplicate obsid values")

        missing_fits = [
            spec_text for spec_text in df["spec"].tolist()
            if not fits_path(fits_dir, spec_text).is_file()
        ]
        if missing_fits:
            raise FileNotFoundError(
                f"{split}: {len(missing_fits)} FITS files missing; "
                f"examples: {missing_fits[:5]}"
            )
        splits[split] = df

    return splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_SRC,
                        help="directory with train.csv, val.csv, test.csv")
    parser.add_argument("--fits-dir", type=Path, default=DEFAULT_FITS,
                        help="directory with flat <spec>.fits.gz files")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                        help="output directory for arrays and label tables")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be >= 1")

    splits = preflight(args.src_dir, args.fits_dir, args.out_dir)
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(
        prefix=f".{args.out_dir.name}.tmp-", dir=args.out_dir.parent
    ))

    try:
        print("rest-frame 3900-8800 A, 1 A grid, "
              "x/||x||_2*sqrt(N) (RMS=1)", flush=True)
        for split, df in splits.items():
            paths = [
                str(fits_path(args.fits_dir, spec))
                for spec in df["spec"].tolist()
            ]
            zs = df["z"].to_numpy(dtype=float).tolist()
            l2 = build_split(split, paths, zs, workers=args.workers)
            np.save(stage / f"{split}_x.npy", l2)
            df[OUTPUT_COLUMNS].to_csv(stage / f"{split}_y.csv", index=False)
            print(f"{split} done n={len(df)}", flush=True)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        for split in SPLIT_FILES:
            os.replace(stage / f"{split}_x.npy",
                       args.out_dir / f"{split}_x.npy")
            os.replace(stage / f"{split}_y.csv",
                       args.out_dir / f"{split}_y.csv")
        print(f"dataset build complete: {args.out_dir}", flush=True)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
