#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the D9_L2 global-normalised dataset from ds_v2 rows/labels.

Inputs:
  --src-dir  directory with new_dataset_{train,val,test}_y.csv
             (default: catalog_clean/ds/ds_v2)
             Each row supplies:
               obsid, uid, z, class, LOGG, TEFF, C_FE, FE_H, fits_source_path
  --dr12-map fallback obsid -> source_path mapping, used only if
             y.csv has no fits_source_path column

  Raw LAMOST FITS files are read from fits_source_path (or the fallback map).

Outputs:
  --out-dir/new_dataset_{train,val,test}_x.npy
      D9_L2: rest-frame 3900-8800 A, 1 A cubic grid, 4901 points,
             per-spectrum L2 direction normalisation scaled to RMS=1
             (x / ||x||_2 * sqrt(N)); float32.
  --out-dir/new_dataset_{train,val,test}_y.csv (copied unchanged from src)
"""

from __future__ import annotations
import os

import argparse
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import interp1d

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
DEFAULT_SRC = LGADNET_ROOT / "ds/ds_v2"
DEFAULT_OUT = SEARCH_ROOT / "dataset/ds_D9_L2"
DEFAULT_DR12 = Path(os.environ.get(
    "LGADNET_DR12_MAP",
    LGADNET_ROOT
    / "cemp_pipeline_lgadnet_v6_cemp3020_bs3072_labelscale_fixed"
    / "dr12_predict_all.csv",
))
WL = np.arange(3900.0, 8801.0, 1.0)
LEN_SPECTRUM = len(WL)


def raw_rest_flux(path: str, z: float) -> np.ndarray:
    """Read FLUX, shift to the rest frame, and interpolate to the 1 A grid."""
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        w = np.asarray(d["WAVELENGTH"], float).ravel()
        f = np.asarray(d["FLUX"], float).ravel()

    finite = np.isfinite(w) & np.isfinite(f) & (w > 0)
    wr = w[finite] / (1.0 + float(z))
    ff = f[finite]
    if wr.size < 4:
        raise ValueError("too few points")
    order = np.argsort(wr)
    wr = wr[order]
    ff = ff[order]
    uw, ui = np.unique(wr, return_index=True)
    wr = wr[ui]
    ff = ff[ui]
    m = (wr >= WL[0]) & (wr <= WL[-1])
    wr = wr[m]
    ff = ff[m]
    if wr.size < 4:
        raise ValueError("too few points after range")

    interp = interp1d(
        wr, ff, kind="cubic", bounds_error=False,
        fill_value=(ff[0], ff[-1]),
    )
    return np.asarray(interp(WL), dtype=np.float64)


def l2_norm(fi: np.ndarray) -> np.ndarray:
    """x / RMS(x), i.e. L2 direction scaled so RMS = 1."""
    rms = float(np.sqrt(np.mean(fi * fi)))
    if not np.isfinite(rms) or rms <= 0:
        raise ValueError("bad rms")
    return (fi / rms).astype(np.float32)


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
            fi = raw_rest_flux(_PATHS[i], _ZS[i])
            out_l2.append(l2_norm(fi))
        except Exception as e:
            bad.append((i, str(e)))
            out_l2.append(np.full(LEN_SPECTRUM, np.nan, dtype=np.float32))
    return np.stack(out_l2), bad


def build_split(split, paths, zs, workers=8):
    n = len(paths)
    l2 = np.empty((n, LEN_SPECTRUM), dtype=np.float32)
    chunks = [list(range(i, min(i + 400, n))) for i in range(0, n, 400)]
    t0 = time.time()
    bad_all = []
    done = 0

    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(paths, zs)) as ex:
        for a, bad in ex.map(_worker, chunks):
            s = done
            e = done + len(a)
            l2[s:e] = a
            done = e
            bad_all.extend(bad)
            if done % 4000 < 400 or done == n:
                print(f"{split}: {done}/{n} elapsed {time.time() - t0:.1f}s "
                      f"bad={len(bad_all)}", flush=True)

    if bad_all:
        raise RuntimeError(
            f"{split}: {len(bad_all)} spectra failed; refusing to write "
            f"zero rows. Examples: {bad_all[:5]}"
        )
    return l2, bad_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, default=DEFAULT_SRC,
                    help="directory with new_dataset_{split}_y.csv")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                    help="output directory for D9_L2 x arrays and y.csv")
    ap.add_argument("--dr12-map", type=Path, default=DEFAULT_DR12,
                    help="fallback obsid->source_path CSV")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("D9_L2: rest-frame 3900-8800 A, 1 A grid, "
          "x/||x||_2*sqrt(N) (RMS=1)", flush=True)

    paths_df = None
    for split in ["train", "val", "test"]:
        y = pd.read_csv(args.src_dir / f"new_dataset_{split}_y.csv")
        if "fits_source_path" in y.columns:
            paths = y["fits_source_path"].astype(str).tolist()
        else:
            if paths_df is None:
                paths_df = pd.read_csv(
                    args.dr12_map,
                    usecols=["obsid", "source_path"],
                    dtype={"obsid": np.int64, "source_path": "string"},
                ).drop_duplicates("obsid")
                pmap = dict(zip(paths_df.obsid.values,
                                paths_df.source_path.values))
            paths = [pmap[int(o)] for o in y.obsid.values]

        zs = y["z"].astype(float).tolist()
        l2, bad = build_split(split, paths, zs, workers=args.workers)

        out_x = args.out_dir / f"new_dataset_{split}_x.npy"
        np.save(out_x, l2)
        shutil.copy2(args.src_dir / f"new_dataset_{split}_y.csv",
                     args.out_dir / f"new_dataset_{split}_y.csv")
        print(f"D9_L2 {split} done n={len(y)} bad={len(bad)} saved {out_x}",
              flush=True)

    print("D9_L2 build complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
