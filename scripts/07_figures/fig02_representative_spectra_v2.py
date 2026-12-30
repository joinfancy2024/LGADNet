#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebuild Figure 2: representative preprocessed spectra of the three classes.

Uses the current D9_L2 training input array, which is already preprocessed:
  1. rest-frame wavelength using redshift z
  2. 3900-8800 A, cubic interpolation onto the 4901-point 1 A grid
  3. whole-spectrum RMS normalization: f / sqrt(mean(f^2))

The spectrum of each class is the one whose [C/Fe] is closest to the class
median, following the original figure selection rule.

Input:
  --label-csv  D9_L2 training label table
  --x-npy      D9_L2 training preprocessed spectrum array
Output: representative_spectra_v2.{pdf,png} + stats json
"""

from __future__ import annotations
import os

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
DEFAULT_LABEL_CSV = SEARCH_ROOT / "dataset/ds_D9_L2/new_dataset_train_y.csv"
DEFAULT_X_NPY = SEARCH_ROOT / "dataset/ds_D9_L2/new_dataset_train_x.npy"
DEFAULT_OUTDIR = Path(os.environ.get(
    "LGADNET_FIGURE_DIR", SEARCH_ROOT / "figures",
))
STATS_DIR = SEARCH_ROOT / "figures/stats"

CLASSES = ["CEMP", "MP", "Other"]
CLASS_DISPLAY = {"CEMP": "CEMP", "MP": "MP-no-CEMP", "Other": "Other"}

WAVELENGTH_SCOPE = (3900, 8800)
TARGET_WAVELENGTHS = np.arange(WAVELENGTH_SCOPE[0], WAVELENGTH_SCOPE[1] + 1, 1)

# carbon features in red, iron lines in blue
LINE_MARKERS = {
    4300: ("CH G band", "#B5392D"),
    4737: (r"C$_2$ Swan", "#B5392D"),
    5165: (r"C$_2$ Swan", "#B5392D"),
    5635: (r"C$_2$ Swan", "#B5392D"),
    4383: (r"Fe i", "#2454A6"),
    5270: (r"Fe i", "#2454A6"),
    5335: (r"Fe i", "#2454A6"),
}
GBAND_SPAN = (4280, 4320)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label-csv", type=Path, default=DEFAULT_LABEL_CSV)
    p.add_argument("--x-npy", type=Path, default=DEFAULT_X_NPY)
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    p.add_argument("--wmax", type=float, default=6000.0,
                   help="upper limit of the displayed wavelength range (A)")
    return p.parse_args()


def select_representative(table: pd.DataFrame) -> dict[str, pd.Series]:
    """One spectrum per class: the one whose [C/Fe] is closest to the class median."""
    picked: dict[str, pd.Series] = {}
    for cls in CLASSES:
        group = table[table["class"] == cls]
        if group.empty:
            raise SystemExit(f"no rows for class '{cls}' in the label table")
        median_cfe = group["C_FE"].median()
        idx = (group["C_FE"] - median_cfe).abs().idxmin()
        picked[cls] = group.loc[idx]
    return picked


def main() -> int:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(args.label_csv)
    required = ["class", "C_FE", "FE_H", "TEFF", "LOGG", "obsid"]
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise SystemExit(f"{args.label_csv} lacks columns: {missing}")

    x = np.load(args.x_npy, mmap_mode="r")
    if x.shape[0] != len(table) or x.shape[1] != len(TARGET_WAVELENGTHS):
        raise SystemExit(
            f"array shape {x.shape} does not match labels rows={len(table)} "
            f"and wavelength grid {len(TARGET_WAVELENGTHS)}"
        )

    picked = select_representative(table)
    curves = {}
    for cls, row in picked.items():
        y = np.asarray(x[int(row.name)], dtype=np.float64)
        if not np.isfinite(y).all():
            raise SystemExit(f"non-finite preprocessed spectrum for {cls} row {row.name}")
        curves[cls] = y

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif"],
                         "mathtext.fontset": "custom",
                         "mathtext.rm": "Times New Roman",
                         "mathtext.it": "Times New Roman:italic",
                         "mathtext.bf": "Times New Roman:bold",
                         "mathtext.cal": "Times New Roman",
                         "mathtext.sf": "Times New Roman",
                         "mathtext.tt": "Times New Roman",
                         "mathtext.default": "regular",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, dpi=100)
    plt.subplots_adjust(hspace=0.1)

    for i, cls in enumerate(CLASSES):
        ax = axes[i]
        ax.plot(TARGET_WAVELENGTHS, curves[cls], color="#2454A6", linewidth=1.8,
                label="spectrum")
        for wl_val, (name, color) in LINE_MARKERS.items():
            ax.axvline(x=wl_val, color=color, linestyle="--", alpha=0.5, linewidth=1.4)
            if i == 0:
                ymin, ymax = ax.get_ylim()
                ax.text(wl_val, ymin + 0.03 * (ymax - ymin), name, color=color,
                        rotation=90, fontsize=13, ha="right", va="bottom")
        ax.axvspan(*GBAND_SPAN, color="#85C1E9", alpha=0.3, label="carbon features")
        ax.set_ylabel("normalized flux", fontsize=18)
        ax.tick_params(axis="both", labelsize=16)
        ax.set_title(f"sample spectrum: {CLASS_DISPLAY[cls]}", fontsize=18)

    axes[-1].legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=16)
    axes[-1].set_xlabel(r"rest wavelength ($\AA$)", fontsize=18)
    axes[-1].set_xlim(WAVELENGTH_SCOPE[0], args.wmax)
    fig.tight_layout()

    out_pdf = args.outdir / "representative_spectra_v2.pdf"
    out_png = args.outdir / "representative_spectra_v2.png"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    stats = {
        "normalization": "D9_L2: rest-frame wavelength, 3900-8800 A at 1 A, whole-spectrum RMS normalization",
        "preprocessing": "x_i / sqrt(mean(x^2))",
        "wavelength_scope": list(WAVELENGTH_SCOPE),
        "n_points": int(TARGET_WAVELENGTHS.size),
        "displayed_range": [WAVELENGTH_SCOPE[0], args.wmax],
        "selection": "per class, the spectrum whose [C/Fe] is closest to the class median",
        "objects": {
            cls: {
                "row_index": int(row.name),
                "obsid": int(row["obsid"]),
                "class": cls,
                "C_FE": float(row["C_FE"]),
                "FE_H": float(row["FE_H"]),
                "TEFF": float(row["TEFF"]),
                "LOGG": float(row["LOGG"]),
                "z": float(row["z"]) if "z" in row else None,
                "y_min": float(curves[cls].min()),
                "y_max": float(curves[cls].max()),
                "rms": float(np.sqrt(np.mean(curves[cls] ** 2))),
            }
            for cls, row in picked.items()
        },
    }
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATS_DIR / "representative_spectra_v2_stats.json", "w") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    for cls in CLASSES:
        row = picked[cls]
        curve = curves[cls]
        print(f"{CLASS_DISPLAY[cls]:10s} ObsID={int(row['obsid'])} "
              f"[C/Fe]={row['C_FE']:.3f} [Fe/H]={row['FE_H']:.3f} "
              f"Teff={row['TEFF']:.0f}K  flux range [{curve.min():.2f}, {curve.max():.2f}] "
              f"rms={np.sqrt(np.mean(curve**2)):.3f}")
    print(f"PDF: {out_pdf}")
    print(f"PNG: {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
