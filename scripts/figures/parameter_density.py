#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parameter-space density figure for the 126,265 reliable CEMP candidates.

Reads search_A_D9L2/uncertainty/p_cemp_final_m1.csv.gz and draws the
[Fe/H]-[C/Fe] abundance plane and the T_eff-log(L/L_sun) evolutionary-position
panel with log-scaled hexbin density.  Luminosity uses the current criterion
constants 4.4377 and 5772 K.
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
from scipy.ndimage import gaussian_filter

DEFAULT_MASS_SUN = 0.8
LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
STATS_DIR = SEARCH_ROOT / "figures/stats"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-csv", type=Path,
                   default=SEARCH_ROOT / "uncertainty/p_cemp_final_m1.csv.gz")
    p.add_argument("--outdir", type=Path,
                   default=Path(os.environ.get(
                       "LGADNET_FIGURE_DIR", SEARCH_ROOT / "figures")))
    return p.parse_args()


def kde_density_ordered(x, y, bins=256, sigma=2.0):
    """Grid-based Gaussian-smoothed density for ordered density-scatter plotting.

    A fine 2-D histogram is smoothed with a Gaussian kernel; evaluating
    scipy.stats.gaussian_kde directly at 126k points would be O(N^2).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    hist, xedges, yedges = np.histogram2d(x, y, bins=bins)
    hist = gaussian_filter(hist, sigma=sigma)
    ix = np.clip(np.searchsorted(xedges, x) - 1, 0, bins - 1)
    iy = np.clip(np.searchsorted(yedges, y) - 1, 0, bins - 1)
    z = hist[ix, iy]
    idx = np.argsort(z)
    return x[idx], y[idx], z[idx]


def main() -> int:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.in_csv, engine="python")
    for c in ["TEFF", "LOGG", "FE_H", "C_FE"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    work = df.dropna(subset=["TEFF", "LOGG", "FE_H", "C_FE"]).copy()

    teff = work["TEFF"].to_numpy(float)
    logg = work["LOGG"].to_numpy(float)
    feh = work["FE_H"].to_numpy(float)
    cfe = work["C_FE"].to_numpy(float)

    logll = (
        np.log10(DEFAULT_MASS_SUN)
        + np.log10(10 ** 4.4377 / 10 ** logg)
        + 4.0 * np.log10(np.clip(teff, 100.0, None) / 5772.0)
    )

    plt.rcParams.update({
        "font.family": "serif", "font.size": 20,
        "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.default": "regular",
        "axes.linewidth": 1.2,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

    x1, y1, z1 = kde_density_ordered(feh, cfe)
    sc1 = ax1.scatter(x1, y1, c=z1, s=2, cmap="coolwarm", alpha=0.75,
                      edgecolor="none", rasterized=True)
    ax1.axhline(0.7, color="darkred", ls="--", lw=1.5)
    ax1.set_xlabel("[Fe/H] (dex)", fontsize=24)
    ax1.set_ylabel("[C/Fe] (dex)", fontsize=24)
    ax1.set_xlim(-4.0, -1.0)
    ax1.set_ylim(-0.5, 3.5)
    ax1.tick_params(axis="both", labelsize=22)
    ax1.text(0.03, 0.96, "(a)", transform=ax1.transAxes, fontsize=24,
             fontweight="bold", va="top")

    x2, y2, z2 = kde_density_ordered(teff, logll)
    sc2 = ax2.scatter(x2, y2, c=z2, s=2, cmap="coolwarm", alpha=0.75,
                      edgecolor="none", rasterized=True)
    # Empirical trend: median log(L/Lsun) in 250 K Teff bins, bins with >=30 stars.
    bin_edges = np.arange(3500.0, 6750.0 + 250.0, 250.0)
    trend_t, trend_l = [], []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        m = (teff >= lo) & (teff < hi)
        if m.sum() >= 30:
            trend_t.append(float(np.median(teff[m])))
            trend_l.append(float(np.median(logll[m])))
    ax2.plot(trend_t, trend_l, color="darkblue", ls="--", lw=2.0)
    ax2.set_xlabel(r"$T_{\rm eff}$ (K)", fontsize=24)
    ax2.set_ylabel(r"$\log(L/L_\odot)$", fontsize=24)
    ax2.set_xlim(6800, 3500)
    ax2.set_ylim(0, 3.5)
    ax2.tick_params(axis="both", labelsize=22)
    ax2.text(0.03, 0.96, "(b)", transform=ax2.transAxes, fontsize=24,
             fontweight="bold", va="top")
    cbar = fig.colorbar(sc2, ax=ax2, fraction=0.046, pad=0.02)
    cbar.set_label("density", fontsize=20)
    cbar.ax.tick_params(labelsize=18)

    fig.tight_layout(pad=1.2, w_pad=0.8)

    out_pdf = args.outdir / "cemp_parameter_density_reliable.pdf"
    out_png = args.outdir / "cemp_parameter_density_reliable.png"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    stats = {
        "n_input": int(len(df)),
        "n_valid_parameter_rows": int(len(work)),
        "Teff_median": float(work["TEFF"].median()),
        "Logg_median": float(work["LOGG"].median()),
        "FeH_median": float(work["FE_H"].median()),
        "CFe_median": float(work["C_FE"].median()),
        "logLLodot_median": float(np.median(logll)),
        "n_feh_lt_minus3": int((feh < -3.0).sum()),
        "n_cfe_gt_2": int((cfe > 2.0).sum()),
        "n_feh_lt_minus25": int((feh < -2.5).sum()),
        "n_cfe_gt_1": int((cfe > 1.0).sum()),
    }
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATS_DIR / "cemp_parameter_density_reliable_stats.json", "w") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("Reliable CEMP parameter-space plot")
    print("=" * 70)
    print(f"Input rows: {len(df):,}")
    print(f"Valid parameter rows: {len(work):,}")
    print(f"[Fe/H] median: {stats['FeH_median']:.3f}")
    print(f"[C/Fe] median: {stats['CFe_median']:.3f}")
    print(f"[Fe/H] < -3.0: {stats['n_feh_lt_minus3']:,}")
    print(f"[C/Fe] > 2.0: {stats['n_cfe_gt_2']:,}")
    print(f"PDF: {out_pdf}")
    print(f"PNG: {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
