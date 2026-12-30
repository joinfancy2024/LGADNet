#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Liu et al. (2026) comparison: CEMP and EMP [Fe/H], [C/Fe] 1x4 figure.

Color indicates agreement with Liu+2026:
  CEMP panels: this work classifies the source as CEMP.
  EMP panels : this work predicts [Fe/H] < -3.
The input files are the D9_L2 candidate-A comparison tables.
"""
import os
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
DEFAULT_SRC = SEARCH_ROOT / "liu_compare/liu_vs_ours_fate_D9L2.csv"
DEFAULT_CEMP = SEARCH_ROOT / "liu_compare/cemp_uids_D9L2.csv"
DEFAULT_OUT = SEARCH_ROOT / "figures"

C_AGREE = "#2E6F9E"
C_DIFF = "#B25A5A"


def stats_box(ax, x, y, extra=None):
    err = y - x
    bias = np.mean(err)
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    lines = [
        f"bias = {bias:+.3f}",
        f"MAE = {mae:.3f}",
        f"RMSE = {rmse:.3f}",
    ]
    ax.text(0.955, 0.045, "\n".join(lines), transform=ax.transAxes,
            fontsize=6.2, va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="wheat",
                      edgecolor="none", alpha=0.8))


def draw_scatter(ax, x, y, agree):
    ax.scatter(x[~agree], y[~agree], s=3.0, c=C_DIFF, alpha=0.55,
               edgecolors="none", rasterized=True)
    ax.scatter(x[agree], y[agree], s=3.0, c=C_AGREE, alpha=0.55,
               edgecolors="none", rasterized=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--cemp-cat", type=Path, default=DEFAULT_CEMP)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.default": "regular",
        "font.size": 8.5,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    d = pd.read_csv(args.src)
    cemp_uids = set(pd.read_csv(args.cemp_cat, usecols=["uid"]).uid)
    emp = d[d.FeH < -3].copy()

    specs = [
        (d, "FeH", "FE_H", r"$[{\rm Fe/H}]$", "CEMP [Fe/H]",
         d.uid.isin(cemp_uids), [], False),
        (d, "CFe", "C_FE", r"$[{\rm C/Fe}]$", "CEMP [C/Fe]",
         d.uid.isin(cemp_uids), [], False),
        (emp, "FeH", "FE_H", r"$[{\rm Fe/H}]$", "EMP [Fe/H]",
         emp.FE_H < -3, [], True),
        (emp, "CFe", "C_FE", r"$[{\rm C/Fe}]$", "EMP [C/Fe]",
         emp.FE_H < -3, [], False),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.1), layout="constrained")

    for i, (ax, (data, xcol, ycol, lab, title, agree, extra, draw_thresh)) in enumerate(
            zip(axes, specs)):
        x = data[xcol].to_numpy()
        y = data[ycol].to_numpy()
        agree = np.asarray(agree, dtype=bool)

        draw_scatter(ax, x, y, agree)

        lo = min(x.min(), y.min())
        hi = max(x.max(), y.max())
        pad = 0.06 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k-.", lw=0.9,
                alpha=0.8)
        if draw_thresh:
            ax.axhline(-3.0, color="black", ls="--", lw=0.8, alpha=0.8)
            ax.axvline(-3.0, color="black", ls="--", lw=0.8, alpha=0.8)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        stats_box(ax, x, y, extra)
        ax.set_xlabel(f"Reference {lab} (dex)", fontsize=8.5)
        ax.set_ylabel(f"Predicted {lab} (dex)", fontsize=8.5)
        ax.text(0.03, 0.965, f"({chr(97+i)}) {title.split()[0]}",
                transform=ax.transAxes, fontsize=8.5, va="top", ha="left")
        ax.tick_params(labelsize=7.5, length=2.5, width=0.6)
        ax.grid(False)
        print(
            f"panel {chr(97+i)} {title}: n={len(data)}, "
            f"consistent={int(agree.sum())}"
        )

    handles = [
        Line2D([0], [0], marker="o", ls="", markersize=4,
               markerfacecolor=C_AGREE, markeredgecolor="none",
               label="consistent with reference"),
        Line2D([0], [0], marker="o", ls="", markersize=4,
               markerfacecolor=C_DIFF, markeredgecolor="none",
               label="differs from reference"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2,
               fontsize=7.5, frameon=False, handletextpad=0.3,
               columnspacing=1.5)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / "fig_liu_emp_compare.png"
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
