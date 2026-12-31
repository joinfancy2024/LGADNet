#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training sample before and after the per-cell cap in the ([Fe/H], [C/Fe])
plane, with the cell edges of data/build_split.py overlaid.

Inputs:
  labels/spectrum_labels_usable.csv
  split_v2/train.csv
Output:
  bins_plane_before_after.pdf / .png (LGADNET_FIGURE_DIR, default SEARCH_ROOT/figures)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = SCRIPTS_ROOT / "data"
sys.path.insert(0, str(SCRIPTS_ROOT))
sys.path.insert(0, str(DATA_DIR))
from build_split import SCHEME  # noqa: E402
from utils import classify  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = LGADNET_ROOT
DEFAULT_FIGURE_DIR = Path(os.environ.get(
    "LGADNET_FIGURE_DIR",
    SEARCH_ROOT / "figures",
))
OUTDIR = Path(os.environ.get("OUTDIR", DEFAULT_FIGURE_DIR))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "pdf.fonttype": 42,
    "font.size": 11, "axes.labelsize": 13, "axes.titlesize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 9.5,
})


def main() -> None:
    t = pd.read_csv(ROOT / "labels/spectrum_labels_usable.csv")
    t["cls"] = classify(t)
    tr = pd.read_csv(ROOT / "split_v2/train.csv")

    uids = np.array(sorted(t.uid.unique()))
    n = len(uids)
    perm = np.random.default_rng(42).permutation(n)
    before = t[t.uid.isin(set(uids[perm[: int(0.7 * n)]]))]

    XMIN, XMAX, YMIN, YMAX = -4.6, 1.1, -1.3, 2.0
    COL = {"CEMP": "tab:red", "MP": "tab:blue", "Other": "0.45"}

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)
    for ax, (df, lab) in zip(axes, [(before, "Before balancing"),
                                    (tr, "After balancing")]):
        for cls in ("Other", "MP", "CEMP"):
            d = df[df.cls == cls]
            ax.scatter(
                d.FE_H, d.C_FE,
                s=2.5 if cls == "Other" else 5,
                c=COL[cls],
                alpha=0.22 if cls == "Other" else 0.5,
                lw=0, rasterized=True,
            )

        # cell edges
        for x in [e for e in SCHEME["MP"]["feh"] if np.isfinite(e)]:
            ax.plot([x, x], [YMIN, 0.7], color="k", lw=0.6, alpha=0.55,
                    zorder=4)
        for y in [e for e in SCHEME["MP"]["cfe"] if np.isfinite(e)]:
            ax.plot([XMIN, -1.0], [y, y], color="k", lw=0.6, alpha=0.55,
                    zorder=4)
        for x in [e for e in SCHEME["Other"]["feh"] if np.isfinite(e)]:
            ax.plot([x, x], [YMIN, YMAX], color="k", lw=0.6, alpha=0.55,
                    zorder=4)
        for y in [e for e in SCHEME["Other"]["cfe"] if np.isfinite(e)]:
            ax.plot([-1.0, XMAX], [y, y], color="k", lw=0.6, alpha=0.55,
                    zorder=4)

        ax.axhline(0.7, color="k", ls="-.", lw=1.2, zorder=5)
        ax.axvline(-1.0, color="k", ls="--", lw=1.2, zorder=5)
        ax.set_xlim(XMIN, XMAX)
        ax.set_ylim(YMIN, YMAX)
        ax.set_xlabel("[Fe/H]")
        ax.set_title(lab + "  (N = "
                     + f"{len(df):,}".replace(",", "\u2009") + ")")

    axes[0].set_ylabel("[C/Fe]")
    handles = [
        Line2D([], [], marker="o", ls="", color=COL[c], label=lab,
               markersize=8, alpha=0.7)
        for c, lab in [("CEMP", "CEMP"), ("MP", "MP-no-CEMP"),
                       ("Other", "Other")]
    ]
    handles += [
        Line2D([], [], color="k", ls="-.", lw=1.2,
               label=r"[C/Fe] $=0.7$"),
        Line2D([], [], color="k", ls="--", lw=1.2,
               label=r"[Fe/H] $=-1$"),
        Line2D([], [], color="k", lw=0.6, alpha=0.55,
               label="cell edges"),
    ]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.995), ncol=6,
               frameon=False, columnspacing=1.1,
               handletextpad=0.45, borderaxespad=0.1)

    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.165,
                        top=0.832, wspace=0.06)
    out = OUTDIR / "bins_plane_before_after.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print("saved", out, len(before), len(tr))


if __name__ == "__main__":
    main()
