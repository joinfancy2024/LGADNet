#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Distribution of [C/Fe] against the CEMP classification confidence.

The reliable CEMP candidates are split into high, medium and low confidence
and drawn in three colours:
  high   : P_CEMP >= 0.9
  medium : 0.7 <= P_CEMP < 0.9
  low    : P_CEMP < 0.7
The vertical dashed line marks [C/Fe] = 0.7; horizontal dotted lines mark the
confidence thresholds P = 0.7 and 0.9.
"""

from __future__ import annotations
import os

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
OUT = Path(os.environ.get("LGADNET_FIGURE_DIR", SEARCH_ROOT / "figures"))

HIGH, MID, LOW = "#123a5c", "#2f6f8f", "#b8862b"


def main() -> int:
    p = pd.read_csv(
        SEARCH_ROOT / "uncertainty/p_cemp_final_m1.csv.gz",
        usecols=["uid", "P_CEMP", "C_FE", "FE_H", "LOGG", "TEFF"],
    )
    fin = p.copy()

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.default": "regular",
        "font.size": 7.5, "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.4, 3.0), layout="constrained")

    tiers = [
        (r"$P \geq 0.9$", fin.P_CEMP >= 0.9, HIGH),
        (r"$0.7 \leq P < 0.9$",
         (fin.P_CEMP >= 0.7) & (fin.P_CEMP < 0.9), MID),
        (r"$P < 0.7$", fin.P_CEMP < 0.7, LOW),
    ]
    for lab, m, col in tiers:
        ax.scatter(
            fin.C_FE[m], fin.P_CEMP[m], s=2.5, c=col, alpha=0.6,
            edgecolors="none", rasterized=True,
            label=lab + ": " + f"{int(m.sum()):,}".replace(",", " ")
            + " stars",
        )

    ax.axvline(0.7, color="0.3", lw=1.2, ls="--")
    ax.text(0.655, 0.345, "[C/Fe] = 0.7", fontsize=7, color="0.3", ha="right")
    for y in (0.7, 0.9):
        ax.axhline(y, color="0.6", lw=0.8, ls=":")

    ax.set_xlabel(r"[C/Fe]", fontsize=8.5)
    ax.set_ylabel(r"Classification confidence $P$", fontsize=8.5)
    ax.set_xlim(-0.15, 3.45)
    ax.set_ylim(0.25, 1.02)
    ax.legend(
        fontsize=6.5, frameon=False, loc="lower right", markerscale=2.6,
        handletextpad=0.3, borderaxespad=0.5, labelspacing=0.45,
        alignment="left",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "fig_test_pcemp.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(out)
    print(
        f"high {int((fin.P_CEMP>=0.9).sum()):,}  "
        f"medium {int(((fin.P_CEMP>=0.7)&(fin.P_CEMP<0.9)).sum()):,}  "
        f"low {int((fin.P_CEMP<0.7).sum()):,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
