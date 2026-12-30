#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent-test-set performance figure for the final candidate A model.

Four parameter panels: log g, Teff, [C/Fe], and [Fe/H].  Styling follows scripts/helpers/plot_style.py: Times New Roman, inward ticks with top/right
ticks, percentile-based axis limits, y=x dash-dotted line, green dashed
+/-3 sigma lines, and a wheat statistics box giving bias, MAE and RMSE.
Panels carry no (a)/(b) letters, as in the GALAH comparison figure (Fig. 4).

Input:  globalnorm_exp/out_S7_shared_only_L2/
        S7_shared_only_L2_test_predictions_mean_top3.npz
Output: prediction_comparison_test.pdf / .png
"""

from __future__ import annotations
import os

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
HELPERS = Path(__file__).resolve().parents[1] / "helpers"
sys.path.insert(0, str(HELPERS))
from plot_style import apply_style, diagonal_panel, density_colorbar  # noqa: E402

DEFAULT_NPZ = (
    LGADNET_ROOT / "globalnorm_exp" / "out_S7_shared_only_L2"
    / "S7_shared_only_L2_test_predictions_mean_top3.npz"
)
DEFAULT_OUT = Path(os.environ.get("LGADNET_FIGURE_DIR", SEARCH_ROOT / "figures"))

PARAM_LABELS = [r"$\log g$", r"$T_{\mathrm{eff}}$", "[C/Fe]", "[Fe/H]"]
PARAM_UNITS = ["dex", "K", "dex", "dex"]


def draw_scatter(ax, true: np.ndarray, pred: np.ndarray, idx: int) -> dict:
    """One parameter panel, drawn exactly as in the GALAH figure."""
    st = diagonal_panel(ax, true, pred,
                        f"Reference {PARAM_LABELS[idx]} ({PARAM_UNITS[idx]})",
                        f"Predicted {PARAM_LABELS[idx]} ({PARAM_UNITS[idx]})",
                        letter=None)
    ax.legend(fontsize=15, loc="lower right")
    return st


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()

    z = np.load(a.npz)
    pred = z["preds_orig"].astype(np.float64)
    lab = z["labels_orig"].astype(np.float64)

    apply_style()

    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5), layout="constrained")

    stats = []
    for k in range(4):
        stats.append(draw_scatter(axes[k], lab[:, k], pred[:, k], k))

    density_colorbar(fig, axes)

    out_pdf = a.outdir / "prediction_comparison_test.pdf"
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.with_suffix(".png"))
    plt.close(fig)
    print(f"PDF: {out_pdf}")

    for k, st in enumerate(stats):
        print(f"  {PARAM_LABELS[k]:16s} bias {st['bias']:+8.3f}  MAE {st['mae']:8.3f}"
              f"  RMSE {st['rmse']:8.3f}  n={st['n']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
