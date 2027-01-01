#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent-test-set performance figure for the final model.

Four parameter panels: log g, Teff, [C/Fe], and [Fe/H].  Styling follows scripts/utils.py: Times New Roman, inward ticks with top/right
ticks, percentile-based axis limits, y=x dash-dotted line, green dashed
+/-3 sigma lines, and a wheat statistics box giving bias, MAE and RMSE.

Input:  outputs/evaluation/test_predictions_mean_top3.npz
Output: outputs/figures/prediction_comparison_test.pdf / .png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import EVALUATION_DIR, FIGURES_DIR  # noqa: E402
from utils import apply_style, diagonal_panel, density_colorbar  # noqa: E402

DEFAULT_NPZ = EVALUATION_DIR / "test_predictions_mean_top3.npz"
DEFAULT_OUT = FIGURES_DIR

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

    a.outdir.mkdir(parents=True, exist_ok=True)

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
