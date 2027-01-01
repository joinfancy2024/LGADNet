#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GALAH DR4 external validation figure: four-parameter comparison.

Style follows scripts/utils.py (Times New Roman).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import EVALUATION_DIR, FIGURES_DIR  # noqa: E402
from utils import apply_style, diagonal_panel, density_colorbar  # noqa: E402

OUTDIR = FIGURES_DIR


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    apply_style()

    m = pd.read_csv(EVALUATION_DIR / "matched_uid_3arcsec.csv.gz")
    print(f"Matched samples: {len(m):,}")

    # Panel order: log g, Teff, [C/Fe], [Fe/H]
    specs = [
        ("galah_logg", "lamost_logg", r"GALAH $\log g$ (dex)", r"Predicted $\log g$ (dex)"),
        ("galah_teff", "lamost_teff", r"GALAH $T_{\rm eff}$ (K)", r"Predicted $T_{\rm eff}$ (K)"),
        ("galah_c_fe", "lamost_c_fe", "GALAH [C/Fe] (dex)", "Predicted [C/Fe] (dex)"),
        ("galah_fe_h", "lamost_fe_h", "GALAH [Fe/H] (dex)", "Predicted [Fe/H] (dex)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5), layout="constrained")
    stats = []
    for ax, (gcol, lcol, xlab, ylab) in zip(axes, specs):
        st = diagonal_panel(
            ax,
            m[gcol].values.astype(float),
            m[lcol].values.astype(float),
            xlab,
            ylab,
            letter=None,
        )
        stats.append((gcol, st))
        ax.legend(fontsize=15, loc="lower right")
    density_colorbar(fig, axes)
    fig.savefig(OUTDIR / "galah_params.pdf")
    fig.savefig(OUTDIR / "galah_params.png")
    plt.close(fig)

    for name, s in stats:
        print(
            f"  {name:12s} n={s['n']:,} bias={s['bias']:+.3f} "
            f"scatter={s['scatter']:.3f} MAE={s['mae']:.3f} RMSE={s['rmse']:.3f}"
        )


if __name__ == "__main__":
    main()
