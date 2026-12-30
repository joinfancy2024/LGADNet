#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GALAH DR4 external validation figure: four-parameter comparison.

Style follows scripts/helpers/plot_style.py (Times New Roman, aligned with
pipelines4).  Only the published four-parameter panel figure is produced.
"""
import os
import sys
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
HELPERS = Path(__file__).resolve().parents[1] / "helpers"
sys.path.insert(0, str(HELPERS))
from plot_style import apply_style, diagonal_panel, density_colorbar  # noqa: E402

PAPER = Path(os.environ.get("LGADNET_FIGURE_DIR", SEARCH_ROOT / "figures"))
PAPER.mkdir(parents=True, exist_ok=True)
apply_style()

m = pd.read_csv(LGADNET_ROOT / "galah_validation/matched_uid_3arcsec_D9L2.csv.gz")
print(f"Matched samples: {len(m):,}")

# Panel order follows Fig. 3 (test set) and Fig. 7 (Liu comparison): log g, Teff, [C/Fe], [Fe/H]
specs = [("galah_logg", "lamost_logg", r"GALAH $\log g$ (dex)", r"Predicted $\log g$ (dex)"),
         ("galah_teff", "lamost_teff", r"GALAH $T_{\rm eff}$ (K)", r"Predicted $T_{\rm eff}$ (K)"),
         ("galah_c_fe", "lamost_c_fe", "GALAH [C/Fe] (dex)", "Predicted [C/Fe] (dex)"),
         ("galah_fe_h", "lamost_fe_h", "GALAH [Fe/H] (dex)", "Predicted [Fe/H] (dex)")]

fig, axes = plt.subplots(1, 4, figsize=(20, 5.5), layout="constrained")
stats = []
for k, (ax, (gcol, lcol, xlab, ylab)) in enumerate(zip(axes, specs)):
    st = diagonal_panel(ax, m[gcol].values.astype(float), m[lcol].values.astype(float),
                        xlab, ylab, letter=None)
    stats.append((gcol, st))
    ax.legend(fontsize=15, loc="lower right")
density_colorbar(fig, axes)
fig.savefig(PAPER / "galah_params_1x4.pdf")
fig.savefig(PAPER / "galah_params_1x4.png")
plt.close(fig)

for name, s in stats:
    print(f"  {name:12s} n={s['n']:,} bias={s['bias']:+.3f} scatter={s['scatter']:.3f} "
          f"MAE={s['mae']:.3f} RMSE={s['rmse']:.3f}")
