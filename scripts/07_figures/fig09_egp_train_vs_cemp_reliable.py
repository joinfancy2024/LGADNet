#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EGP distribution comparison (training CEMP vs final CMD-retained candidates).

Draws the EGP density distribution of the training CEMP sample and of the final
CEMP candidate sample, with the median of each distribution marked by a dashed
line. Output goes to LGADNET_FIGURE_DIR (default SEARCH_ROOT/figures); stats json goes to
search_A_D9L2/figures/stats.

Inputs (defaults):
    search_A_D9L2/egp/rep_egp.csv
        sample == "final" for reliable CEMP candidates
        sample == "train" for training CEMP objects
Output:
    egp_train_vs_cemp_reliable.{pdf,png} + stats json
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
from scipy.stats import gaussian_kde

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
DEFAULT_INPUT_CSV = SEARCH_ROOT / "egp/rep_egp.csv"
DEFAULT_OUTDIR = Path(os.environ.get(
    "LGADNET_FIGURE_DIR", SEARCH_ROOT / "figures",
))
STATS_DIR = SEARCH_ROOT / "figures/stats"
DEFAULT_PREFIX = "egp_train_vs_cemp_reliable"

# Values quoted in the paper; the run self-checks against them.
EXPECTED_TRAIN_N = 2045
EXPECTED_FINAL_N = 126262
EXPECTED_TRAIN_MEDIAN = -0.8051
EXPECTED_FINAL_MEDIAN = -0.7991


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    p.add_argument("--prefix", type=str, default=DEFAULT_PREFIX)
    p.add_argument("--bins", type=int, default=45)
    return p.parse_args()


def load_egp(path: Path, sample: str) -> np.ndarray:
    table = pd.read_csv(path, engine="python")
    if "sample" in table.columns:
        table = table[table["sample"] == sample].copy()
    if "EGP_status" in table.columns:
        table = table[table["EGP_status"].eq("success")]
    egp = pd.to_numeric(table["EGP"], errors="coerce")
    egp = egp.replace([np.inf, -np.inf], np.nan).dropna()
    return egp.to_numpy(float)


def summarize(v: np.ndarray) -> dict:
    s = pd.Series(v)
    return {"n": int(s.size), "p01": float(s.quantile(0.01)),
            "p50": float(s.quantile(0.50)), "p99": float(s.quantile(0.99))}


def kde_line(v, grid):
    if v.size < 2 or np.allclose(v, v[0]):
        return np.zeros_like(grid)
    return gaussian_kde(v)(grid)


def check_against_paper(ts: dict, fs: dict) -> bool:
    ok = (ts["n"] == EXPECTED_TRAIN_N and fs["n"] == EXPECTED_FINAL_N
          and abs(ts["p50"] - EXPECTED_TRAIN_MEDIAN) < 5e-4
          and abs(fs["p50"] - EXPECTED_FINAL_MEDIAN) < 5e-4)
    print(f"training CEMP EGP: n={ts['n']:,}, median={ts['p50']:.4f} "
          f"(expected {EXPECTED_TRAIN_N:,}, {EXPECTED_TRAIN_MEDIAN})")
    print(f"final candidates EGP: n={fs['n']:,}, median={fs['p50']:.4f} "
          f"(expected {EXPECTED_FINAL_N:,}, {EXPECTED_FINAL_MEDIAN})")
    print(f"counts and medians match the paper: {ok}")
    return ok


def main() -> int:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    train = load_egp(args.input_csv, "train")
    final = load_egp(args.input_csv, "final")
    ts, fs = summarize(train), summarize(final)
    check_against_paper(ts, fs)

    q_low = min(ts["p01"], fs["p01"])
    q_high = max(ts["p99"], fs["p99"])
    span = max(q_high - q_low, 1e-6)
    xlim = (q_low - 0.08 * span, q_high + 0.18 * span)
    grid = np.linspace(xlim[0], xlim[1], 700)

    plt.rcParams.update({"font.family": "serif", "font.size": 20,
                         "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif"],
                         "mathtext.fontset": "custom",
                         "mathtext.rm": "Times New Roman",
                         "mathtext.it": "Times New Roman:italic",
                         "mathtext.bf": "Times New Roman:bold",
                         "mathtext.default": "regular",
                         "axes.linewidth": 1.2,
                         "pdf.fonttype": 42, "ps.fonttype": 42})

    blue, red = "#2454A6", "#B5392D"
    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    ax.plot(grid, kde_line(train, grid), color=blue, lw=3.0, label="training CEMP")
    ax.plot(grid, kde_line(final, grid), color=red, lw=3.0, label="reliable CEMP candidates")
    ax.axvline(ts["p50"], color=blue, ls="--", lw=2.0, alpha=0.9)
    ax.axvline(fs["p50"], color=red, ls="--", lw=2.0, alpha=0.9)
    ax.set_xlabel("EGP", fontsize=24)
    ax.set_ylabel("density", fontsize=24)
    ax.set_xlim(*xlim)
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="both", labelsize=22)
    ax.legend(loc="upper right", fontsize=22, frameon=True, framealpha=0.95)
    fig.tight_layout()

    out_pdf = args.outdir / f"{args.prefix}.pdf"
    out_png = args.outdir / f"{args.prefix}.png"
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    STATS_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATS_DIR / f"{args.prefix}_stats.json", "w") as fh:
        json.dump({"train": ts, "final": fs, "xlim": list(xlim)},
                  fh, ensure_ascii=False, indent=2)

    print(f"PDF: {out_pdf}")
    print(f"PNG: {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
