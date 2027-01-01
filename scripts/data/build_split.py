#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the per-class [Fe/H] x [C/Fe] stratified train/validation/test split.

This script creates the training/validation/test split tables and defines the
per-class binning scheme used by the stratification figure. The shared
Aoki classification function lives in scripts/utils.py.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import LABELS_DIR, SPLIT_DIR  # noqa: E402
from utils import classify  # noqa: E402

SRC = LABELS_DIR / "spectrum_labels_usable.csv"
OUT_DEFAULT = SPLIT_DIR
SEED_SPLIT = 42

# Per-class bin edges; denser around the Aoki criterion boundaries.
SCHEME = {
    "CEMP": dict(cap=None,
                 feh=[-np.inf, -3.5, -3.0, -2.5, -2.2, -1.9, -1.6, -1.0],
                 cfe=[-np.inf, 0.5, 0.7, 0.85, 1.0, 1.3, 1.8, 2.5, np.inf]),
    "MP": dict(cap=300,
               feh=[-np.inf, -3.0, -2.5, -2.2, -1.9, -1.6, -1.3, -1.0],
               cfe=[-np.inf, -0.6, -0.3, 0.0, 0.2, 0.4, 0.55, 0.7]),
    "Other": dict(cap=300,
                  feh=[-1.0, -0.7, -0.4, -0.2, 0.0, 0.2, 0.5, np.inf],
                  cfe=[-np.inf, -0.4, -0.2, -0.05, 0.05, 0.2, 0.4, np.inf]),
}


def sample_cell(g: pd.DataFrame, cap: int | None, key: str) -> pd.DataFrame:
    """Deterministic subsample: sort by obsid, then seed from the cell key."""
    if cap is None or len(g) <= cap:
        return g
    seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
    idx = np.random.default_rng(seed).choice(len(g), size=cap, replace=False)
    return g.iloc[np.sort(idx)]


def build(df: pd.DataFrame, scale: float) -> pd.DataFrame:
    parts = []
    for cls, cfg in SCHEME.items():
        s = df[df["class"] == cls]
        if s.empty:
            continue
        fe = pd.cut(s["FE_H"], cfg["feh"], include_lowest=True)
        ce = pd.cut(s["C_FE"], cfg["cfe"], include_lowest=True)
        if fe.isna().any() or ce.isna().any():
            raise ValueError(f"{cls}: samples fall outside the bin edges; widen them")
        s = s.assign(_cell=fe.astype(str) + "|" + ce.astype(str))
        cap = None if cfg["cap"] is None else max(1, int(round(cfg["cap"] * scale)))
        for key, g in s.groupby("_cell", sort=True):
            parts.append(sample_cell(g.sort_values("obsid"), cap, f"{cls}|{key}"))
    out = pd.concat(parts, ignore_index=True)
    return out.drop(columns=[c for c in ("_cell",) if c in out.columns])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=300, help="per-cell cap for MP/Other")
    ap.add_argument("--val-cap", type=int, default=43, help="per-cell cap for validation")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    a = ap.parse_args()
    if a.cap <= 0:
        ap.error("--cap must be a positive integer")
    if a.val_cap < 0:
        ap.error("--val-cap must be non-negative")
    for cls in ("MP", "Other"):
        SCHEME[cls]["cap"] = a.cap

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(SRC)
    t["class"] = classify(t)
    print(f"[1] {len(t):,} spectra / {t.uid.nunique():,} stars", flush=True)

    uids = np.array(sorted(t.uid.unique()))
    perm = np.random.default_rng(SEED_SPLIT).permutation(len(uids))
    n = len(uids)
    sets = {
        "train": set(uids[perm[:int(0.7 * n)]]),
        "val": set(uids[perm[int(0.7 * n):int(0.8 * n)]]),
        "test": set(uids[perm[int(0.8 * n):]]),
    }
    print("[2] 7:1:2 split by uid (same as v1, seed=42)", flush=True)

    tr = build(t[t.uid.isin(sets["train"])], 1.0)
    va = build(t[t.uid.isin(sets["val"])], a.val_cap / a.cap)
    te = t[t.uid.isin(sets["test"])].reset_index(drop=True)
    tr.to_csv(out / "train.csv", index=False)
    va.to_csv(out / "val.csv", index=False)
    te.to_csv(out / "test.csv", index=False)

    for nm, d in [("train", tr), ("val", va), ("test", te)]:
        g = d["class"].value_counts(); tot = len(d)
        if tot == 0:
            print(f"    {nm:5s}      0 rows", flush=True)
            continue
        print(f"    {nm:5s} {tot:7,} rows | CEMP {g.get('CEMP',0):6,} ({100*g.get('CEMP',0)/tot:5.1f}%) "
              f"MP {g.get('MP',0):6,} ({100*g.get('MP',0)/tot:5.1f}%) "
              f"Other {g.get('Other',0):7,} ({100*g.get('Other',0)/tot:5.1f}%)", flush=True)

    print("[3] self-check", flush=True)
    print(f"    train&val={len(sets['train']&sets['val'])}  "
          f"train&test={len(sets['train']&sets['test'])}  "
          f"val&test={len(sets['val']&sets['test'])}", flush=True)
    print(f"    spectrum-level train/val/test = {len(tr):,}/{len(va):,}/{len(te):,}", flush=True)
    print(f"    output {out}", flush=True)


if __name__ == "__main__":
    main()
