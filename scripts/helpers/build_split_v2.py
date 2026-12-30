#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build split_v2: per-class [Fe/H] x [C/Fe] stratification.

Differences from split/build_split.py (v1, left untouched):
  * each of the three classes gets its own [Fe/H] and [C/Fe] bin edges,
    placed densely where the Aoki criterion flips
    ([Fe/H] = -1.0 gate, [C/Fe] = 0.7 threshold);
  * CEMP is kept in full, MP and Other are capped per cell (default 300);
  * per-cell subsampling is seeded from the cell key (md5), so the draw is
    reproducible and does not shift when unrelated rows change;
  * the star-level 7:1:2 split (uid, seed 42) and the test set are unchanged.

Usage:
    python build_split_v2.py [--cap 300] [--val-cap 43] [--out split_v2]
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SRC = Path(os.environ.get(
    "LGADNET_LABELS", ROOT / "labels/spectrum_labels_usable.csv"
))
OUT_DEFAULT = Path(os.environ.get(
    "LGADNET_SPLIT_V2_OUT", ROOT / "split_v2"
))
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


def classify(df: pd.DataFrame) -> np.ndarray:
    logl = (np.log10(0.8) + np.log10(10 ** 4.4377 / 10 ** df.LOGG)
            + 4 * np.log10(df.TEFF / 5772.0))
    th = np.where(logl <= 2.3, 0.7, 3.0 - logl)
    return np.where((df.FE_H < -1.0) & (df.C_FE >= th), "CEMP",
                    np.where(df.FE_H < -1.0, "MP", "Other"))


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
        s = df[df.cls == cls]
        if s.empty:
            continue
        fe = pd.cut(s.FE_H, cfg["feh"])
        ce = pd.cut(s.C_FE, cfg["cfe"])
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
    for cls in ("MP", "Other"):
        SCHEME[cls]["cap"] = a.cap

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(SRC)
    t["cls"] = classify(t)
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
    te["cls"] = te["cls"]  # keep column
    tr.to_csv(out / "train.csv", index=False)
    va.to_csv(out / "val.csv", index=False)
    te.to_csv(out / "test_full.csv", index=False)

    for nm, d in [("train", tr), ("val", va), ("test", te)]:
        g = d.cls.value_counts(); tot = len(d)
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
