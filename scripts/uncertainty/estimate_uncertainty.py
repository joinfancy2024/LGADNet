#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute uncertainty estimates for all MP candidate sources (D9_L2).

Single-script workflow with three internal stages:
  build      -> uncertainty/mp_obs_paths.csv.gz
  predict    -> uncertainty/preds_mp/preds_shardXX_ofNN.csv.gz
  aggregate  -> uncertainty/mp_uid_uncertainties.csv.gz
  all        -> run the three stages in order

Uncertainty definition:
  - seven checkpoints, grouped by seed:
      s2024: ep025, ep021, ep013 (mean of 3)
      s2025: ep028, ep018, ep013 (mean of 3)
      s2026: ep017 (single checkpoint, intentional)
  - per observation, compute one prediction per seed
  - per uid, each seed's predictions are S/N^2 weighted (snr clipped at 1)
  - per parameter, uncertainty = std across the three seed values (ddof=0)
"""
from __future__ import annotations
import os

import argparse
import gzip
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from utils import PARAMS  # noqa: E402
DEFAULT_OUTDIR = SEARCH_ROOT / "uncertainty"

SOURCES = SEARCH_ROOT / "merged_uid/sources_uid.csv.gz"
EPOCHS = SEARCH_ROOT / "merged_uid/epochs_uid.csv.gz"
MERGED = SEARCH_ROOT / "merged/A_D9L2_dr12_predictions.csv.gz"
STREAM_SCRIPT = SCRIPTS_ROOT / "inference/predict_shards.py"

W_2024 = [
    LGADNET_ROOT / "globalnorm_exp/out_S7_shared_only_L2/S7_shared_only_L2_ep025_v0.0740.pth",
    LGADNET_ROOT / "globalnorm_exp/out_S7_shared_only_L2/S7_shared_only_L2_ep021_v0.0744.pth",
    LGADNET_ROOT / "globalnorm_exp/out_S7_shared_only_L2/S7_shared_only_L2_ep013_v0.0758.pth",
]
W_2025 = [
    LGADNET_ROOT / "globalnorm_exp/out_A_shared_only_seed2025_L2/A_shared_only_seed2025_L2_ep028_v0.0745.pth",
    LGADNET_ROOT / "globalnorm_exp/out_A_shared_only_seed2025_L2/A_shared_only_seed2025_L2_ep018_v0.0753.pth",
    LGADNET_ROOT / "globalnorm_exp/out_A_shared_only_seed2025_L2/A_shared_only_seed2025_L2_ep013_v0.0764.pth",
]
W_2026 = [
    LGADNET_ROOT / "globalnorm_exp/out_A_shared_only_seed2026_L2/A_shared_only_seed2026_L2_ep017_v0.0731.pth",
]
WEIGHTS = W_2024 + W_2025 + W_2026
SEEDS = ["s2024", "s2025", "s2026"]


def load_stream_module():
    spec = importlib.util.spec_from_file_location(
        "stream_d9l2_uncert", STREAM_SCRIPT
    )
    sd = importlib.util.module_from_spec(spec)
    sys.modules["stream_d9l2_uncert"] = sd
    spec.loader.exec_module(sd)
    return sd


def build_obs_manifest(cache: Path) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    print("reading MP source uids...", flush=True)
    src = pd.read_csv(
        SOURCES, usecols=["uid", "is_mp"], dtype={"uid": str}
    )
    uids = set(src.loc[src["is_mp"], "uid"])
    print("MP source uids", len(uids), flush=True)

    pieces = []
    for ch in pd.read_csv(
        EPOCHS,
        usecols=["obsid", "uid", "snrg"],
        chunksize=500_000,
        dtype={"uid": str},
    ):
        z = ch[ch.uid.isin(uids)]
        if len(z):
            pieces.append(z)
    obs = pd.concat(pieces, ignore_index=True)
    print(
        "candidate obs rows",
        len(obs),
        "unique obsid",
        obs.obsid.nunique(),
        "unique uid",
        obs.uid.nunique(),
        flush=True,
    )
    want = set(obs.obsid.astype(np.int64))

    pieces2 = []
    for ch in pd.read_csv(
        MERGED,
        usecols=["obsid", "source_path", "z"],
        chunksize=500_000,
        dtype={"obsid": np.int64},
    ):
        z = ch[ch.obsid.isin(want)]
        if len(z):
            pieces2.append(z)
    meta = pd.concat(pieces2, ignore_index=True).drop_duplicates("obsid")
    print(
        "meta rows",
        len(meta),
        "unique obsid",
        meta.obsid.nunique(),
        flush=True,
    )
    obs = obs.merge(meta, on="obsid", how="left", validate="one_to_one")
    print(
        "missing path",
        int(obs.source_path.isna().sum()),
        "missing z",
        int(obs.z.isna().sum()),
        flush=True,
    )
    obs = obs.dropna(subset=["source_path", "z"])
    obs.to_csv(cache, index=False, compression="gzip")
    print("saved", cache, len(obs), flush=True)


def predict_shard(
    cache: Path,
    pred_dir: Path,
    shard_id: int,
    nshards: int,
    batch_size: int,
    limit: int,
    device_arg: str,
) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)
    out = pred_dir / f"preds_shard{shard_id:02d}_of{nshards:02d}.csv.gz"
    fail = pred_dir / f"failed_shard{shard_id:02d}_of{nshards:02d}.csv.gz"

    obs = pd.read_csv(cache, dtype={"obsid": np.int64, "uid": str})
    obs = obs.reset_index(drop=True)
    obs = obs.iloc[shard_id::nshards].reset_index(drop=True)
    if limit:
        obs = obs.head(limit)

    done = set()
    if out.exists() and out.stat().st_size > 0:
        try:
            done = set(
                pd.read_csv(out, usecols=["obsid"], dtype={"obsid": np.int64}).obsid
            )
        except Exception:
            pass
    obs = obs[~obs.obsid.isin(done)].reset_index(drop=True)
    print(
        f"shard {shard_id}/{nshards}: rows={len(obs):,}, "
        f"already_done={len(done):,}",
        flush=True,
    )
    if len(obs) == 0:
        return

    device = torch.device(
        device_arg if torch.cuda.is_available() or device_arg == "cpu" else "cpu"
    )
    sd = load_stream_module()
    models, means, stds = sd.load_ensemble(WEIGHTS, device)
    print("loaded models", len(models), "on", device, flush=True)

    t0 = time.time()
    nsk = 0
    ndone = 0
    for start in range(0, len(obs), batch_size):
        block = obs.iloc[start:start + batch_size]
        xs = []
        meta = []
        fails = []
        for r in block.itertuples():
            flux, reason = sd.d9_l2_from_fits(r.source_path, r.z)
            if flux is None:
                fails.append({"obsid": r.obsid, "uid": r.uid, "reason": reason})
            else:
                xs.append(flux)
                meta.append((r.obsid, r.uid, r.snrg, r.source_path))

        if xs:
            x = torch.from_numpy(np.stack(xs)).float().to(device)
            outs = []
            with torch.no_grad():
                for m, mu, sd_ in zip(models, means, stds):
                    o = m(x).cpu().numpy() * sd_[None, :] + mu[None, :]
                    outs.append(o)
            # seed averages: 2024 mean of 0..2, 2025 mean 3..5, 2026 model 6
            arrs = [np.mean(outs[0:3], axis=0), np.mean(outs[3:6], axis=0), outs[6]]
            rows = []
            for j, (obsid, uid, snrg, path) in enumerate(meta):
                d = {"obsid": obsid, "uid": uid, "snrg": snrg}
                for k, s in enumerate(SEEDS):
                    for ip, pname in enumerate(PARAMS):
                        d[f"{pname}_{s}"] = float(arrs[k][j, ip])
                rows.append(d)
            df = pd.DataFrame(rows)
            with gzip.open(out, "at", compresslevel=1, newline="") as fh:
                df.to_csv(
                    fh,
                    header=not out.exists() or out.stat().st_size == 0,
                    index=False,
                )
            ndone += len(rows)

        if fails:
            fd = pd.DataFrame(fails)
            with gzip.open(fail, "at", compresslevel=1, newline="") as fh:
                fd.to_csv(
                    fh,
                    header=not fail.exists() or fail.stat().st_size == 0,
                    index=False,
                )
            nsk += len(fails)

        if (start // batch_size) % 20 == 0:
            el = time.time() - t0
            print(
                f"  done {ndone:,}/{len(obs):,} skipped={nsk:,} "
                f"elapsed={el:.1f}s rate={ndone/max(el,1):.1f}/s",
                flush=True,
            )
    print(
        f"finished shard {shard_id}: wrote={ndone:,}, skipped={nsk:,}",
        flush=True,
    )


def aggregate(pred_dir: Path, out_table: Path) -> None:
    out_table.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(pred_dir.glob("preds_shard*_of*.csv.gz"))
    print("files", len(files), flush=True)
    if not files:
        raise SystemExit(f"no prediction shards under {pred_dir}")
    frames = []
    for f in files:
        d = pd.read_csv(f, dtype={"uid": str})
        print(f, len(d), flush=True)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    print(
        "all rows",
        len(d),
        "unique obsid",
        d.obsid.nunique(),
        "unique uid",
        d.uid.nunique(),
        "missing",
        int(d.isna().sum().sum()),
        flush=True,
    )
    assert d.obsid.nunique() == len(d), "duplicate obsid"

    snr = np.clip(d.snrg.to_numpy(np.float64), 1.0, None)
    w = snr ** 2
    uid = d.uid.to_numpy()
    codes, uniques = pd.factorize(uid, sort=False)
    order = np.argsort(codes, kind="stable")
    c = codes[order]
    starts = np.r_[0, np.nonzero(np.diff(c))[0] + 1]
    counts = np.diff(np.r_[starts, len(c)])
    ws = w[order]
    W = np.add.reduceat(ws, starts)

    res = {"uid": uniques[c[starts]], "n_obs": counts}
    for s in SEEDS:
        for pname in PARAMS:
            x = d[f"{pname}_{s}"].to_numpy(np.float64)[order]
            res[f"{pname}_{s}"] = np.add.reduceat(ws * x, starts) / W

    for pname in PARAMS:
        vals = np.column_stack([res[f"{pname}_{s}"] for s in SEEDS])
        res[f"{pname}_ERR"] = np.std(vals, axis=1, ddof=0)

    out = pd.DataFrame(res)
    cols = (
        ["uid", "n_obs"]
        + [f"{pname}_ERR" for pname in PARAMS]
        + [c0 for c0 in out.columns if c0 not in ["uid", "n_obs"] and not c0.endswith("_ERR")]
    )
    out = out[cols]
    out.to_csv(out_table, index=False, compression="gzip")
    print("saved", out_table, len(out), flush=True)
    for pname in PARAMS:
        print(
            pname,
            "ERR median",
            out[f"{pname}_ERR"].median(),
            "p25",
            out[f"{pname}_ERR"].quantile(0.25),
            "p75",
            out[f"{pname}_ERR"].quantile(0.75),
            "max",
            out[f"{pname}_ERR"].max(),
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--stage",
        choices=["build", "predict", "aggregate", "all"],
        default="all",
    )
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    ap.add_argument("--obs-cache", type=Path, default=None)
    ap.add_argument("--pred-dir", type=Path, default=None)
    ap.add_argument("--out-table", type=Path, default=None)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    obs_cache = a.obs_cache or (a.outdir / "mp_obs_paths.csv.gz")
    pred_dir = a.pred_dir or (a.outdir / "preds_mp")
    out_table = a.out_table or (a.outdir / "mp_uid_uncertainties.csv.gz")

    if a.stage in ("build", "all"):
        build_obs_manifest(obs_cache)
    if a.stage in ("predict", "all"):
        predict_shard(
            obs_cache, pred_dir, a.shard_id, a.nshards,
            a.batch_size, a.limit, a.device,
        )
    if a.stage in ("aggregate", "all"):
        aggregate(pred_dir, out_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
