#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Streaming DR12 inference for candidate A, using D9_L2 preprocessing.

Candidate A = mean of three shared_only + orig_pre checkpoints:
  ep025, ep021, ep013

D9_L2 preprocessing is copied from
scripts/00_data/090_build_D9_globalnorm.py:
  raw FLUX -> rest wavelength -> interpolate 3900-8800 A (1 A grid)
  -> per-spectrum L2 direction normalization scaled to RMS=1
  (no SavGol, no polynomial continuum, no mean/std standardization).
"""
from __future__ import annotations
import os

import argparse
import gzip
import importlib.util
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from astropy.io import fits
from scipy.interpolate import interp1d

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
SPLIT = Path(os.environ.get(
    "LGADNET_SPLIT_DIR", LGADNET_ROOT / "dr12_fits/split_all",
))
MANIFEST = Path(os.environ.get(
    "LGADNET_MANIFEST_DIR", LGADNET_ROOT / "manifests",
))
OUT = SEARCH_ROOT / "stream"
WL = np.arange(3900.0, 8801.0, 1.0)
WEIGHTS = [
    LGADNET_ROOT / "globalnorm_exp/out_S7_shared_only_L2/S7_shared_only_L2_ep025_v0.0740.pth",
    LGADNET_ROOT / "globalnorm_exp/out_S7_shared_only_L2/S7_shared_only_L2_ep021_v0.0744.pth",
    LGADNET_ROOT / "globalnorm_exp/out_S7_shared_only_L2/S7_shared_only_L2_ep013_v0.0758.pth",
]

# Reuse existing metadata/classification definitions only; old model/preproc are not used.
_spec = importlib.util.spec_from_file_location(
    "dr12_predict_meta", LGADNET_ROOT / "pipeline/01_predict_lgadnet_dr12.py"
)
predmeta = importlib.util.module_from_spec(_spec)
sys.modules["dr12_predict_meta"] = predmeta
_spec.loader.exec_module(predmeta)

# Reuse the candidate-A model definition from the clean training script.
_spec2 = importlib.util.spec_from_file_location(
    "candidate_a_model", SCRIPTS_ROOT / "01_train/091_train_s7_shared_head.py"
)
sh = importlib.util.module_from_spec(_spec2)
sys.modules["candidate_a_model"] = sh
_spec2.loader.exec_module(sh)


def load_names(shard: str, part: int, part_size: int, manifest_dir: Path) -> list[str]:
    part_file = manifest_dir / "parts" / f"{shard}_p{part:04d}.txt"
    if part_file.exists():
        return [n for n in part_file.read_text().split("\n") if n]
    man = manifest_dir / f"{shard}.txt"
    if not man.exists():
        raise SystemExit(f"missing manifest {man}")
    names = [n for n in man.read_text().split("\n") if n]
    return names[part * part_size:(part + 1) * part_size]


def read_done(path: Path, cols: list[str], key: str) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    try:
        return pd.read_csv(path, usecols=lambda c: c in cols, dtype={key: str})
    except Exception as exc:
        print(f"  [warn] {path.name} read error ({type(exc).__name__}); using readable rows", flush=True)
        good = []
        with gzip.open(path, "rt") as fh:
            header = fh.readline()
            for line in fh:
                if line.count(",") >= len(cols) - 1:
                    good.append(line)
        return pd.read_csv(io.StringIO(header + "".join(good)))


def append_gz(path: Path, df: pd.DataFrame) -> None:
    if df.empty:
        return
    with gzip.open(path, "at", compresslevel=6, newline="") as fh:
        df.to_csv(fh, header=not path.exists() or path.stat().st_size == 0, index=False)
        fh.flush()


def _d9_l2_from_arrays(w: np.ndarray, f: np.ndarray, z: float) -> tuple[np.ndarray | None, str]:
    """Apply the exact D9_L2 preprocessing to WAVELENGTH/FLUX arrays."""
    if not np.isfinite(z) or z <= -1.0:
        return None, "invalid_z"
    finite = np.isfinite(w) & np.isfinite(f) & (w > 0)
    wr = w[finite] / (1.0 + float(z))
    ff = f[finite]
    if wr.size < 4:
        return None, "too_few_points"
    order = np.argsort(wr)
    wr = wr[order]
    ff = ff[order]
    uw, ui = np.unique(wr, return_index=True)
    wr = wr[ui]
    ff = ff[ui]
    m = (wr >= WL[0]) & (wr <= WL[-1])
    wr = wr[m]
    ff = ff[m]
    if wr.size < 4:
        return None, "too_few_points_in_range"
    try:
        interp = interp1d(
            wr, ff, kind="cubic", bounds_error=False, fill_value=(ff[0], ff[-1])
        )
        fi = np.asarray(interp(WL), dtype=np.float64)
    except Exception:
        return None, "interp_error"
    if not np.all(np.isfinite(fi)):
        return None, "non_finite"
    rms = float(np.sqrt(np.mean(fi * fi)))
    if not np.isfinite(rms) or rms <= 0:
        return None, "bad_rms"
    return (fi / rms).astype(np.float32), "success"


def d9_l2_from_fits(path: str | Path, z: float) -> tuple[np.ndarray | None, str]:
    """Compatibility wrapper; main() opens each FITS only once."""
    try:
        with fits.open(path, memmap=False) as h:
            d = h[1].data
            w = np.asarray(d["WAVELENGTH"], dtype=np.float64).ravel()
            f = np.asarray(d["FLUX"], dtype=np.float64).ravel()
    except Exception:
        return None, "fits_read_error"
    return _d9_l2_from_arrays(w, f, z)


def load_ensemble(weight_paths: list[Path], device: torch.device):
    models, means, stds = [], [], []
    for wp in weight_paths:
        if not wp.exists():
            raise SystemExit(f"missing weight: {wp}")
        ck = torch.load(wp, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        model = sh.LGADNet(
            num_label=int(cfg.get("num_label", 4)),
            len_spectrum=int(cfg.get("len_spectrum", 4901)),
            hidden_channels=int(cfg.get("hidden_channels", 64)),
            dropout=float(cfg.get("dropout", 0.2)),
            nhead=int(cfg.get("nhead", 8)),
            num_layers=int(cfg.get("num_layers", 2)),
            dim_feedforward=int(cfg.get("dim_feedforward", 512)),
            arch=cfg.get("arch", "lgadnet"),
            norm=cfg.get("norm", "bn"),
        )
        model.load_state_dict(ck["model_state_dict"])
        model.to(device)
        model.eval()
        models.append(model)
        means.append(np.asarray(ck["label_mean"], dtype=np.float32))
        stds.append(np.asarray(ck["label_std"], dtype=np.float32))
    return models, means, stds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--part-size", type=int, default=10_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--retry-wait", type=float, default=2.0)
    ap.add_argument("--weights", nargs="+", type=Path, default=WEIGHTS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split-dir", type=Path, default=SPLIT)
    ap.add_argument("--manifest-dir", type=Path, default=MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=0, help="smoke-test only: cap pending rows; 0=all")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    names = load_names(a.shard, a.part, a.part_size, a.manifest_dir)
    if not names:
        print(f"[skip] {a.shard} p{a.part:04d} empty", flush=True)
        return 0
    n_names = len(names)

    out_path = a.out_dir / f"{a.shard}_p{a.part:04d}.csv.gz"
    fail_path = a.out_dir / f"{a.shard}_p{a.part:04d}_failed.csv.gz"
    if a.overwrite:
        for p in (out_path, fail_path):
            p.unlink(missing_ok=True)

    cols = list(predmeta.RESULT_COLUMNS)
    fail_cols = list(predmeta.META_COLUMNS) + ["reason", "attempt"]
    done_df = read_done(out_path, cols, "filename")
    fail_df = read_done(fail_path, fail_cols, "filename")
    done = set(done_df["filename"].astype(str)) if len(done_df) else set()
    attempts: dict[str, int] = {}
    if len(fail_df):
        for name, att in zip(fail_df["filename"].astype(str), fail_df["attempt"]):
            try:
                attempts[name] = max(attempts.get(name, 0), int(float(att)))
            except (TypeError, ValueError):
                attempts[name] = max(attempts.get(name, 0), 1)

    def pending() -> list[str]:
        return [n for n in names if n not in done and attempts.get(n, 0) < a.max_attempts]

    pend = pending()
    if a.limit > 0:
        pend = pend[:a.limit]
    if not pend:
        nfail = sum(1 for n in names if attempts.get(n, 0) >= a.max_attempts)
        print(f"[done] {a.shard} p{a.part:04d}: success {len(done):,}, failed {nfail:,}", flush=True)
        return 0

    device = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    models, means, stds = load_ensemble(a.weights, device)
    shard_dir = a.split_dir / a.shard
    t0 = time.time()
    if done or attempts:
        print(f"[resume] {a.shard} p{a.part:04d}: done {len(done):,}/{n_names:,}, pending {len(pend):,}", flush=True)

    round_no = 0
    while pend:
        round_no += 1
        if round_no > 1:
            time.sleep(a.retry_wait)
            print(f"  retry round {round_no}: {len(pend):,}", flush=True)
        for start in range(0, len(pend), a.batch_size):
            block = pend[start:start + a.batch_size]
            flux_buf, meta_buf, fail_buf = [], [], []
            for name in block:
                src = str(shard_dir / name)
                meta = {col: None for col in predmeta.META_COLUMNS}
                meta.update({"shard": a.shard, "filename": name, "source_path": src})
                try:
                    with fits.open(src, memmap=False) as hdul:
                        hdr = hdul[0].header
                        meta.update(predmeta.metadata_from_header(hdr, src))
                        hz = hdr.get("Z")
                        z = float(hz) if hz is not None else 0.0
                        d = hdul[1].data
                        w = np.asarray(d["WAVELENGTH"], dtype=np.float64).ravel()
                        f = np.asarray(d["FLUX"], dtype=np.float64).ravel()
                except Exception:
                    fail_buf.append({**meta, "reason": "fits_read_error", "attempt": attempts.get(name, 0) + 1})
                    continue
                flux, reason = _d9_l2_from_arrays(w, f, z)
                if flux is None:
                    fail_buf.append({**meta, "reason": reason, "attempt": attempts.get(name, 0) + 1})
                    continue
                flux_buf.append(flux)
                meta_buf.append(meta)

            if flux_buf:
                xb = torch.from_numpy(np.asarray(flux_buf, dtype=np.float32)).to(device)
                preds_phys = []
                with torch.no_grad():
                    for model, mean, std in zip(models, means, stds):
                        pr = model(xb).detach().cpu().numpy().astype(np.float32)
                        preds_phys.append(pr * std.reshape(1, -1) + mean.reshape(1, -1))
                pred = np.mean(np.stack(preds_phys, axis=0), axis=0)
                df = pd.DataFrame(meta_buf)
                for j, lab in enumerate(["LOGG", "TEFF", "C_FE", "FE_H"]):
                    df[lab] = pred[:, j]
                df = predmeta.classify_predictions(df)
                append_gz(out_path, df[cols])
                done.update(df["filename"].astype(str))

            if fail_buf:
                append_gz(fail_path, pd.DataFrame(fail_buf)[fail_cols])
                for r in fail_buf:
                    attempts[r["filename"]] = int(r["attempt"])

            el = time.time() - t0
            print(
                f"  {a.shard} p{a.part:04d} round{round_no} +{len(block):,} "
                f"(success {len(done):,}/{n_names:,}) {el:.0f}s "
                f"{len(done)/max(el,1e-9):.1f}/s",
                flush=True,
            )
        if a.limit > 0:
            break
        pend = pending()

    nfail = sum(1 for n in names if attempts.get(n, 0) >= a.max_attempts)
    print(f"[done] {a.shard} p{a.part:04d}: success {len(done):,}, failed {nfail:,}, elapsed {(time.time()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
