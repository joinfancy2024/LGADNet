#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Streaming DR12 inference using the shared spectral preprocessing.

Predictions are the mean of three model checkpoints.

Preprocessing is shared through scripts/utils.py:
  raw FLUX -> rest wavelength -> interpolate 3900-8800 A (1 A grid)
  -> per-spectrum L2 direction normalization scaled to RMS=1
  (no SavGol, no polynomial continuum, no mean/std standardization).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from astropy.io import fits

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import FITS_DIR, MANIFEST_DIR, MODEL_WEIGHTS_DIR, STREAM_DIR  # noqa: E402

OUT = STREAM_DIR
DEFAULT_WEIGHTS_DIR = MODEL_WEIGHTS_DIR
WEIGHTS = [
    DEFAULT_WEIGHTS_DIR / "model_1.pth",
    DEFAULT_WEIGHTS_DIR / "model_2.pth",
    DEFAULT_WEIGHTS_DIR / "model_3.pth",
]

# Reuse shared metadata/classification definitions from scripts/utils.py.
sys.path.insert(0, str(SCRIPTS_ROOT))
import utils as predmeta  # noqa: E402

# Reuse the model definition from the training script.
_spec2 = importlib.util.spec_from_file_location(
    "predict_model", SCRIPTS_ROOT / "training/train_model.py"
)
sh = importlib.util.module_from_spec(_spec2)
sys.modules["predict_model"] = sh
_spec2.loader.exec_module(sh)


def load_names(part: int) -> list[str]:
    mf = MANIFEST_DIR / f"part_{part:04d}.txt"
    if not mf.is_file():
        raise SystemExit(
            f"missing manifest {mf}; run scripts/inference/build_manifests.py first"
        )
    return [line.strip() for line in mf.read_text().splitlines()
            if line.strip()]


def read_done(path: Path, cols: list[str], key: str) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    try:
        return pd.read_csv(path, usecols=lambda c: c in cols, dtype={key: str})
    except Exception as exc:
        print(f"  [warn] {path.name} read error ({type(exc).__name__}); using readable rows", flush=True)
        with gzip.open(path, "rt", newline="") as fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                return pd.DataFrame(columns=cols)
            ncol = len(header)
            rows = [row for row in reader if len(row) == ncol]
        return pd.DataFrame(rows, columns=header)


def append_gz(path: Path, df: pd.DataFrame) -> None:
    if df.empty:
        return
    has_header = path.exists() and path.stat().st_size > 0
    with gzip.open(path, "at", compresslevel=6, newline="") as fh:
        df.to_csv(fh, header=not has_header, index=False)
        fh.flush()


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
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--retry-wait", type=float, default=2.0)
    ap.add_argument("--weights", nargs="+", type=Path, default=WEIGHTS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=0, help="smoke-test only: cap pending rows; 0=all")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.part < 0:
        ap.error("--part must be >= 0")
    if a.batch_size <= 0:
        ap.error("--batch-size must be > 0")
    if a.max_attempts <= 0:
        ap.error("--max-attempts must be > 0")
    if a.retry_wait < 0:
        ap.error("--retry-wait must be >= 0")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    names = load_names(a.part)
    if not names:
        print(f"[skip] part {a.part:04d} empty", flush=True)
        return 0
    n_names = len(names)

    out_path = a.out_dir / f"predictions_p{a.part:04d}.csv.gz"
    fail_path = a.out_dir / f"predictions_p{a.part:04d}_failed.csv.gz"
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
        print(f"[done] part {a.part:04d}: success {len(done):,}, failed {nfail:,}", flush=True)
        return 0

    device = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    if a.device != "cpu" and not torch.cuda.is_available():
        print(f"[warn] requested device {a.device} unavailable; using cpu",
              flush=True)
    models, means, stds = load_ensemble(a.weights, device)
    t0 = time.time()
    if done or attempts:
        print(f"[resume] part {a.part:04d}: done {len(done):,}/{n_names:,}, pending {len(pend):,}", flush=True)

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
                src = str(FITS_DIR / name)
                meta = {col: None for col in predmeta.META_COLUMNS}
                meta.update({"shard": "all", "filename": name, "source_path": src})
                try:
                    with fits.open(src, memmap=False) as hdul:
                        hdr = hdul[0].header
                        meta.update(predmeta.metadata_from_header(hdr, src))
                        hz = hdr.get("Z")
                        if hz is None:
                            fail_buf.append({**meta, "reason": "missing_z",
                                             "attempt": attempts.get(name, 0) + 1})
                            continue
                        try:
                            z = float(hz)
                        except (TypeError, ValueError):
                            fail_buf.append({**meta, "reason": "invalid_z_header",
                                             "attempt": attempts.get(name, 0) + 1})
                            continue
                        d = hdul[1].data
                        w = np.asarray(d["WAVELENGTH"], dtype=np.float64).ravel()
                        f = np.asarray(d["FLUX"], dtype=np.float64).ravel()
                except Exception:
                    fail_buf.append({**meta, "reason": "fits_read_error", "attempt": attempts.get(name, 0) + 1})
                    continue
                flux, reason = predmeta.preprocess_spectrum_arrays(w, f, z)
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
                f"  part {a.part:04d} round{round_no} +{len(block):,} "
                f"(success {len(done):,}/{n_names:,}) {el:.0f}s "
                f"{len(done)/max(el,1e-9):.1f}/s",
                flush=True,
            )
        if a.limit > 0:
            break
        pend = pending()

    nfail = sum(1 for n in names if attempts.get(n, 0) >= a.max_attempts)
    print(f"[done] part {a.part:04d}: success {len(done):,}, failed {nfail:,}, elapsed {(time.time()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
