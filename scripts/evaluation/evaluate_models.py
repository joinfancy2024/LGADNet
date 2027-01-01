#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate top-5 checkpoints and their means on the independent test set.

Evaluates checkpoints under outputs/training_runs/ and writes the 9-row
comparison tables to outputs/evaluation/:
five individual checkpoints plus mean_top2, mean_top3, mean_top4 and mean_top5.
"""

import glob
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import DATASET_DIR, EVALUATION_DIR, TRAINING_RUNS_DIR  # noqa: E402
from utils import aoki_logl_threshold  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "sh", SCRIPTS_ROOT / "training/train_model.py"
)
sh = importlib.util.module_from_spec(spec)
sys.modules["sh"] = sh
spec.loader.exec_module(sh)

t = None
std = None
dev = None
x = None


def load_data():
    global t, std, dev, x
    test = pd.read_csv(DATASET_DIR / "test_y.csv")
    t = test[["LOGG", "TEFF", "C_FE", "FE_H"]].values.astype(float)
    std = pd.read_csv(
        DATASET_DIR / "train_y.csv",
        usecols=["LOGG", "TEFF", "C_FE", "FE_H"],
    ).values.astype(float).std(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = np.load(DATASET_DIR / "test_x.npy", mmap_mode="r")


def aoki(a):
    a = np.asarray(a, float)
    _, thr = aoki_logl_threshold(a[:, 0], a[:, 1], clip_teff_min=100.0)
    return (a[:, 3] < -1) & (a[:, 2] >= thr)


def classes(a):
    fe = np.asarray(a, float)[:, 3]
    ce = aoki(a)
    return {
        "CEMP": ce,
        "MP-no-CEMP": (fe < -1) & (~ce),
        "Other": fe >= -1,
    }


def metrics(p, ckpt, epoch, val_loss):
    ce = sh.compute_cemp_metrics(p, t)
    d = p - t
    cfe = classes(p)
    tfe = classes(t)

    # CEMP P/R/TP/FP/FN
    tp = int((tfe["CEMP"] & cfe["CEMP"]).sum())
    fp = int((~tfe["CEMP"] & cfe["CEMP"]).sum())
    fn = int((tfe["CEMP"] & ~cfe["CEMP"]).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)

    etp = int(((t[:, 3] < -3) & (p[:, 3] < -3)).sum())
    efp = int(((t[:, 3] >= -3) & (p[:, 3] < -3)).sum())
    efn = int(((t[:, 3] < -3) & (p[:, 3] >= -3)).sum())
    ep = etp / max(1, etp + efp)
    er = etp / max(1, etp + efn)

    def f1cls(a, b):
        return float(f1_score(a, b, zero_division=0))

    # CEMP CFe slope/corr/bias for true CEMP
    cc = tfe["CEMP"]
    bias = float((p[cc, 2] - t[cc, 2]).mean())
    slope = float(np.polyfit(p[cc, 2], t[cc, 2], 1)[0]) if cc.sum() > 1 else np.nan
    corr = (
        float(np.corrcoef(p[cc, 2], t[cc, 2])[0, 1]) if cc.sum() > 1 else np.nan
    )
    return {
        "ckpt": ckpt,
        "epoch": epoch,
        "val_loss": val_loss,
        "mse_norm": float(np.mean((d / std) ** 2)),
        "MAE_logg": float(np.abs(d[:, 0]).mean()),
        "MAE_Teff": float(np.abs(d[:, 1]).mean()),
        "MAE_CFe": float(np.abs(d[:, 2]).mean()),
        "MAE_FeH": float(np.abs(d[:, 3]).mean()),
        "CEMP_F1": ce["f1"],
        "CEMP_P": prec,
        "CEMP_R": rec,
        "VMP_F1": ce["vmp_f1"],
        "EMP_F1": ce["emp_f1"],
        "EMP_P": ep,
        "EMP_R": er,
        "MP_F1": ce["mp_f1"],
        "Composite": ce["search_score"],
        "CEMP_TP": tp,
        "CEMP_FP": fp,
        "CEMP_FN": fn,
        "EMP_TP": etp,
        "EMP_FP": efp,
        "EMP_FN": efn,
        "MP-noCEMP_F1": f1cls(tfe["MP-no-CEMP"], cfe["MP-no-CEMP"]),
        "Other_F1": f1cls(tfe["Other"], cfe["Other"]),
        "CEMP_CFe_bias": bias,
        "CEMP_CFe_slope": slope,
        "CEMP_CFe_corr": corr,
    }


def eval_run(run: str, outname: str | None = None):
    outdir = TRAINING_RUNS_DIR
    files = []
    for f in glob.glob(str(outdir / f"{run}_ep*.pth")):
        m = re.search(r"_ep(\d+)_v([0-9.]+)\.pth$", Path(f).name)
        if m:
            files.append((float(m.group(2)), int(m.group(1)), f))
    files.sort()
    assert len(files) >= 5, (run, files)
    files = files[:5]

    preds = []
    for val_loss, ep, pth in files:
        ck = torch.load(pth, map_location=dev, weights_only=False)
        cfg = ck["config"]
        model = sh.LGADNet(
            num_label=cfg["num_label"],
            len_spectrum=cfg["len_spectrum"],
            hidden_channels=cfg["hidden_channels"],
            dropout=cfg["dropout"],
            nhead=cfg["nhead"],
            num_layers=cfg["num_layers"],
            dim_feedforward=cfg["dim_feedforward"],
            arch=cfg["arch"],
            norm=cfg.get("norm", "bn"),
        ).to(dev)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        arr = []
        with torch.no_grad():
            for i in range(0, len(x), 2048):
                arr.append(
                    model(
                        torch.tensor(
                            np.asarray(x[i : i + 2048]),
                            dtype=torch.float32,
                            device=dev,
                        )
                    )
                    .cpu()
                    .numpy()
                )
        p = np.concatenate(arr) * ck["label_std"] + ck["label_mean"]
        preds.append(p)
        print(run, "done", ep, round(val_loss, 4), flush=True)

    rows = []
    for i, (val_loss, ep, pth) in enumerate(files, 1):
        rows.append(
            metrics(
                preds[i - 1],
                f"{run}_ep{ep:03d}_v{val_loss:.4f}.pth",
                ep,
                val_loss,
            )
        )
    for k in range(2, 6):
        p = np.mean(preds[:k], axis=0)
        rows.append(
            metrics(
                p,
                f"mean_top{k}",
                -1,
                float(np.mean([v for v, _, _ in files[:k]])),
            )
        )

    df = pd.DataFrame(rows)
    if outname is None:
        outname = f"results_{run}_9rows.csv"
    out = EVALUATION_DIR / outname
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("saved", out, df.shape)
    cols = [
        "ckpt",
        "epoch",
        "val_loss",
        "mse_norm",
        "MAE_logg",
        "MAE_Teff",
        "MAE_CFe",
        "MAE_FeH",
        "CEMP_F1",
        "MP_F1",
        "VMP_F1",
        "EMP_F1",
        "Composite",
    ]
    print(df[cols].to_string(index=False, float_format=lambda z: f"{z:.4f}"))
    return df


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True,
                    help="training experiment name under outputs/training_runs/")
    ap.add_argument("--outname", default=None)
    a = ap.parse_args()
    load_data()
    eval_run(a.run, a.outname)
