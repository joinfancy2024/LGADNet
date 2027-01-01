#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the mean top-3 independent-test prediction archive."""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
from config import DATASET_DIR, EVALUATION_DIR, MODEL_WEIGHTS_DIR  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "sh", SCRIPTS_ROOT / "training/train_model.py"
)
sh = importlib.util.module_from_spec(spec)
sys.modules["sh"] = sh
spec.loader.exec_module(sh)

test = None
t = None
dev = None
x = None
WEIGHTS = [
    MODEL_WEIGHTS_DIR / "model_1.pth",
    MODEL_WEIGHTS_DIR / "model_2.pth",
    MODEL_WEIGHTS_DIR / "model_3.pth",
]


def main():
    global test, t, dev, x
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    test = pd.read_csv(DATASET_DIR / "test_y.csv")
    t = test[["LOGG", "TEFF", "C_FE", "FE_H"]].values.astype(np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = np.load(DATASET_DIR / "test_x.npy", mmap_mode="r")
    ps = []
    for pth in WEIGHTS:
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
        ps.append(
            np.concatenate(arr).astype(np.float32) * ck["label_std"]
            + ck["label_mean"]
        )

    pred = np.mean(ps, axis=0).astype(np.float32)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    out = EVALUATION_DIR / "test_predictions_mean_top3.npz"
    np.savez(
        out,
        preds_orig=pred,
        labels_orig=t,
    )
    print("saved", out, pred.shape)


if __name__ == "__main__":
    main()
