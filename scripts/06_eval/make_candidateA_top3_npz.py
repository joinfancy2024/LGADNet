#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the candidate-A mean_top3 independent-test prediction archive."""

import os
import glob
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
SCRIPTS_ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "sh", SCRIPTS_ROOT / "01_train/091_train_s7_shared_head.py"
)
sh = importlib.util.module_from_spec(spec)
sys.modules["sh"] = sh
spec.loader.exec_module(sh)

test = pd.read_csv(LGADNET_ROOT / "ds/ds_D9_L2/new_dataset_test_y.csv")
t = test[["LOGG", "TEFF", "C_FE", "FE_H"]].values.astype(np.float32)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = np.load(LGADNET_ROOT / "ds/ds_D9_L2/new_dataset_test_x.npy", mmap_mode="r")
outdir = LGADNET_ROOT / "globalnorm_exp/out_S7_shared_only_L2"


def main():
    ps = []
    for e in [25, 21, 13]:
        pth = glob.glob(str(outdir / f"*ep{e:03d}_*.pth"))
        assert len(pth) == 1, (e, pth)
        ck = torch.load(pth[0], map_location=dev, weights_only=False)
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
    out = outdir / "S7_shared_only_L2_test_predictions_mean_top3.npz"
    np.savez(
        out,
        preds_orig=pred,
        labels_orig=t,
    )
    print("saved", out, pred.shape)


if __name__ == "__main__":
    main()
