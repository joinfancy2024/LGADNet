#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the final LGADNet model and its two architecture ablations.

Model used for candidate A:
  - CNN stem + four ResNet1DBlockSimple stages
  - Transformer with orig_pre feature gate
  - shared_only head (avg+max pooling -> shared MLP -> 4 parameters)

Architecture ablation:
  --arch lgadnet          complete model
  --arch cnn_transformer  no gating (standard Transformer)
  --arch cnn_only         no Transformer or gating

Default loss and selection follow the final run:
  search_huber (delta=1.0, task_weights=0.8,0.8,1.2,1.2,
                tail_asym=1.3), validation-loss selection, early stopping.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
DEFAULT_DATA_DIR = SEARCH_ROOT / "dataset/ds_D9_L2"
DEFAULT_OUT_DIR = SEARCH_ROOT / "training_runs"

CONFIG = {
    "experiment_name": "S7_shared_only_L2",
    "arch": "lgadnet",
    "data_dir": str(DEFAULT_DATA_DIR),
    "num_label": 4,
    "len_spectrum": 4901,
    "hidden_channels": 64,
    "dropout": 0.2,
    "nhead": 8,
    "num_layers": 2,
    "dim_feedforward": 512,
    "norm": "bn",
    "batch_size": 64,
    "num_workers": 4,
    "max_epochs": 250,
    "lr": 2e-4,
    "weight_decay": 1e-2,
    "seed": 2024,
    "log_to_console": True,
    "work_dir": str(DEFAULT_OUT_DIR),
    "gate_mode": "orig_pre",
    "head": "shared_only",
    "sched": "plateau",
    "loss": "search_huber",
    "select_metric": "loss",
    "use_snr": False,
    "hetero": False,
    "snr_huber": False,
    "gamma": 0.5,
    "plateau_patience": 10,
    "keep_top_k": 5,
    "early_stop_patience": 25,
    "early_stop_min_delta": 1e-4,
    "huber_delta": 1.0,
    "tail_asym": 1.3,
    "task_weights": [0.8, 0.8, 1.2, 1.2],
}


def _norm_layer(kind: str, num_features: int) -> nn.Module:
    if kind == "ln":
        return nn.GroupNorm(1, num_features)
    return nn.BatchNorm1d(num_features)


class ResNet1DBlockSimple(nn.Module):
    """Residual 1D CNN block without dynamic kernels."""

    def __init__(self, in_channels, out_channels, stride=2, kernel_size=3,
                 norm="bn", dropout=0.0):
        super().__init__()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                _norm_layer(norm, out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.main_path = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size,
                      stride=stride, padding=kernel_size // 2, bias=False),
            _norm_layer(norm, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size,
                      stride=1, padding=kernel_size // 2, bias=False),
            _norm_layer(norm, out_channels),
        )
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.dropout(self.relu(self.main_path(x) + self.shortcut(x)))


class LGADNet(nn.Module):
    """Final LGADNet with shared_only head and architecture ablation switch."""

    def __init__(self, num_label=4, len_spectrum=4901, hidden_channels=64,
                 dropout=0.2, nhead=8, num_layers=2, dim_feedforward=512,
                 arch="lgadnet", norm="bn"):
        super().__init__()
        assert arch in ("lgadnet", "cnn_transformer", "cnn_only")
        self.arch = arch
        self.len_spectrum = len_spectrum
        base_c = hidden_channels
        c_list = [base_c, base_c * 2, base_c * 4, base_c * 4]
        final_c = c_list[-1]

        self.input_proj = nn.Conv1d(1, base_c, kernel_size=5, stride=2,
                                    padding=2, bias=False)
        self.input_norm = _norm_layer(norm, base_c)
        self.input_act = nn.GELU()

        blocks = []
        in_c = base_c
        for out_c in c_list:
            blocks.append(ResNet1DBlockSimple(
                in_channels=in_c, out_channels=out_c, stride=2,
                kernel_size=3, norm=norm, dropout=dropout,
            ))
            in_c = out_c
        self.downsample_blocks = nn.Sequential(*blocks)

        if self.arch in ("lgadnet", "cnn_transformer"):
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=final_c, nhead=nhead,
                dim_feedforward=dim_feedforward, dropout=dropout,
                activation="gelu", batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers
            )
            self.pos_embedding = nn.Parameter(
                torch.randn(1, 1000, final_c)
            )
        else:
            self.transformer = None
            self.pos_embedding = None

        if self.arch == "lgadnet":
            self.transformer_gate = nn.Sequential(
                nn.Linear(final_c, final_c), nn.Sigmoid()
            )
        else:
            self.transformer_gate = None

        self.attn_norm = nn.LayerNorm(final_c)
        self.max_norm = nn.LayerNorm(final_c)
        self.shared_fuse = nn.Sequential(
            nn.Linear(final_c * 2, final_c),
            nn.LayerNorm(final_c),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.shared_regressor = nn.Sequential(
            nn.Linear(final_c, final_c),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(final_c, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_label),
        )

    def forward(self, x, snr=None):
        B, L = x.shape
        x = x.view(B, 1, L)
        x = self.input_act(self.input_norm(self.input_proj(x)))
        x = self.downsample_blocks(x)
        x = x.transpose(1, 2)

        if self.arch in ("lgadnet", "cnn_transformer"):
            pos = self.pos_embedding[:, :x.size(1), :]
            if self.arch == "lgadnet":
                x = x + pos
                x = x * self.transformer_gate(x)
                x = self.transformer(x)
            else:
                x = self.transformer(x + pos)

        x_n = self.attn_norm(x)
        avg_f = x_n.mean(dim=1)
        max_f = self.max_norm(x.amax(dim=1))
        shared = self.shared_fuse(torch.cat([avg_f, max_f], dim=-1))
        return self.shared_regressor(shared)


class CustomDataset(Dataset):
    """Load one split, filter non-finite rows, and normalize four labels."""

    def __init__(self, feature_path, label_path, ref_mean=None, ref_std=None):
        self.features = np.load(feature_path)
        label_df = pd.read_csv(label_path)
        self.raw_labels = label_df[["LOGG", "TEFF", "C_FE", "FE_H"]].to_numpy(
            dtype=np.float32
        )
        valid_mask = (np.all(np.isfinite(self.features), axis=1)
                      & np.all(np.isfinite(self.raw_labels), axis=1))
        self.features = self.features[valid_mask]
        self.raw_labels = self.raw_labels[valid_mask]

        if ref_mean is None or ref_std is None:
            self.label_mean = np.mean(self.raw_labels, axis=0)
            self.label_std = np.std(self.raw_labels, axis=0)
            self.label_std[self.label_std == 0] = 1.0
        else:
            self.label_mean = ref_mean
            self.label_std = ref_std
        self.labels = (self.raw_labels - self.label_mean) / self.label_std

    def __getitem__(self, index):
        feature = torch.tensor(self.features[index], dtype=torch.float32)
        label = torch.tensor(self.labels[index], dtype=torch.float32)
        return feature, label

    def __len__(self):
        return len(self.features)


def setup_logger(work_dir, experiment_name, log_to_console=True):
    log_dir = os.path.join(work_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{experiment_name}.log")
    logger = logging.getLogger(experiment_name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if log_to_console:
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(logging.INFO)
        console.setFormatter(formatter)
        logger.addHandler(console)
    return logger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_cemp_metrics(preds_orig, labels_orig) -> Dict[str, float]:
    p_logg, p_teff, p_cfe, p_feh = preds_orig[:, 0], preds_orig[:, 1], preds_orig[:, 2], preds_orig[:, 3]
    t_logg, t_teff, t_cfe, t_feh = labels_orig[:, 0], labels_orig[:, 1], labels_orig[:, 2], labels_orig[:, 3]
    p_logl = (np.log10(0.8) + np.log10(10 ** 4.4377 / 10 ** p_logg)
              + 4.0 * np.log10(np.clip(p_teff, 100.0, None) / 5772.0))
    t_logl = (np.log10(0.8) + np.log10(10 ** 4.4377 / 10 ** t_logg)
              + 4.0 * np.log10(np.clip(t_teff, 100.0, None) / 5772.0))
    p_thresh = np.where(p_logl <= 2.3, 0.7, 3.0 - p_logl)
    t_thresh = np.where(t_logl <= 2.3, 0.7, 3.0 - t_logl)
    p_cemp = ((p_feh < -1.0) & (p_cfe >= p_thresh)).astype(int)
    t_cemp = ((t_feh < -1.0) & (t_cfe >= t_thresh)).astype(int)
    c_f1 = float(f1_score(t_cemp, p_cemp, zero_division=0))
    vmp_f1 = float(f1_score((t_feh < -2.0).astype(int),
                            (p_feh < -2.0).astype(int), zero_division=0))
    emp_f1 = float(f1_score((t_feh < -3.0).astype(int),
                            (p_feh < -3.0).astype(int), zero_division=0))
    mp_f1 = float(f1_score((t_feh < -1.0).astype(int),
                           (p_feh < -1.0).astype(int), zero_division=0))
    search_score = 0.50 * c_f1 + 0.30 * vmp_f1 + 0.20 * emp_f1
    return {
        "accuracy": float(accuracy_score(t_cemp, p_cemp)),
        "precision": float(precision_score(t_cemp, p_cemp, zero_division=0)),
        "recall": float(recall_score(t_cemp, p_cemp, zero_division=0)),
        "f1": c_f1,
        "vmp_f1": vmp_f1,
        "emp_f1": emp_f1,
        "mp_f1": mp_f1,
        "search_score": float(search_score),
    }


def evaluate_loader(model, loader, device, label_mean, label_std, loss_fn):
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            loss = loss_fn(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            n_samples += labels.size(0)
            all_preds.append(outputs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    preds_orig = all_preds * label_std + label_mean
    labels_orig = all_labels * label_std + label_mean
    diff = preds_orig - labels_orig
    return {
        "loss": total_loss / max(1, n_samples),
        "bias": np.mean(diff, axis=0),
        "mae": np.mean(np.abs(diff), axis=0),
        "rmse": np.sqrt(np.mean(diff ** 2, axis=0)),
        "cemp": compute_cemp_metrics(preds_orig, labels_orig),
        "preds_orig": preds_orig,
        "labels_orig": labels_orig,
    }


def parse_cli_args():
    p = argparse.ArgumentParser(description="Train final LGADNet model")
    p.add_argument("--arch", choices=["lgadnet", "cnn_transformer", "cnn_only"],
                   default=None)
    p.add_argument("--experiment-name", default=None)
    p.add_argument("--work-dir", default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--huber-delta", type=float, default=None)
    p.add_argument("--task-weights", default=None,
                   help="four comma-separated weights for logg,Teff,C/Fe,Fe/H")
    p.add_argument("--tail-asym", type=float, default=None)
    p.add_argument("--keep-top-k", type=int, default=None)
    p.add_argument("--early-stop-patience", type=int, default=None)
    p.add_argument("--plateau-patience", type=int, default=None)
    p.add_argument("--gamma", type=float, default=None)
    return p.parse_args()


def main():
    args = parse_cli_args()
    cfg = CONFIG.copy()
    for key in ("arch", "experiment_name", "work_dir"):
        value = getattr(args, key if key != "experiment_name" else "experiment_name")
        if value is not None:
            cfg[key] = value
    if args.experiment_name is None and cfg["experiment_name"] == "S7_shared_only_L2":
        if args.arch is not None:
            cfg["experiment_name"] = f"{cfg['arch']}_cap500_712"
    if args.data_dir is not None:
        cfg["data_dir"] = args.data_dir
    for key in ("max_epochs", "batch_size", "lr", "weight_decay", "seed",
                "huber_delta", "tail_asym", "keep_top_k",
                "early_stop_patience", "plateau_patience", "gamma"):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    if args.task_weights is not None:
        cfg["task_weights"] = [float(x) for x in args.task_weights.split(",")]

    data_dir = Path(cfg["data_dir"])
    cfg["train_feature_path"] = str(data_dir / "new_dataset_train_x.npy")
    cfg["train_label_path"] = str(data_dir / "new_dataset_train_y.csv")
    cfg["val_feature_path"] = str(data_dir / "new_dataset_val_x.npy")
    cfg["val_label_path"] = str(data_dir / "new_dataset_val_y.csv")
    cfg["test_feature_path"] = str(data_dir / "new_dataset_test_x.npy")
    cfg["test_label_path"] = str(data_dir / "new_dataset_test_y.csv")

    os.makedirs(cfg["work_dir"], exist_ok=True)
    logger = setup_logger(cfg["work_dir"], cfg["experiment_name"],
                          cfg["log_to_console"])
    logger.info("Configuration: " + "=" * 50)
    logger.info(json.dumps(cfg, indent=4, ensure_ascii=False))
    logger.info("=" * 50)

    set_seed(cfg["seed"])
    generator = torch.Generator().manual_seed(cfg["seed"])

    model = LGADNet(
        num_label=cfg["num_label"],
        len_spectrum=cfg["len_spectrum"],
        hidden_channels=cfg["hidden_channels"],
        dropout=cfg["dropout"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        dim_feedforward=cfg["dim_feedforward"],
        arch=cfg["arch"],
        norm=cfg["norm"],
    )
    if cfg["arch"] == "lgadnet":
        logger.info("Gating: orig_pre (x + pos -> gate -> Transformer)")
    elif cfg["arch"] == "cnn_transformer":
        logger.info("Ablation: no gating (standard Transformer)")
    else:
        logger.info("Ablation: CNN only (no Transformer, no gating)")
    logger.info(f"Trainable parameters: "
                f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    train_dataset = CustomDataset(cfg["train_feature_path"],
                                  cfg["train_label_path"])
    val_dataset = CustomDataset(cfg["val_feature_path"],
                                cfg["val_label_path"],
                                ref_mean=train_dataset.label_mean,
                                ref_std=train_dataset.label_std)
    test_dataset = CustomDataset(cfg["test_feature_path"],
                                 cfg["test_label_path"],
                                 ref_mean=train_dataset.label_mean,
                                 ref_std=train_dataset.label_std)
    logger.info(f"Train set: {len(train_dataset)} | Val set: {len(val_dataset)} "
                f"| Independent test set: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"],
                              shuffle=True, num_workers=cfg["num_workers"],
                              pin_memory=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"],
                            shuffle=False, num_workers=cfg["num_workers"],
                            pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=cfg["batch_size"],
                             shuffle=False, num_workers=cfg["num_workers"],
                             pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (param.ndim <= 1 or name.endswith(".bias")
                or "pos_embedding" in name or "embedding" in name):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": cfg["weight_decay"]},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=cfg["lr"], betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg["gamma"],
        patience=cfg["plateau_patience"], cooldown=5, min_lr=1e-7,
    )

    tw = torch.tensor(cfg["task_weights"], dtype=torch.float32, device=device)
    tw = tw / tw.mean()
    huber_delta = float(cfg["huber_delta"])
    tail_asym = float(cfg["tail_asym"])
    label_mean = torch.tensor(train_dataset.label_mean, dtype=torch.float32,
                              device=device)
    label_std = torch.tensor(train_dataset.label_std, dtype=torch.float32,
                             device=device)

    def loss_fn(o, target):
        base = F.huber_loss(o, target, delta=huber_delta, reduction="none") * tw
        if tail_asym > 1.0:
            target_phys = target * label_std + label_mean
            w = torch.ones_like(base)
            c_mask = (target_phys[:, 2] >= 0.45) & (o[:, 2] < target[:, 2])
            w[:, 2] = torch.where(c_mask,
                                  torch.full_like(w[:, 2], tail_asym),
                                  w[:, 2])
            f_mask = (target_phys[:, 3] <= -1.8) & (o[:, 3] > target[:, 3])
            w[:, 3] = torch.where(f_mask,
                                  torch.full_like(w[:, 3], tail_asym),
                                  w[:, 3])
            base = base * w
        return base.mean()

    max_epochs = cfg["max_epochs"]
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    stopped_early = False
    es_patience = int(cfg["early_stop_patience"])
    es_min_delta = float(cfg["early_stop_min_delta"])
    best_model_path = os.path.join(
        cfg["work_dir"], f"{cfg['experiment_name']}_best_model.pth"
    )
    top_k = int(cfg["keep_top_k"])
    topk_paths = []

    for epoch in range(max_epochs):
        t0 = time.time()
        model.train()
        total_train_loss = 0.0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(features), labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        val_res = evaluate_loader(model, val_loader, device,
                                  train_dataset.label_mean,
                                  train_dataset.label_std, loss_fn=loss_fn)
        val_loss = val_res["loss"]
        scheduler.step(val_loss)

        is_best = val_loss < best_val_loss - es_min_delta
        if es_patience > 0:
            no_improve = 0 if is_best else no_improve + 1
        logger.info(
            f"Epoch {epoch + 1:03d}/{max_epochs:03d} "
            f"({time.time() - t0:.1f}s) lr={optimizer.param_groups[0]['lr']:.2e} "
            f"| Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} "
            f"| Val MAE [{val_res['mae'][0]:.3f}, {val_res['mae'][1]:.1f}, "
            f"{val_res['mae'][2]:.3f}, {val_res['mae'][3]:.3f}]"
            f"| Val CEMP P/R/F1: "
            f"{val_res['cemp']['precision']:.3f}/"
            f"{val_res['cemp']['recall']:.3f}/"
            f"{val_res['cemp']['f1']:.3f}"
            f"| VMP/EMP/Srch: "
            f"{val_res['cemp']['vmp_f1']:.3f}/"
            f"{val_res['cemp']['emp_f1']:.3f}/"
            f"{val_res['cemp']['search_score']:.4f}"
            f"{' [NEW BEST]' if is_best else ''}"
        )

        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            payload = {
                "model_state_dict": model.state_dict(),
                "label_mean": train_dataset.label_mean,
                "label_std": train_dataset.label_std,
                "label_names": ["LOGG", "TEFF", "C_FE", "FE_H"],
                "config": cfg,
                "val_loss": float(val_loss),
                "val_f1": float(val_res["cemp"]["f1"]),
                "select_metric": "loss",
                "epoch": best_epoch,
            }
            torch.save(payload, best_model_path)
            if top_k > 0:
                tag = os.path.join(
                    cfg["work_dir"],
                    f"{cfg['experiment_name']}_ep{best_epoch:03d}_"
                    f"v{val_loss:.4f}.pth",
                )
                torch.save(payload, tag)
                topk_paths.append((float(val_loss), int(best_epoch), tag))
                while len(topk_paths) > top_k:
                    _, _, old = topk_paths.pop(0)
                    try:
                        os.remove(old)
                    except OSError:
                        pass

        if es_patience > 0 and no_improve >= es_patience:
            stopped_early = True
            logger.info(
                f"Early stopping: validation loss did not improve by more than "
                f"{es_min_delta:g} for {no_improve} epochs (best epoch {best_epoch})"
            )
            break

    logger.info(
        f"Training finished{' (early stopped)' if stopped_early else ''}. "
        f"Best validation loss: {best_val_loss:.4f} (epoch {best_epoch})"
    )

    eval_list = list(topk_paths) if (top_k > 0 and topk_paths) else [
        (float(best_val_loss), int(best_epoch), best_model_path)
    ]
    eval_list.sort(key=lambda t: t[0])
    rows = []
    for rank, (vloss, ep, path) in enumerate(eval_list, 1):
        ck = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        r = evaluate_loader(model, test_loader, device,
                            train_dataset.label_mean,
                            train_dataset.label_std, loss_fn=loss_fn)
        logger.info("=" * 70)
        logger.info(f"[Independent test evaluation #{rank}/{len(eval_list)} - epoch {ep}, "
                    f"Val Loss {vloss:.4f}]")
        logger.info(f"  Test Loss: {r['loss']:.4f}")
        logger.info(f"  Test MAE [logg,Teff,C/Fe,Fe/H]: "
                    f"[{r['mae'][0]:.4f}, {r['mae'][1]:.2f}, "
                    f"{r['mae'][2]:.4f}, {r['mae'][3]:.4f}]")
        logger.info(f"  Test CEMP Acc={r['cemp']['accuracy']:.4f}, "
                    f"Prec={r['cemp']['precision']:.4f}, "
                    f"Rec={r['cemp']['recall']:.4f}, "
                    f"F1={r['cemp']['f1']:.4f}")
        logger.info(f"  Test Search F1s — CEMP={r['cemp']['f1']:.4f} | "
                    f"VMP={r['cemp']['vmp_f1']:.4f} | "
                    f"EMP={r['cemp']['emp_f1']:.4f} | "
                    f"MP={r['cemp']['mp_f1']:.4f} | "
                    f"Composite={r['cemp']['search_score']:.4f}")
        rows.append((int(ep), float(vloss), r, path))

    if len(rows) > 1:
        logger.info("=" * 70)
        logger.info("[Top-K summary: performance of each checkpoint on the independent test set]")
        for ep, vloss, r, _ in rows:
            m = r["mae"]
            logger.info(
                f"  ep{ep:03d} val={vloss:.4f} | test_loss={r['loss']:.4f} "
                f"logg={m[0]:.4f} Teff={m[1]:.2f} "
                f"C/Fe={m[2]:.4f} Fe/H={m[3]:.4f} "
                f"F1={r['cemp']['f1']:.4f}"
            )

    best_epoch, best_val_loss, test_res, _ = rows[0]
    pred_save_path = os.path.join(
        cfg["work_dir"], f"{cfg['experiment_name']}_test_predictions.npz"
    )
    np.savez(
        pred_save_path,
        preds_orig=test_res["preds_orig"],
        labels_orig=test_res["labels_orig"],
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
    )
    logger.info(f"Independent test predictions saved to: {pred_save_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
