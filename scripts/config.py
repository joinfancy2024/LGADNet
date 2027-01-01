#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Project-wide paths relative to the repository root."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

# User-provided inputs
CSV_DIR = DATA_ROOT / "csv"
FITS_DIR = DATA_ROOT / "dr12_fits"
GALAH_VALIDATION_DIR = DATA_ROOT / "galah_validation"

# Generated outputs
LABELS_DIR = OUTPUT_ROOT / "labels"
SPLIT_DIR = OUTPUT_ROOT / "split"
DATASET_DIR = OUTPUT_ROOT / "dataset"
MODEL_WEIGHTS_DIR = OUTPUT_ROOT / "model_weights"
TRAINING_RUNS_DIR = OUTPUT_ROOT / "training_runs"
STREAM_DIR = OUTPUT_ROOT / "stream"
MERGED_DIR = OUTPUT_ROOT / "merged"
MERGED_UID_DIR = OUTPUT_ROOT / "merged_uid"
LAMOST_LRS_DIR = OUTPUT_ROOT / "lamost_lrs"
UNCERTAINTY_DIR = OUTPUT_ROOT / "uncertainty"
LIU_COMPARE_DIR = OUTPUT_ROOT / "liu_compare"
LIU_CATALOG = DATA_ROOT / "liu2026/CEMP_catalog.csv"
FIGURES_DIR = OUTPUT_ROOT / "figures"
EGP_DIR = OUTPUT_ROOT / "egp"
EVALUATION_DIR = OUTPUT_ROOT / "evaluation"
RELEASE_DIR = PROJECT_ROOT / "release"

# Generated indexes/manifests
MANIFEST_DIR = OUTPUT_ROOT / "manifests"
