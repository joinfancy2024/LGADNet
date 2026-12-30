#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Metadata and CEMP classification helpers shared by the D9_L2 pipeline.

This module contains only the metadata/classification definitions that were
originally embedded in the legacy DR12 prediction helper. It does not import
any legacy preprocessing module or model code.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FITS_METADATA_KEYS = {
    "obsid": "OBSID",
    "lmjd": "LMJD",
    "mjd": "MJD",
    "planid": "PLANID",
    "spid": "SPID",
    "fiberid": "FIBERID",
    "ra": "RA",
    "dec": "DEC",
    "desig": "DESIG",
    "objname": "OBJNAME",
    "snrg": "SNRG",
    "z": "Z",
    "z_err": "Z_ERR",
    "zflag": "ZFLAG",
    "lamost_class": "CLASS",
    "lamost_subclass": "SUBCLASS",
}

META_COLUMNS = [
    "shard",
    "obsid",
    "filename",
    "source_path",
    "desig",
    "objname",
    "snrg",
    "lmjd",
    "mjd",
    "planid",
    "spid",
    "fiberid",
    "ra",
    "dec",
    "z",
    "z_err",
    "zflag",
    "lamost_class",
    "lamost_subclass",
]

RESULT_COLUMNS = META_COLUMNS + [
    "LOGG",
    "TEFF",
    "C_FE",
    "FE_H",
    "logLLodot",
    "cemp_cfe_threshold",
    "is_mp",
    "is_cemp",
    "class",
]

FAILED_COLUMNS = META_COLUMNS + ["reason"]


def normalize_header_value(value):
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, np.generic):
        return value.item()
    return value


def metadata_from_header(header, spectrum_path: str | Path) -> dict:
    """Extract the metadata used by the prediction tables from a FITS header."""
    meta = {
        "filename": Path(spectrum_path).name,
        "source_path": str(spectrum_path),
    }
    for output_key, header_key in FITS_METADATA_KEYS.items():
        meta[output_key] = normalize_header_value(header.get(header_key))
    return meta


def classify_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the Aoki et al. criterion and classify each prediction."""
    df = df.copy()

    teff = pd.to_numeric(df["TEFF"], errors="coerce")
    logg = pd.to_numeric(df["LOGG"], errors="coerce")
    feh = pd.to_numeric(df["FE_H"], errors="coerce")
    cfe = pd.to_numeric(df["C_FE"], errors="coerce")

    valid = (
        np.isfinite(teff)
        & np.isfinite(logg)
        & np.isfinite(feh)
        & np.isfinite(cfe)
        & (teff > 0)
    )

    log_l = pd.Series(np.nan, index=df.index, dtype="float64")
    log_l.loc[valid] = (
        np.log10(0.8)
        + np.log10(10 ** 4.4377 / 10 ** logg.loc[valid])
        + 4.0 * np.log10(teff.loc[valid].clip(lower=100.0) / 5772.0)
    )

    threshold = pd.Series(np.nan, index=df.index, dtype="float64")
    threshold.loc[valid] = np.where(
        log_l.loc[valid] <= 2.3, 0.7, 3.0 - log_l.loc[valid]
    )

    is_mp = valid & (feh < -1.0)
    is_cemp = is_mp & (cfe >= threshold)

    df["logLLodot"] = log_l
    df["cemp_cfe_threshold"] = threshold
    df["is_mp"] = is_mp.astype(bool)
    df["is_cemp"] = is_cemp.astype(bool)
    df["class"] = "invalid_prediction"
    df.loc[valid, "class"] = "other"
    df.loc[is_mp & ~is_cemp, "class"] = "mp-no-cemp"
    df.loc[is_cemp, "class"] = "cemp"
    return df
