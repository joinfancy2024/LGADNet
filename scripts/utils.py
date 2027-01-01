#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared utilities for the LGADNet workflow.

This module contains:
  * FITS metadata extraction and prediction-table column definitions;
  * the Aoki et al. CEMP classification helpers;
  * S/N^2 weighted merging of repeated observations by uid;
  * shared Matplotlib styling and parameter-comparison panel helpers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import interp1d

PARAMS = ["LOGG", "TEFF", "C_FE", "FE_H"]
SPECTRAL_WL_GRID = np.arange(3900.0, 8801.0, 1.0)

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
    """Extract prediction-table metadata from a FITS header."""
    meta = {
        "filename": Path(spectrum_path).name,
        "source_path": str(spectrum_path),
    }
    for output_key, header_key in FITS_METADATA_KEYS.items():
        meta[output_key] = normalize_header_value(header.get(header_key))
    return meta


def aoki_logl_threshold(logg, teff, clip_teff_min: float | None = None):
    """Return Aoki et al. log L and the [C/Fe] threshold for CEMP selection."""
    logg_arr = np.asarray(logg, dtype=np.float64)
    teff_arr = np.asarray(teff, dtype=np.float64)
    if clip_teff_min is not None:
        teff_arr = np.clip(teff_arr, clip_teff_min, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_l = (
            np.log10(0.8)
            + np.log10(10 ** 4.4377 / 10 ** logg_arr)
            + 4.0 * np.log10(teff_arr / 5772.0)
        )
        threshold = np.where(log_l <= 2.3, 0.7, 3.0 - log_l)
    return log_l, threshold


def preprocess_spectrum_arrays(w, f, z):
    """Apply the shared spectral preprocessing to wavelength/flux arrays.

    Returns (flux_float32, "success") or (None, reason).
    """
    w = np.asarray(w, dtype=np.float64).ravel()
    f = np.asarray(f, dtype=np.float64).ravel()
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
    _, ui = np.unique(wr, return_index=True)
    wr = wr[ui]
    ff = ff[ui]

    mask = (wr >= SPECTRAL_WL_GRID[0]) & (wr <= SPECTRAL_WL_GRID[-1])
    wr = wr[mask]
    ff = ff[mask]
    if wr.size < 4:
        return None, "too_few_points_in_range"

    try:
        interp = interp1d(
            wr, ff, kind="cubic", bounds_error=False,
            fill_value=(ff[0], ff[-1]),
        )
        fi = np.asarray(interp(SPECTRAL_WL_GRID), dtype=np.float64)
    except Exception:
        return None, "interp_error"

    if not np.all(np.isfinite(fi)):
        return None, "non_finite"
    rms = float(np.sqrt(np.mean(fi * fi)))
    if not np.isfinite(rms) or rms <= 0:
        return None, "bad_rms"
    return (fi / rms).astype(np.float32), "success"


def preprocess_spectrum_file(path, z):
    """Read a FITS spectrum and apply the shared preprocessing."""
    try:
        with fits.open(path, memmap=False) as h:
            d = h[1].data
            w = np.asarray(d["WAVELENGTH"], dtype=np.float64).ravel()
            f = np.asarray(d["FLUX"], dtype=np.float64).ravel()
    except Exception:
        return None, "fits_read_error"
    return preprocess_spectrum_arrays(w, f, z)


def classify_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Add logL, CEMP threshold, is_mp, is_cemp and class columns."""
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
    threshold = pd.Series(np.nan, index=df.index, dtype="float64")
    if valid.any():
        ll, th = aoki_logl_threshold(
            logg.loc[valid], teff.loc[valid], clip_teff_min=100.0
        )
        log_l.loc[valid] = ll
        threshold.loc[valid] = th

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


def classify(df: pd.DataFrame) -> np.ndarray:
    """Return uppercase CEMP / MP / Other labels for a parameter table."""
    _, threshold = aoki_logl_threshold(df["LOGG"], df["TEFF"])
    return np.where(
        (df["FE_H"] < -1.0) & (df["C_FE"] >= threshold),
        "CEMP",
        np.where(df["FE_H"] < -1.0, "MP", "Other"),
    )


def snr_weighted_group_stats(df: pd.DataFrame, key: str, params: list[str]):
    """Filter invalid rows and compute S/N^2 weighted statistics by key.

    Returns a dict with grouped keys, counts, weighted means, S/N statistics
    and the representative row index per group (highest weight, first tie).
    """
    snr = np.clip(
        pd.to_numeric(df["snrg"], errors="coerce").to_numpy(dtype=np.float64),
        1.0, None,
    )
    X = np.column_stack([
        pd.to_numeric(df[p], errors="coerce").to_numpy(dtype=np.float64)
        for p in params
    ])
    ok = np.isfinite(X).all(axis=1) & np.isfinite(snr)
    if not ok.all():
        print(f"  drop invalid measurement rows: {int((~ok).sum()):,}", flush=True)
        df = df.loc[ok].reset_index(drop=True)
        X = X[ok]
        snr = snr[ok]
    else:
        df = df.reset_index(drop=True)

    n = len(df)
    w = snr ** 2
    codes, uniques = pd.factorize(df[key].to_numpy(), sort=False)
    order = np.argsort(codes, kind="stable")
    c = codes[order]
    starts = np.r_[0, np.nonzero(np.diff(c))[0] + 1]
    counts = np.diff(np.r_[starts, n])

    ws = w[order]
    W = np.add.reduceat(ws, starts)
    mean = np.add.reduceat(ws[:, None] * X[order], starts, axis=0) / W[:, None]
    snrs = snr[order]
    snr_max = np.maximum.reduceat(snrs, starts)
    snr_mean = np.add.reduceat(snrs, starts) / counts

    gidx = np.repeat(np.arange(len(starts)), counts)
    wmax = np.maximum.reduceat(ws, starts)
    cand = np.flatnonzero(ws == wmax[gidx])
    first = cand[np.r_[True, gidx[cand][1:] != gidx[cand][:-1]]]
    rep_idx = order[first]

    return {
        "df": df,
        "group_keys": uniques[c[starts]],
        "counts": counts,
        "mean": mean,
        "snr_max": snr_max,
        "snr_mean": snr_mean,
        "rep_idx": rep_idx,
    }


def merge_by_uid(df: pd.DataFrame, key: str):
    """Merge repeated observations by uid using S/N^2 weighting."""
    stats = snr_weighted_group_stats(df, key, PARAMS)
    df = stats["df"]
    mean = stats["mean"]
    rep_idx = stats["rep_idx"]

    out = pd.DataFrame({
        key: stats["group_keys"],
        "n_obs": stats["counts"],
        "snr_max": stats["snr_max"],
        "LOGG": mean[:, 0], "TEFF": mean[:, 1],
        "C_FE": mean[:, 2], "FE_H": mean[:, 3],
        "rep_obsid": df["obsid"].to_numpy()[rep_idx],
        "ra": df["ra"].to_numpy()[rep_idx],
        "dec": df["dec"].to_numpy()[rep_idx],
    })
    out = classify_predictions(out)
    return out, df


SERIF = ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]


def apply_style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": SERIF,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.default": "regular",
        "font.size": 20,
        "axes.labelsize": 24,
        "axes.titlesize": 24,
        "xtick.labelsize": 22,
        "ytick.labelsize": 22,
        "legend.fontsize": 18,
        "axes.linewidth": 1.2,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 7, "ytick.major.size": 7,
        "xtick.minor.size": 4, "ytick.minor.size": 4,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.facecolor": "white",
        "legend.frameon": False,
    })


def density_scatter(ax, x, y, bins=120, s=3, alpha=0.6, cmap="coolwarm"):
    """Scatter points colored by local relative density."""
    hist, xe, ye = np.histogram2d(x, y, bins=bins)
    xi = np.clip(np.digitize(x, xe) - 1, 0, bins - 1)
    yi = np.clip(np.digitize(y, ye) - 1, 0, bins - 1)
    dens = hist[xi, yi]
    rng = dens.max() - dens.min()
    dn = (dens - dens.min()) / (rng if rng > 0 else 1.0)
    order = np.argsort(dn)
    return ax.scatter(
        x[order], y[order], c=dn[order], cmap=cmap, s=s, alpha=alpha,
        edgecolors="none", rasterized=True,
    )


def diagonal_panel(ax, true, pred, xlabel, ylabel, letter=None, show_bias=True):
    """Parameter-comparison panel with y=x, +/-3 sigma lines and statistics box."""
    err = pred - true
    bias, std = err.mean(), err.std()
    mae, rmse = np.abs(err).mean(), np.sqrt((err ** 2).mean())
    density_scatter(ax, true, pred)

    lo = min(np.percentile(true, 0.3), np.percentile(pred, 0.3))
    hi = max(np.percentile(true, 99.7), np.percentile(pred, 99.7))
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    xs = np.linspace(lo, hi, 100)
    ax.plot(xs, xs, "k-.", lw=2, alpha=0.8, label=r"$y=x$", zorder=5)
    ax.plot(xs, xs + bias + 3 * std, "g--", lw=1.5, alpha=0.7,
            label=r"$+3\sigma$", zorder=5)
    ax.plot(xs, xs + bias - 3 * std, "g--", lw=1.5, alpha=0.7,
            label=r"$-3\sigma$", zorder=5)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)

    txt = f"MAE = {mae:.3f}\nRMSE = {rmse:.3f}"
    if show_bias:
        txt = f"bias = {bias:+.3f}\n" + txt
    ax.text(
        0.05, 0.95, txt, transform=ax.transAxes, fontsize=16,
        va="top", ha="left",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85, edgecolor="0.4"),
    )
    if letter:
        ax.text(0.05, 0.06, f"({letter})", transform=ax.transAxes,
                fontsize=26, fontweight="bold")
    return dict(bias=bias, scatter=std, mae=mae, rmse=rmse, n=len(true))


def density_colorbar(fig, axes_list, label="relative density"):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap="coolwarm")
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes_list, fraction=0.02, pad=0.02)
    cbar.set_label(label, fontsize=18)
    cbar.ax.tick_params(labelsize=18, direction="in")
    return cbar
