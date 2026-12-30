#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared plotting style and panel helpers.

Usage:
    from plot_style import apply_style, density_scatter, diagonal_panel
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

SERIF = ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]


def apply_style():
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
    return ax.scatter(x[order], y[order], c=dn[order], cmap=cmap, s=s, alpha=alpha,
                      edgecolors="none", rasterized=True)


def diagonal_panel(ax, true, pred, xlabel, ylabel, letter=None, show_bias=True):
    """Parameter-comparison panel with y=x, +/-3 sigma lines and a statistics box."""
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
    ax.plot(xs, xs + bias + 3 * std, "g--", lw=1.5, alpha=0.7, label=r"$+3\sigma$", zorder=5)
    ax.plot(xs, xs + bias - 3 * std, "g--", lw=1.5, alpha=0.7, label=r"$-3\sigma$", zorder=5)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)

    txt = f"MAE = {mae:.3f}\nRMSE = {rmse:.3f}"
    if show_bias:
        txt = f"bias = {bias:+.3f}\n" + txt
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=16, va="top", ha="left",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85, edgecolor="0.4"))
    if letter:
        ax.text(0.05, 0.06, f"({letter})", transform=ax.transAxes, fontsize=26, fontweight="bold")
    return dict(bias=bias, scatter=std, mae=mae, rmse=rmse, n=len(true))


def density_colorbar(fig, axes_list, label="relative density"):
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap="coolwarm")
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes_list, fraction=0.02, pad=0.02)
    cbar.set_label(label, fontsize=18)
    cbar.ax.tick_params(labelsize=18, direction="in")
    return cbar
