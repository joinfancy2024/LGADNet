#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CH G-band absorption for low/high [C/Fe] groups in three parameter windows (paper Figure 5).

Stacks the continuum-normalized LAMOST spectra of the low- and high-[C/Fe] tails of
three atmospheric-parameter windows and compares their median CH G-band profiles.
The three panels use the same parameter windows as the paper figure, and the shaded
bands mark the CH G-band integration interval and the reference interval of the EGP
index.

Input : search_A_D9L2/egp/rep_egp.csv (sample == "final")
Output: <prefix>.pdf / <prefix>.png, prefix defaulting to the figure name used in the paper.
"""

from __future__ import annotations
import os

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import interp1d


LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
DEFAULT_CATALOG_CSV = SEARCH_ROOT / "uncertainty/p_cemp_final_m1.csv.gz"
DEFAULT_INPUT_CSV = SEARCH_ROOT / "egp/rep_egp.csv"
DEFAULT_OUTPUT_DIR = Path(os.environ.get(
    "LGADNET_FIGURE_DIR", SEARCH_ROOT / "figures",
))
DEFAULT_PREFIX = "ch_gband_cfe_low_high_three_intervals_1x3_clean_notitle"

WAVELENGTH_SCOPE = (3900, 8800)
TARGET_WAVELENGTHS = np.arange(WAVELENGTH_SCOPE[0], WAVELENGTH_SCOPE[1] + 1, 1, dtype=float)
PLOT_RANGE = (4140, 4560)
EGP_NUMERATOR_RANGE = (4200, 4400)
EGP_DENOMINATOR_RANGE = (4425, 4520)

DEFAULT_WINDOWS = [
    {
        "label": "Cooler / lower gravity",
        "center": {"TEFF": 5000.0, "LOGG": 3.0, "FE_H": -2.0},
        "half_width": {"TEFF": 450.0, "LOGG": 0.7, "FE_H": 0.45},
    },
    {
        "label": "Warm turnoff",
        "center": {"TEFF": 5900.0, "LOGG": 3.4, "FE_H": -2.1},
        "half_width": {"TEFF": 400.0, "LOGG": 0.6, "FE_H": 0.40},
    },
    {
        "label": "Hotter / higher gravity",
        "center": {"TEFF": 6500.0, "LOGG": 3.8, "FE_H": -2.2},
        "half_width": {"TEFF": 450.0, "LOGG": 0.6, "FE_H": 0.45},
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-csv", type=Path, default=DEFAULT_CATALOG_CSV)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prefix", type=str, default=DEFAULT_PREFIX)
    parser.add_argument(
        "--max-per-group",
        type=int,
        default=500,
        help="Maximum spectra per low/high group. Use 0 to use all available spectra.",
    )
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument("--with-title", action="store_true", help="Add panel titles and a figure title.")
    return parser.parse_args()


def load_input(catalog_path: Path, input_path: Path) -> pd.DataFrame:
    catalog = pd.read_csv(catalog_path)
    rep = pd.read_csv(input_path)
    if "sample" in rep.columns:
        rep = rep[rep["sample"] == "final"].copy()
    df = catalog.merge(rep[["uid", "obsid", "source_path", "z", "snrg"]],
                       on="uid", how="inner")
    df = df.rename(columns={"source_path": "fits_source_path"})
    columns = ["uid", "TEFF", "LOGG", "FE_H", "C_FE", "fits_source_path", "z", "snrg"]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=columns)
    for column in ["TEFF", "LOGG", "FE_H", "C_FE", "z", "snrg"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.dropna(subset=["TEFF", "LOGG", "FE_H", "C_FE", "z"]).copy()


def preprocess_spectrum(path: Path, z: float) -> np.ndarray | None:
    try:
        with fits.open(path, memmap=False) as hdul:
            data = hdul[1].data
            wavelength = np.asarray(data["WAVELENGTH"], dtype=float)
            flux = np.asarray(data["FLUX"], dtype=float)
    except Exception:
        return None

    finite_mask = np.isfinite(wavelength) & np.isfinite(flux)
    if finite_mask.sum() < 2 or not np.isfinite(z) or z <= -1:
        return None

    wavelength = wavelength[finite_mask] / (1.0 + z)
    flux = flux[finite_mask]
    order = np.argsort(wavelength)
    wavelength = wavelength[order]
    flux = flux[order]
    wavelength, unique_index = np.unique(wavelength, return_index=True)
    flux = flux[unique_index]

    if wavelength.size < 4:
        return None
    if wavelength.min() > WAVELENGTH_SCOPE[0] or wavelength.max() < WAVELENGTH_SCOPE[1]:
        return None

    scope_mask = (wavelength >= WAVELENGTH_SCOPE[0]) & (wavelength <= WAVELENGTH_SCOPE[1])
    wavelength = wavelength[scope_mask]
    flux = flux[scope_mask]
    if wavelength.size < 4:
        return None

    try:
        interpolator = interp1d(
            wavelength,
            flux,
            kind="cubic",
            bounds_error=False,
            fill_value=(flux[0], flux[-1]),
        )
        flux_interpolated = np.asarray(interpolator(TARGET_WAVELENGTHS), dtype=float)
    except Exception:
        return None

    if not np.all(np.isfinite(flux_interpolated)):
        return None
    rms = float(np.sqrt(np.mean(flux_interpolated * flux_interpolated)))
    if not np.isfinite(rms) or rms <= 0:
        return None
    return flux_interpolated / rms


def select_window(df: pd.DataFrame, window: dict) -> pd.DataFrame:
    center = window["center"]
    half_width = window["half_width"]
    return df[
        df["TEFF"].between(center["TEFF"] - half_width["TEFF"], center["TEFF"] + half_width["TEFF"])
        & df["LOGG"].between(center["LOGG"] - half_width["LOGG"], center["LOGG"] + half_width["LOGG"])
        & df["FE_H"].between(center["FE_H"] - half_width["FE_H"], center["FE_H"] + half_width["FE_H"])
    ].copy()


def maybe_limit_group(group: pd.DataFrame, max_per_group: int, seed: int) -> pd.DataFrame:
    if max_per_group <= 0 or len(group) <= max_per_group:
        return group
    return group.sample(n=max_per_group, random_state=seed)


def stack_group(group: pd.DataFrame, plot_mask: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    fluxes: list[np.ndarray] = []
    used_rows: list[pd.Series] = []
    for _, row in group.iterrows():
        normalized = preprocess_spectrum(Path(row["fits_source_path"]), float(row["z"]))
        if normalized is None:
            continue
        fluxes.append(normalized[plot_mask])
        used_rows.append(row)

    if not fluxes:
        raise RuntimeError("No usable spectra found for a C_FE group.")

    stacked = np.vstack(fluxes)
    return np.nanmedian(stacked, axis=0), pd.DataFrame(used_rows)


def summarize_group(group: pd.DataFrame) -> dict:
    return {
        "used_n": int(len(group)),
        "C_FE_median": float(group["C_FE"].median()),
        "C_FE_range": [float(group["C_FE"].min()), float(group["C_FE"].max())],
        "TEFF_median": float(group["TEFF"].median()),
        "LOGG_median": float(group["LOGG"].median()),
        "FE_H_median": float(group["FE_H"].median()),
        "snrg_median": float(group["snrg"].median()),
    }


def build_profiles(df: pd.DataFrame, max_per_group: int, seed: int) -> tuple[list[dict], list[dict]]:
    plot_mask = (TARGET_WAVELENGTHS >= PLOT_RANGE[0]) & (TARGET_WAVELENGTHS <= PLOT_RANGE[1])
    panels: list[dict] = []
    profiles: list[dict] = []

    for window in DEFAULT_WINDOWS:
        subset = select_window(df, window)
        q20, q80 = subset["C_FE"].quantile([0.2, 0.8])
        low = maybe_limit_group(subset[subset["C_FE"] <= q20].copy(), max_per_group, seed)
        high = maybe_limit_group(subset[subset["C_FE"] >= q80].copy(), max_per_group, seed)

        low_profile, low_used = stack_group(low, plot_mask)
        high_profile, high_used = stack_group(high, plot_mask)

        center = window["center"]
        half_width = window["half_width"]
        panels.append(
            {
                "label": window["label"],
                "parameter_window": {
                    "TEFF": [center["TEFF"] - half_width["TEFF"], center["TEFF"] + half_width["TEFF"]],
                    "LOGG": [center["LOGG"] - half_width["LOGG"], center["LOGG"] + half_width["LOGG"]],
                    "FE_H": [center["FE_H"] - half_width["FE_H"], center["FE_H"] + half_width["FE_H"]],
                },
                "window_n": int(len(subset)),
                "cfe_quantiles": {"q20": float(q20), "q80": float(q80)},
                "groups": {
                    "low": summarize_group(low_used),
                    "high": summarize_group(high_used),
                },
            }
        )
        profiles.append({"low": low_profile, "high": high_profile})

    return panels, profiles


def summarize_panels(panels: list[dict]) -> None:
    for index, panel in enumerate(panels):
        window_n = panel["window_n"]
        low_n = panel["groups"]["low"]["used_n"]
        high_n = panel["groups"]["high"]["used_n"]
        low_median = panel["groups"]["low"]["C_FE_median"]
        high_median = panel["groups"]["high"]["C_FE_median"]
        print(
            f"window {index + 1}: N={window_n} | low N={low_n} median [C/Fe]={low_median:.2f} "
            f"| high N={high_n} median [C/Fe]={high_median:.2f}"
        )


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "mathtext.default": "regular",
            "axes.linewidth": 1.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def window_rows(window: dict) -> list[tuple[str, str]]:
    teff_lo, teff_hi = window["TEFF"]
    logg_lo, logg_hi = window["LOGG"]
    feh_lo, feh_hi = window["FE_H"]
    return [
        (r"$T_{\rm eff}$:", "[%.0f, %.0f] K" % (teff_lo, teff_hi)),
        (r"$\log g$:", "[%.1f, %.1f]" % (logg_lo, logg_hi)),
        ("[Fe/H]:", "[%.2f, %.2f]" % (feh_lo, feh_hi)),
    ]


def plot_profiles(panels: list[dict], profiles: list[dict], output_png: Path, output_pdf: Path, with_title: bool) -> None:
    setup_style()
    plot_mask = (TARGET_WAVELENGTHS >= PLOT_RANGE[0]) & (TARGET_WAVELENGTHS <= PLOT_RANGE[1])
    plot_wave = TARGET_WAVELENGTHS[plot_mask]
    colors = {"low": "#2454A6", "high": "#B5392D"}
    names = {"low": "low [C/Fe]", "high": "high [C/Fe]"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), constrained_layout=True, sharey=True)
    if with_title:
        fig.suptitle("CH G-band absorption for low and high carbon abundance groups", fontsize=16)

    for ax, panel, profile in zip(axes, panels, profiles):
        lines = []
        labels = []
        for key in ["low", "high"]:
            stats = panel["groups"][key]
            line, = ax.plot(
                plot_wave,
                profile[key],
                color=colors[key],
                linewidth=2.0,
                label=names[key],
            )
            lines.append(line)
            labels.append(
                r"%s ($N=%d$, med [C/Fe]$=%.2f$)"
                % (names[key], stats["used_n"], stats["C_FE_median"])
            )

        ax.axvspan(*EGP_NUMERATOR_RANGE, color="#F6AD55", alpha=0.18)
        ax.axvspan(*EGP_DENOMINATOR_RANGE, color="#68D391", alpha=0.16)
        ax.set_xlim(*PLOT_RANGE)
        ax.set_xlabel("rest wavelength (Å)", fontsize=14)
        ax.tick_params(axis="both", labelsize=13)

        ax.legend(
            lines,
            labels,
            loc="lower right",
            bbox_to_anchor=(0.985, 0.02),
            fontsize=9.5,
            frameon=True,
            framealpha=0.92,
            alignment="left",
            borderpad=0.35,
            labelspacing=0.3,
            handlelength=1.4,
            handletextpad=0.45,
        )
        x_colon = 0.66
        x_value = 0.675
        row_y0 = 0.35
        row_dy = 0.055
        for row_index, (label, value) in enumerate(window_rows(panel["parameter_window"])):
            y_row = row_y0 - row_index * row_dy
            ax.text(
                x_colon,
                y_row,
                label,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=10,
                zorder=5,
            )
            ax.text(
                x_value,
                y_row,
                value,
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=10,
                zorder=5,
            )

    axes[0].set_ylabel("normalized flux", fontsize=14)
    fig.savefig(output_png, dpi=260, bbox_inches="tight")
    fig.savefig(output_pdf, dpi=260, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_input(args.catalog_csv, args.input_csv)
    panels, profiles = build_profiles(df, args.max_per_group, args.seed)
    summarize_panels(panels)

    output_png = args.output_dir / f"{args.prefix}.png"
    output_pdf = args.output_dir / f"{args.prefix}.pdf"
    plot_profiles(panels, profiles, output_png, output_pdf, args.with_title)

    print(f"saved: {output_png}")
    print(f"saved: {output_pdf}")


if __name__ == "__main__":
    main()