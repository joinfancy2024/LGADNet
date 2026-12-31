#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Match candidate-A D9_L2 sources to GALAH DR4 within 3 arcsec.

The match uses spherical coordinates (unit vectors + cKDTree chord distance),
keeps the nearest LAMOST source for each GALAH object, and excludes sources
whose obsid belongs to the training or validation split.

Input:
  search_A_D9L2/merged_uid/sources_uid.csv.gz
  galah_validation/galah_dr4_sample.csv.gz
  labels/spectrum_labels_usable.csv
  ds/ds_v2/new_dataset_{train,val}_ids.csv
Output:
  galah_validation/matched_uid_3arcsec_D9L2.csv.gz
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import precision_score, recall_score, f1_score

LGADNET_ROOT = Path(os.environ.get("LGADNET_ROOT", "/path/to/lgadnet_data"))
SEARCH_ROOT = Path(
    os.environ.get("LGADNET_SEARCH_ROOT", LGADNET_ROOT / "search_A_D9L2")
)
OUT = LGADNET_ROOT / "galah_validation"
RADIUS = 3.0


def uv(ra, dec):
    ra = np.deg2rad(np.asarray(ra, float))
    dec = np.deg2rad(np.asarray(dec, float))
    return np.column_stack((
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ))


def crit(lg, te, cfe, feh):
    ll = (
        np.log10(0.8)
        + np.log10(10**4.4377 / 10**np.asarray(lg, float))
        + 4 * np.log10(np.clip(np.asarray(te, float), 100, None) / 5772.0)
    )
    thr = np.where(ll <= 2.3, 0.7, 3.0 - ll)
    mp = np.asarray(feh, float) < -1.0
    return mp, mp & (np.asarray(cfe, float) >= thr)


def main():
    # uid exclusions same as old matching
    lab = pd.read_csv(LGADNET_ROOT / "labels/spectrum_labels_usable.csv",
                      usecols=["obsid", "uid"])
    tr = pd.read_csv(LGADNET_ROOT / "ds/ds_v2/new_dataset_train_ids.csv",
                     usecols=["obsid"])
    va = pd.read_csv(LGADNET_ROOT / "ds/ds_v2/new_dataset_val_ids.csv",
                     usecols=["obsid"])
    want = set(pd.concat([tr, va]).obsid.astype(np.int64))
    excl = set(lab.loc[lab.obsid.isin(want), "uid"].astype(str))
    print("excluded uid", len(excl), flush=True)

    src = pd.read_csv(SEARCH_ROOT / "merged_uid/sources_uid.csv.gz")
    print("sources", len(src), flush=True)
    src = src[~src.uid.astype(str).isin(excl)].reset_index(drop=True)
    print("after excl", len(src), flush=True)

    gal = pd.read_csv(OUT / "galah_dr4_sample.csv.gz")
    print("GALAH", len(gal), flush=True)
    tree = cKDTree(uv(gal.ra.values, gal.dec.values))
    chord = 2 * np.sin(np.deg2rad(RADIUS / 3600) / 2)
    d, j = tree.query(
        uv(src.ra.values, src.dec.values),
        k=1,
        distance_upper_bound=chord,
        workers=-1,
    )
    ok = j < len(gal)
    print("hit", int(ok.sum()), flush=True)

    order = np.lexsort((d[ok], j[ok]))
    idx = np.flatnonzero(ok)[order]
    gidx = j[idx]
    keep = np.ones(len(gidx), bool)
    keep[1:] = gidx[1:] != gidx[:-1]
    idx, gidx = idx[keep], gidx[keep]

    sep = 2 * np.arcsin(np.clip(d[idx] / 2, 0, 1)) * 206264.806
    n_in = np.bincount(j[ok], minlength=len(gal))
    M = pd.DataFrame({
        "sobject_id": gal.sobject_id.values[gidx],
        "galah_ra": gal.ra.values[gidx],
        "galah_dec": gal.dec.values[gidx],
        "galah_snr": gal.snr_px_ccd3.values[gidx],
        "galah_teff": gal.teff.values[gidx],
        "galah_logg": gal.logg.values[gidx],
        "galah_fe_h": gal.fe_h.values[gidx],
        "galah_c_fe": gal.c_fe.values[gidx],
        "lamost_uid": src.uid.values[idx],
        "lamost_snr_max": src.snr_max.values[idx],
        "lamost_n_obs": src.n_obs.values[idx],
        "lamost_teff": src.TEFF.values[idx],
        "lamost_logg": src.LOGG.values[idx],
        "lamost_fe_h": src.FE_H.values[idx],
        "lamost_c_fe": src.C_FE.values[idx],
        "lamost_is_mp": src.is_mp.values[idx],
        "lamost_is_cemp": src.is_cemp.values[idx],
        "lamost_class": src["class"].values[idx],
        "sep_arcsec": sep,
        "n_in_radius": n_in[gidx],
    })
    out = OUT / "matched_uid_3arcsec_D9L2.csv.gz"
    M.to_csv(out, index=False, compression="gzip")
    print("saved", out, len(M), flush=True)

    print(
        "\nGALAH class counts:",
        M.galah_fe_h.lt(-3).sum(),
        M.galah_fe_h.lt(-2).sum(),
        M.galah_fe_h.lt(-1).sum(),
    )
    for lab_, lk, gk in [
        ("logg", "lamost_logg", "galah_logg"),
        ("teff", "lamost_teff", "galah_teff"),
        ("feh", "lamost_fe_h", "galah_fe_h"),
        ("cfe", "lamost_c_fe", "galah_c_fe"),
    ]:
        dd = M[lk].values - M[gk].values
        print(
            lab_, "bias", dd.mean(), "scatter", dd.std(),
            "MAE", np.abs(dd).mean(), "RMSE", np.sqrt((dd**2).mean()),
            "n", len(dd),
        )

    g_mp, g_cemp = crit(
        M.galah_logg, M.galah_teff, M.galah_c_fe, M.galah_fe_h
    )
    l_mp, l_cemp = crit(
        M.lamost_logg, M.lamost_teff, M.lamost_c_fe, M.lamost_fe_h
    )
    rows = []
    for nm, t, p in [
        ("MP (<-1)", g_mp, l_mp),
        ("VMP (<-2)", M.galah_fe_h.values < -2, M.lamost_fe_h.values < -2),
        ("EMP (<-3)", M.galah_fe_h.values < -3, M.lamost_fe_h.values < -3),
        ("CEMP", g_cemp, l_cemp),
        (
            "MP-no-CEMP",
            g_mp & ~g_cemp,
            l_mp & ~l_cemp,
        ),
        ("Other", M.galah_fe_h.values >= -1, M.lamost_fe_h.values >= -1),
    ]:
        tp = int((t & p).sum())
        fp = int((~t & p).sum())
        fn = int((t & ~p).sum())
        P = tp / (tp + fp) if tp + fp else np.nan
        R = tp / (tp + fn) if tp + fn else np.nan
        F = 2 * P * R / (P + R) if P and R else np.nan
        print(
            nm, "nref", int(t.sum()), "npred", int(p.sum()),
            "TP", tp, "FP", fp, "FN", fn, "P", P, "R", R, "F1", F,
        )
        rows.append((nm, int(t.sum()), int(p.sum()), tp, fp, fn, P, R, F))

    print(
        "\nMP false positives by GALAH feh>=-1:",
        int((l_mp & ~g_mp & (M.galah_fe_h.values >= -1)).sum()),
    )
    print("MP-no-CEMP FP:", int((l_mp & ~l_cemp & ~(g_mp & ~g_cemp)).sum()))
    print("CEMP FN:", int((g_cemp & ~l_cemp).sum()))
    print("CEMP false positives:", int((~g_cemp & l_cemp).sum()))
    print(
        "SNR median of metal-rich MP FP:",
        M.loc[
            l_mp & ~g_mp & (M.galah_fe_h.values >= -1), "galah_snr"
        ].median(),
    )
    print(
        "SNR quantiles:",
        M.loc[
            l_mp & ~g_mp & (M.galah_fe_h.values >= -1), "galah_snr"
        ].quantile([.1, .25, .5, .75, .9]).to_dict(),
    )


if __name__ == "__main__":
    main()
