# Data directory layout

This directory is the user-provided data root for the workflow. Place the
downloaded LAMOST and reference-catalogue files in the subdirectories below.

```text
data/
├── csv/
│   ├── lamost_dr12_snr5.csv
│   ├── apogee_dr17.csv
│   ├── yuan2020.csv
│   ├── lamost_subaru.csv
│   └── saga.csv
├── dr12_fits/
│   └── <spec>.fits.gz
├── galah_validation/
│   └── galah_dr4_sample.csv.gz
└── liu2026/
    └── CEMP_catalog.csv
```

The LAMOST CSV contains the columns used by `scripts/data/build_labels.py`:

```text
obsid, uid, snrg, z, ra, dec, input_ra, input_dec, dist_arcsec, spec, feh
```

The reference-catalog files under `csv/` use the standard schema:

```text
RA, DEC, LOGG, TEFF, C_FE, FE_H
```

The FITS files under `dr12_fits/` are flat files named
`<spec>.fits.gz`. The same directory is used for dataset construction and
for full DR12 inference.

Example command:

```bash
python scripts/data/build_labels.py \
  --lamost-csv data/csv/lamost_dr12_snr5.csv \
  --catalog APOGEE=$PWD/data/csv/apogee_dr17.csv \
  --catalog Yuan2020=$PWD/data/csv/yuan2020.csv \
  --catalog LAMOST-Subaru=$PWD/data/csv/lamost_subaru.csv \
  --catalog SAGA=$PWD/data/csv/saga.csv \
  --fits-dir data/dr12_fits \
  --outdir outputs/labels
```

The resulting label file is:

```text
outputs/labels/spectrum_labels_usable.csv
```

After `build_labels.py`, the downstream layout is:

```text
outputs/labels/spectrum_labels_usable.csv
        -> build_split.py
        -> outputs/split/{train,val,test}.csv
        -> prepare_dataset.py + data/dr12_fits/<spec>.fits.gz
        -> outputs/dataset/{train,val,test}_{x.npy,y.csv}
```
