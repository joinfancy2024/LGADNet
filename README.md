# LGADNet: LAMOST DR12 CEMP Candidate Search

This repository contains the workflow for estimating stellar parameters
(log g, Teff, [C/Fe], [Fe/H]) from LAMOST DR12 spectra, classifying
carbon-enhanced metal-poor (CEMP) candidates, building the metal-poor (MP)
source catalog, and producing the evaluation tables and figures.

The model input spectrum is a rest-frame spectrum on a 1 A grid from 3900 to
8800 A (4901 pixels), normalized by its L2 norm scaled to RMS = 1.

## Repository layout

Run commands from the repository root. Paths are defined in `scripts/config.py`
relative to the repository root.

```text
LGADNet/
├── data/                       # user-provided inputs
│   ├── csv/                    # LAMOST catalogue and high-resolution reference catalogues
│   ├── dr12_fits/              # flat SNR > 5 FITS spectra for dataset construction and DR12 inference
│   ├── galah_validation/       # GALAH DR4 comparison sample
│   └── liu2026/                # Liu et al. (2026) catalogue
├── outputs/                    # generated results
│   ├── labels/                 # label tables
│   ├── split/                  # train/validation/test split tables
│   ├── dataset/                # normalized spectral arrays and label tables
│   ├── model_weights/          # model checkpoints used for inference and uncertainty
│   ├── training_runs/          # training checkpoints and logs
│   ├── stream/                 # streaming prediction parts
│   ├── merged/                 # concatenated DR12 prediction table
│   ├── merged_uid/             # source-level and observation-level tables merged by uid
│   ├── lamost_lrs/             # LAMOST low-resolution label tables
│   ├── uncertainty/            # uncertainty and P_CEMP tables
│   ├── liu_compare/            # Liu comparison table
│   ├── evaluation/             # test evaluation and GALAH comparison results
│   ├── figures/                # figures and optional statistics JSON files
│   ├── egp/                    # EGP input table
│   └── manifests/              # inference task lists
├── release/
│   └── catalog.csv.gz          # final 26-column release catalogue
└── scripts/
    ├── config.py               # shared repository paths
    ├── utils.py                # shared preprocessing, classification, merging, and plotting helpers
    ├── data/                   # label, split, and dataset construction
    ├── training/               # model training
    ├── inference/              # streaming inference and uid merging
    ├── lamost/                 # LAMOST low-resolution labels
    ├── uncertainty/            # uncertainty estimation
    ├── catalog/                # P_CEMP and final catalogue construction
    ├── evaluation/             # test and external comparisons
    ├── egp/                    # EGP calculation
    └── figures/                # figure scripts
```

## Input data

### LAMOST catalogue

Put the LAMOST DR12 low-resolution catalogue CSV under:

```text
data/csv/lamost_dr12_snr5.csv
```

The CSV should contain the columns used by the workflow, including:

```text
obsid, uid, snrg, z, ra, dec, input_ra, input_dec, dist_arcsec, spec, feh
```

### LAMOST spectra

Put all SNR > 5 FITS spectra flat in one directory:

```text
data/dr12_fits/
```

Each file is named:

```text
<spec>.fits.gz
```

For example:

```text
spec-55859-F5902_sp01-038.fits.gz
```

The same `data/dr12_fits/` directory is used for dataset construction and for
full DR12 inference. `obsid` links a table row to a spectrum, and `spec`
locates the local FITS file. The LAMOST download provides flat `.fits.gz`
files; the `file` column is not required.

### High-resolution reference catalogues

Place the reference catalogues under `data/csv/`:

```text
data/csv/
├── apogee_dr17.csv
├── yuan2020.csv
├── lamost_subaru.csv
└── saga.csv
```

They use the standard label schema:

```text
RA, DEC, LOGG, TEFF, C_FE, FE_H
```

Training labels are built by cross-matching the LAMOST catalogue with these
high-resolution catalogues.

### External validation samples

Place external comparison inputs under `data/`:

```text
data/galah_validation/galah_dr4_sample.csv.gz
data/liu2026/CEMP_catalog.csv
```

`liu2026/CEMP_catalog.csv` is the published Liu et al. (2026) catalogue with
columns `combined_obsid, Teff, logg, FeH, CFe`. `galah_dr4_sample.csv.gz`
contains the GALAH DR4 sample used for external comparison.

## Dataset archive

The precomputed training, validation, and test arrays and model weights are
available on Baidu Netdisk:

- Link: https://pan.baidu.com/s/1pZOgp-gbRWfYa0OTx78b9w?pwd=acjb
- Extraction code: acjb

The archive contains:

```text
train_x.npy, train_y.csv
val_x.npy,   val_y.csv
test_x.npy,  test_y.csv
model_weights/model_1.pth
model_weights/model_2.pth
model_weights/model_3.pth
```

To run evaluation or figures directly from these files, place the arrays in:

```text
outputs/dataset/
```

and the weights in:

```text
outputs/model_weights/
```

To rebuild the dataset from raw data, use the `data/` inputs and run the data
stage below.

## Workflow

### 1. Build training labels and dataset

Build the label table from the LAMOST catalogue and reference catalogues:

```bash
python scripts/data/build_labels.py \
  --lamost-csv data/csv/lamost_dr12_snr5.csv \
  --catalog APOGEE=data/csv/apogee_dr17.csv \
  --catalog Yuan2020=data/csv/yuan2020.csv \
  --catalog LAMOST-Subaru=data/csv/lamost_subaru.csv \
  --catalog SAGA=data/csv/saga.csv \
  --fits-dir data/dr12_fits \
  --outdir outputs/labels
```

This writes:

```text
outputs/labels/spectrum_labels_usable.csv
```

Build the stratified train/validation/test split:

```bash
python scripts/data/build_split.py
```

Build the normalized spectral arrays and label tables:

```bash
python scripts/data/prepare_dataset.py
```

Outputs:

```text
outputs/split/train.csv, val.csv, test.csv
outputs/dataset/train_x.npy, train_y.csv
outputs/dataset/val_x.npy,   val_y.csv
outputs/dataset/test_x.npy,  test_y.csv
```

### 2. Train the model

```bash
python scripts/training/train_model.py
```

The training script supports architecture and optimization overrides through
its command-line options. Checkpoints and logs are written under:

```text
outputs/training_runs/
```

### 3. Full DR12 inference

Create the inference manifests from the flat FITS directory:

```bash
python scripts/inference/build_manifests.py
```

This writes fixed-size task lists under:

```text
outputs/manifests/part_0000.txt
outputs/manifests/part_0001.txt
...
```

Run each part:

```bash
python scripts/inference/predict_shards.py --part 0
python scripts/inference/predict_shards.py --part 1
```

Prediction parts are written to `outputs/stream/`. Merge them:

```bash
python scripts/inference/merge_predictions.py
```

This writes:

```text
outputs/merged/dr12_predictions.csv.gz
```

Merge repeated observations by LAMOST uid:

```bash
python scripts/inference/merge_by_uid.py
```

This writes:

```text
outputs/merged_uid/sources_uid.csv.gz
outputs/merged_uid/epochs_uid.csv.gz
```

`merge_by_uid.py` reads `obsid -> uid` from
`data/csv/lamost_dr12_snr5.csv`. If the prediction covers obsids outside that
catalogue, provide a catalogue with the corresponding `obsid` and `uid`
values.

### 4. LAMOST low-resolution labels

```bash
python scripts/lamost/query_labels.py
python scripts/lamost/merge_labels.py
```

`query_labels.py` queries LAMOST DR12 stellar parameters for MP candidate uids.
`merge_labels.py` merges the labels per uid and builds the MP source table:

```text
outputs/lamost_lrs/lamost_lrs_stellar_by_mp_uid.csv.gz
outputs/lamost_lrs/lamost_mp_uid_labels.csv.gz
outputs/merged_uid/mp_sources_uid.csv.gz
```

### 5. Uncertainties and P_CEMP

```bash
python scripts/uncertainty/estimate_uncertainty.py --stage all
```

This uses nine checkpoints in `outputs/model_weights/uncertainty/`
(`seed1_1.pth` ... `seed3_3.pth`) and writes:

```text
outputs/uncertainty/mp_uid_uncertainties.csv.gz
```

Compute the CEMP probability:

```bash
python scripts/catalog/compute_pcemp.py
```

This writes:

```text
outputs/uncertainty/p_cemp.csv.gz
```

Assemble the final release catalogue:

```bash
python scripts/catalog/build_catalog.py
```

The final table has 26 columns and is written to:

```text
release/catalog.csv.gz
```

### 6. Evaluation

```bash
python scripts/evaluation/average_predictions.py
python scripts/evaluation/evaluate_models.py --run <experiment_name>
python scripts/evaluation/match_galah.py
python scripts/evaluation/compare_liu.py
```

### 7. EGP and figures

Compute the Placco et al. (2011) EGP index:

```bash
python scripts/egp/build_egp.py
```

This writes:

```text
outputs/egp/rep_egp.csv
```

Build the figures:

```bash
python scripts/figures/bins_plane.py
python scripts/figures/representative_spectra.py
python scripts/figures/prediction_comparison.py
python scripts/figures/confidence.py
python scripts/figures/ch_gband.py
python scripts/figures/egp.py
python scripts/figures/parameter_density.py
python scripts/figures/liu_emp.py
python scripts/figures/galah_params.py
```

Figures and optional statistics JSON files are written under
`outputs/figures/` and `outputs/figures/stats/`.

## Dependencies

Use Python 3.12 or later. From the repository root:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` records package versions from the active Conda base
environment. The PyTorch build may need to match the host CUDA setup.
