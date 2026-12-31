# LGADNet: LAMOST DR12 CEMP Candidate Search (D9_L2 Workflow)

This repository contains the D9_L2 workflow for estimating stellar parameters
(log g, Teff, [C/Fe], [Fe/H]) from LAMOST DR12 spectra, classifying
carbon-enhanced metal-poor (CEMP) candidates, building the metal-poor (MP)
source catalog, and producing the evaluation tables and paper figures.

The D9_L2 input is a rest-frame spectrum on a 1 A grid from 3900 to 8800 A
(4901 pixels), normalized by the L2 norm scaled to RMS = 1.

## Dataset download

The dataset archive is available on Baidu Netdisk:

- Link: https://pan.baidu.com/s/1pZOgp-gbRWfYa0OTx78b9w?pwd=acjb
- Extraction code: acjb

The archive contains `train_x.npy`, `train_y.csv`, `val_x.npy`, `val_y.csv`,
`test_x.npy`, `test_y.csv`, `README.md`, and `model_weights/model_1.pth` to
`model_weights/model_3.pth`.

The public archive uses these short file names. The workflow scripts use the
internal names `new_dataset_{train,val,test}_{x.npy,y.csv}` inside
`search_A_D9L2/dataset/ds_D9_L2/`; rename the downloaded files accordingly
when placing them into the working data root.

## 1. Configure the data root

The scripts use environment variables for all data locations. Set them once
before running the workflow; no local paths need to be edited in the scripts.

```bash
export LGADNET_ROOT="/path/to/lgadnet_data"
# Optional overrides:
# export LGADNET_SEARCH_ROOT="$LGADNET_ROOT/search_A_D9L2"
# export LGADNET_SPLIT_DIR="$LGADNET_ROOT/dr12_fits/split_all"
# export LGADNET_MANIFEST_DIR="$LGADNET_ROOT/manifests"
# export LGADNET_DR12_MAP="$LGADNET_ROOT/cemp_pipeline_lgadnet_v6_cemp3020_bs3072_labelscale_fixed/dr12_predict_all.csv"
# export LGADNET_FIGURE_DIR="$LGADNET_SEARCH_ROOT/figures"
```

| Variable | Meaning | Default |
| --- | --- | --- |
| `LGADNET_ROOT` | Data root containing `ds/`, `globalnorm_exp/`, `labels/`, and `search_A_D9L2/` | `/path/to/lgadnet_data` |
| `LGADNET_SEARCH_ROOT` | Output/working root for the D9_L2 search | `$LGADNET_ROOT/search_A_D9L2` |
| `LGADNET_SPLIT_DIR` | Sharded DR12 FITS spectra | `$LGADNET_ROOT/dr12_fits/split_all` |
| `LGADNET_MANIFEST_DIR` | Shard manifest directory | `$LGADNET_ROOT/manifests` |
| `LGADNET_DR12_MAP` | Fallback obsid-to-FITS source-path table | `$LGADNET_ROOT/cemp_pipeline_lgadnet_v6_cemp3020_bs3072_labelscale_fixed/dr12_predict_all.csv` |
| `LGADNET_FIGURE_DIR` | Figure output directory | `$LGADNET_SEARCH_ROOT/figures` |

Run commands from the repository root. The scripts expect the data tree to
follow the layout below (only the files used by the stage being run must
exist):

```text
$LGADNET_ROOT/
├── ds/ds_v2/                               # training/validation/test source tables
├── ds/ds_D9_L2/                            # test arrays used by evaluation scripts
├── labels/spectrum_labels_usable.csv
├── split_v2/                               # train/validation split tables
├── globalnorm_exp/                         # trained checkpoints and evaluation outputs
├── galah_validation/                       # GALAH DR4 comparison sample
├── manifests/                              # shard manifests for streaming inference
├── dr12_fits/split_all/                    # sharded DR12 FITS spectra
└── search_A_D9L2/
    ├── dataset/ds_D9_L2/                   # generated D9_L2 arrays and labels
    ├── stream/                             # streaming prediction parts
    ├── merged/                             # concatenated DR12 predictions
    ├── merged_uid/                         # source/epoch tables merged by uid
    ├── lamost_lrs/                         # LAMOST low-resolution label tables
    ├── uncertainty/                        # uncertainty and P_CEMP tables
    ├── liu_compare/                        # Liu et al. (2026) comparison tables
    ├── training_runs/                      # model checkpoints and logs
    ├── figures/                            # figures and stats
    └── egp/                                # EGP table
```

Shared functions are collected in `scripts/utils.py`:

- metadata fields and CEMP classification used by `predict_shards.py` and `merge_by_uid.py`;
- the S/N^2 weighted observation-to-source merge used by `merge_by_uid.py`;
- shared figure style and dense-scatter/diagonal panel helpers used by the figure scripts.

The dataset split construction and per-class [Fe/H]–[C/Fe] binning scheme live in
`scripts/data/build_split.py`.

## 2. Run the workflow in order

### data — build the D9_L2 dataset

```bash
python scripts/data/prepare_dataset.py
python scripts/data/build_split.py
```

Reads `ds/ds_v2/new_dataset_{train,val,test}_y.csv` and the LAMOST FITS files
referenced by `fits_source_path` (or `--dr12-map`), and writes the normalized
D9_L2 `new_dataset_{train,val,test}_x.npy` and label tables to
`search_A_D9L2/dataset/ds_D9_L2/`.

### training — train the model

```bash
python scripts/training/train_model.py
```

Trains the shared-head LGADNet candidate-A model. Architecture ablations are
available with `--arch cnn_transformer` and `--arch cnn_only`; run directories
and other hyperparameters can be overridden with `--work-dir`, `--data-dir`,
`--max-epochs`, and the other CLI options.

### inference — DR12 streaming inference and deduplication

Run `predict_shards.py` for each DR12 shard and part (the manifest and FITS
directories are configurable with `--manifest-dir` and `--split-dir`):

```bash
python scripts/inference/predict_shards.py --shard <shard> --part <part>
python scripts/inference/merge_predictions.py
python scripts/inference/merge_by_uid.py
```

`predict_shards.py` predicts with the three candidate-A checkpoints and
writes parts under `search_A_D9L2/stream/`. The merge script concatenates all
successful parts; `merge_by_uid.py` applies the S/N^2 weighted
observation-to-source merge and writes `merged_uid/sources_uid.csv.gz` and
`merged_uid/epochs_uid.csv.gz`.

### lamost — LAMOST low-resolution labels

```bash
python scripts/lamost/query_labels.py
python scripts/lamost/merge_labels.py
python scripts/lamost/build_table.py
```

These query LAMOST DR12 LRS stellar parameters for MP candidate uids, merge
the labels per uid, and build the labelled MP source table.

### uncertainty — uncertainties for all MP sources

```bash
python scripts/uncertainty/estimate_uncertainty.py --stage all
```

Runs the `build`, `predict`, and `aggregate` stages and writes
`uncertainty/mp_uid_uncertainties.csv.gz`.

### catalog — P_CEMP and release catalog

```bash
python scripts/catalog/compute_pcemp.py
python scripts/catalog/build_catalog.py
```

The first script computes `P_CEMP` for the reliable CEMP candidates; the
second assembles the final MP/CEMP source catalog at
`release/catalog.csv.gz`.

### evaluation — evaluation and external comparisons

```bash
python scripts/evaluation/average_predictions.py
python scripts/evaluation/evaluate_models.py
python scripts/evaluation/match_galah.py
python scripts/evaluation/compare_liu.py
```

These produce the candidate-A test prediction archive, the nine-row model
comparison tables, the GALAH DR4 validation match, and the Liu et al. (2026)
comparison tables.

### figures — paper figures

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

Figures are written to `LGADNET_FIGURE_DIR` (default
`search_A_D9L2/figures`), with statistics JSON files under
`search_A_D9L2/figures/stats/` where applicable. The `confidence.py` script
runs after the P_CEMP table exists; the EGP figures run after `egp`.

### egp — CH G-band EGP index

```bash
python scripts/egp/build_egp.py
```

Computes the Placco et al. (2011) EGP index for the reliable final CEMP
candidates and the training CEMPs, writing `egp/rep_egp.csv`.

## 3. Script index

### data
- `prepare_dataset.py`: build the D9_L2 normalized training/validation/test arrays.
- `build_split.py`: build the stratified training/validation/test split tables and define the [Fe/H]–[C/Fe] bins.

### training
- `train_model.py`: train the candidate-A shared-head model and architecture ablations.

### inference
- `predict_shards.py`: streaming DR12 inference for one shard part.
- `merge_predictions.py`: concatenate streaming prediction parts.
- `merge_by_uid.py`: deduplicate predictions by LAMOST uid with S/N^2 weighting.

### lamost
- `query_labels.py`: query LAMOST DR12 LRS stellar parameters for MP uids.
- `merge_labels.py`: merge LAMOST labels to one row per uid.
- `build_table.py`: build the labelled MP source table.

### uncertainty
- `estimate_uncertainty.py`: three-seed reference uncertainty workflow for all MP sources.

### catalog
- `compute_pcemp.py`: compute P_CEMP for reliable CEMP candidates.
- `build_catalog.py`: assemble the final MP/CEMP release catalog.

### evaluation
- `average_predictions.py`: build the candidate-A test prediction archive.
- `evaluate_models.py`: evaluate top-5 checkpoints and their means on the test set.
- `match_galah.py`: match candidates to GALAH DR4 within 3 arcsec.
- `compare_liu.py`: compare against the Liu et al. (2026) catalog.

### figures
- `bins_plane.py`: training sample in the [Fe/H]-[C/Fe] plane before/after capping.
- `representative_spectra.py`: representative preprocessed spectra for the three classes.
- `prediction_comparison.py`: independent-test parameter comparison.
- `confidence.py`: [C/Fe] versus CEMP confidence.
- `ch_gband.py`: CH G-band profiles in three parameter windows.
- `egp.py`: EGP distribution for training CEMP and final CEMP candidates.
- `parameter_density.py`: density of reliable CEMP candidates in parameter space.
- `liu_emp.py`: CEMP/EMP comparison with Liu et al. (2026).
- `galah_params.py`: GALAH DR4 four-parameter validation figure.

### egp
- `build_egp.py`: build EGP inputs and compute the EGP index.

## 4. Dependencies and citation

Use Python 3.12 or later. From the repository root, install the dependencies
with:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` records the package versions from the active Conda base
environment. The PyTorch build may need to match the host's CUDA setup.

Paper: *LAMOST DR12 CEMP Candidate Search and Catalog Construction*. Please cite
the corresponding paper when using this code.
