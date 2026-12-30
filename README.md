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

Shared helper modules are part of this repository under `scripts/helpers/`:

- `scripts/helpers/dr12_predict_meta.py` — metadata fields and CEMP classification used by `stream_parts_d9l2.py`
- `scripts/helpers/merge_by_uid.py` — S/N^2 weighted observation-to-source merge used by `merge_by_uid_d9l2.py`
- `scripts/helpers/build_split_v2.py` — [Fe/H]–[C/Fe] binning scheme and `classify` used by `fig01_bins_plane_before_after.py`
- `scripts/helpers/plot_style.py` — shared figure style and dense-scatter/diagonal panel helpers

## 2. Run the workflow in order

### 00_data — build the D9_L2 dataset

```bash
python scripts/00_data/090_build_D9_globalnorm.py
```

Reads `ds/ds_v2/new_dataset_{train,val,test}_y.csv` and the LAMOST FITS files
referenced by `fits_source_path` (or `--dr12-map`), and writes the normalized
D9_L2 `new_dataset_{train,val,test}_x.npy` and label tables to
`search_A_D9L2/dataset/ds_D9_L2/`.

### 01_train — train the model

```bash
python scripts/01_train/091_train_s7_shared_head.py
```

Trains the shared-head LGADNet candidate-A model. Architecture ablations are
available with `--arch cnn_transformer` and `--arch cnn_only`; run directories
and other hyperparameters can be overridden with `--work-dir`, `--data-dir`,
`--max-epochs`, and the other CLI options.

### 02_infer — DR12 streaming inference and deduplication

Run `stream_parts_d9l2.py` for each DR12 shard and part (the manifest and FITS
directories are configurable with `--manifest-dir` and `--split-dir`):

```bash
python scripts/02_infer/stream_parts_d9l2.py --shard <shard> --part <part>
python scripts/02_infer/merge_stream_d9l2.py
python scripts/02_infer/merge_by_uid_d9l2.py
```

`stream_parts_d9l2.py` predicts with the three candidate-A checkpoints and
writes parts under `search_A_D9L2/stream/`. The merge script concatenates all
successful parts; `merge_by_uid_d9l2.py` applies the S/N^2 weighted
observation-to-source merge and writes `merged_uid/sources_uid.csv.gz` and
`merged_uid/epochs_uid.csv.gz`.

### 03_lamost — LAMOST low-resolution labels

```bash
python scripts/03_lamost/query_lamost_lrs_by_mp_uid.py
python scripts/03_lamost/merge_lamost_mp_labels_by_uid.py
python scripts/03_lamost/build_mp_labeled_table.py
```

These query LAMOST DR12 LRS stellar parameters for MP candidate uids, merge
the labels per uid, and build the labelled MP source table.

### 04_uncertainty — uncertainties for all MP sources

```bash
python scripts/04_uncertainty/mp_uncertainty_d9l2.py --stage all
```

Runs the `build`, `predict`, and `aggregate` stages and writes
`uncertainty/mp_uid_uncertainties.csv.gz`.

### 05_catalog — P_CEMP and release catalog

```bash
python scripts/05_catalog/build_pcemp_final_d9l2.py
python scripts/05_catalog/build_release_catalog_d9l2.py
```

The first script computes `P_CEMP` for the reliable CEMP candidates; the
second assembles the final released MP/CEMP source catalog under
`merged_uid/`.

### 06_eval — evaluation and external comparisons

```bash
python scripts/06_eval/make_candidateA_top3_npz.py
python scripts/06_eval/eval_9rows_all.py
python scripts/06_eval/match_galah_d9l2.py
python scripts/06_eval/build_liu_compare_d9l2.py
```

These produce the candidate-A test prediction archive, the nine-row model
comparison tables, the GALAH DR4 validation match, and the Liu et al. (2026)
comparison tables.

### 07_figures — paper figures

```bash
python scripts/07_figures/fig01_bins_plane_before_after.py
python scripts/07_figures/fig02_representative_spectra_v2.py
python scripts/07_figures/fig03_prediction_comparison_test.py
python scripts/07_figures/fig06_fig_test_pcemp.py
python scripts/07_figures/fig08_ch_gband_cfe_low_high_three_intervals_1x3_clean_notitle.py
python scripts/07_figures/fig09_egp_train_vs_cemp_reliable.py
python scripts/07_figures/fig10_cemp_parameter_density_reliable.py
python scripts/07_figures/fig11_liu_emp_compare.py
python scripts/07_figures/plot_galah_params_d9l2.py
```

Figures are written to `LGADNET_FIGURE_DIR` (default
`search_A_D9L2/figures`), with statistics JSON files under
`search_A_D9L2/figures/stats/` where applicable. `fig06` runs after the P_CEMP
table exists; the EGP figures run after `08_egp`.

### 08_egp — CH G-band EGP index

```bash
python scripts/08_egp/egp_d9l2.py
```

Computes the Placco et al. (2011) EGP index for the reliable final CEMP
candidates and the training CEMPs, writing `egp/rep_egp.csv`.

## 3. Script index

### 00_data
- `090_build_D9_globalnorm.py`: build the D9_L2 normalized training/validation/test arrays.

### 01_train
- `091_train_s7_shared_head.py`: train the candidate-A shared-head model and architecture ablations.

### 02_infer
- `stream_parts_d9l2.py`: streaming DR12 inference for one shard part.
- `merge_stream_d9l2.py`: concatenate streaming prediction parts.
- `merge_by_uid_d9l2.py`: deduplicate predictions by LAMOST uid with S/N^2 weighting.

### 03_lamost
- `query_lamost_lrs_by_mp_uid.py`: query LAMOST DR12 LRS stellar parameters for MP uids.
- `merge_lamost_mp_labels_by_uid.py`: merge LAMOST labels to one row per uid.
- `build_mp_labeled_table.py`: build the labelled MP source table.

### 04_uncertainty
- `mp_uncertainty_d9l2.py`: three-seed reference uncertainty workflow for all MP sources.

### 05_catalog
- `build_pcemp_final_d9l2.py`: compute P_CEMP for reliable CEMP candidates.
- `build_release_catalog_d9l2.py`: assemble the final MP/CEMP release catalog.

### 06_eval
- `make_candidateA_top3_npz.py`: build the candidate-A test prediction archive.
- `eval_9rows_all.py`: evaluate top-5 checkpoints and their means on the test set.
- `match_galah_d9l2.py`: match candidates to GALAH DR4 within 3 arcsec.
- `build_liu_compare_d9l2.py`: compare against the Liu et al. (2026) catalog.

### 07_figures
- `fig01_bins_plane_before_after.py`: training sample in the [Fe/H]-[C/Fe] plane before/after capping.
- `fig02_representative_spectra_v2.py`: representative preprocessed spectra for the three classes.
- `fig03_prediction_comparison_test.py`: independent-test parameter comparison.
- `fig06_fig_test_pcemp.py`: [C/Fe] versus CEMP confidence.
- `fig08_ch_gband_cfe_low_high_three_intervals_1x3_clean_notitle.py`: CH G-band profiles in three parameter windows.
- `fig09_egp_train_vs_cemp_reliable.py`: EGP distribution for training CEMP and final CEMP candidates.
- `fig10_cemp_parameter_density_reliable.py`: density of reliable CEMP candidates in parameter space.
- `fig11_liu_emp_compare.py`: CEMP/EMP comparison with Liu et al. (2026).
- `plot_galah_params_d9l2.py`: GALAH DR4 four-parameter validation figure.

### 08_egp
- `egp_d9l2.py`: build EGP inputs and compute the EGP index.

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
