# Vector control and malaria infection in children aged 6–59 months in sub-Saharan Africa

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24594841.svg)](https://doi.org/10.5281/zenodo.24594841)

Code and aggregated results for:

> **Malaria infection and vector control in children aged 6–59 months in 26 sub-Saharan African countries: a machine learning and doubly robust analysis of 76 national household surveys, 2006–24.** Gmayinaam VU, et al. Manuscript in preparation for *The Lancet Global Health*.

The study pools 76 Demographic and Health Surveys (DHS) and Malaria Indicator Surveys (MIS) from 26 countries (382 482 children tested by rapid diagnostic test). It has two aims:

1. **Prediction.** Seven learners (L2 and elastic-net logistic regression, random forest, XGBoost, LightGBM, CatBoost, multilayer perceptron) and a stacked super learner predict malaria RDT positivity. They are validated by cluster-grouped cross-validation, a temporal hold-out (train 2006–17, test 2018–24) and leave-one-country-out validation, with calibration, decision curve analysis, recalibration and SHAP.
2. **Associations.** Cross-fitted augmented inverse probability weighting (doubly robust) estimates of the associations of child ITN use, household ITN ownership and indoor residual spraying with infection. Sensitivity analyses cover microscopy, ACT exclusion, removal of Malaria Atlas Project covariates, negative-control outcomes (diarrhoea, cough), community coverage and E-values.

Reporting follows TRIPOD+AI and STROBE.

## Data are not included

The DHS/MIS microdata and GPS files may not be redistributed under the [DHS Program terms of use](https://dhsprogram.com/data/terms-of-use.cfm). This repository therefore contains **no individual-level data, no cluster coordinates, no trained models and no row-level predictions**. To reproduce the analysis:

1. Register at <https://dhsprogram.com>, request access to the surveys listed in `docs/Codebook_and_survey_inventory.xlsx` (sheet *Surveys*), and download the flat-file (`.DAT`/`.DCT`) recode zips (PR, HR, IR, KR), the GPS (GE) files and the Geospatial Covariate (GC) files.
2. Put the zips in one folder and point `MALARIA_SSA_RAW` at it (see `data/README.md`).

## Repository structure

```
01_data_pipeline/   read, harmonise and pool DHS/MIS recodes; link GPS and geospatial covariates
02_analysis/        analysis sample, prediction models, tuning, validation, AIPW, sensitivity analyses, figures
results/            aggregated outputs (metrics, effect estimates, tuning trials, diagnostics) – no microdata
figures/            manuscript figures 1–3 and appendix figures S1–S10 (300 dpi PNG and PDF), named as in the paper
docs/               codebook and survey inventory; literature-search screening log and included studies
data/               instructions for obtaining the data (data files themselves are git-ignored)
```

## Setup

Python 3.13 and Node.js (only for the Word report):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
npm install docx@9          # optional: builds the results report (.docx)
export MALARIA_SSA_RAW=/path/to/dhs_downloads
export MALARIA_SSA_WORK=/path/to/working_folder   # defaults to ./work
```

## Reproducing the analysis

| Step | Command (from the repository root) | Output (in `$MALARIA_SSA_WORK`) |
|---|---|---|
| 1 Harmonise survey recodes | `python 01_data_pipeline/harmonize.py` | `out/children/`, `out/women/` per-survey files |
| 2 Harmonise GPS clusters | `python 01_data_pipeline/spatial.py` | `out/spatial/` |
| 3 Pool surveys | `python 01_data_pipeline/combine_survey.py` and `python 01_data_pipeline/combine_spatial.py` | `final/Survey_data/`, `final/Spatial_data/` |
| 4 Geospatial covariates | `python 01_data_pipeline/covariates.py` then `python 01_data_pipeline/merge_covariates.py` | covariates merged on `survey_key` + `cluster` |
| 5 Stata exports and codebook (optional) | `python 01_data_pipeline/write_dta_split.py`, `python 01_data_pipeline/make_docs.py` | `.dta` files, codebook workbook |
| 6 Analysis sample | `python 02_analysis/build_analysis.py` | `ml/analysis_children_6_59m.parquet` |
| 7 Descriptives | `python 02_analysis/descriptives.py`, `python 02_analysis/extra_stats.py` | `ml/results/desc*.csv`, regression |
| 8 Prediction: default suite, tuning, final suite | `bash 02_analysis/run_suite.sh`, `bash 02_analysis/run_tune.sh`, `bash 02_analysis/run_after.sh` | `ml/results/suite*/`, `ml/results/tuning/`, `ml/results/overfit/` |
| 9 Utility and interpretation | `python 02_analysis/confusion_metrics.py`, `python 02_analysis/dca_recal.py`, `python 02_analysis/shap_interpret.py`, `python 02_analysis/nomap_predict.py` | DCA, recalibration, SHAP |
| 10 Associations (AIPW) | `python 02_analysis/causal_aipw.py` | `ml/results/causal_*.csv` |
| 11 Sensitivity analyses | `python 02_analysis/extract_negctl.py`, `python 02_analysis/sensitivity.py`, `python 02_analysis/make_sens_table.py` | `ml/results/sens/`, `sens_table.csv` |
| 12 Figures and report (figures.py writes working names Fig1–Fig9/FigS1–S3; the copies in `figures/` are renamed to the paper's numbering) | `python 02_analysis/figures.py`, `python 02_analysis/build_report_content.py`, `node 02_analysis/build_docx.js` | `ml/figs/`, `ml/report/` |

Run steps 6 onwards with `02_analysis` as the working directory if your Python does not add the script folder to the path. `combine.py` is the original single-step pooling script; `combine_survey.py` and `combine_spatial.py` split it to reduce memory use. Random seeds are fixed (2026) in the modelling scripts. The full pipeline takes several hours on a laptop; tuning is the slowest step.

## Key results (aggregated, in `results/`)

- RDT positivity 24·3% (95% CI 23·8–24·7) in 382 482 children.
- Temporal test AUC 0·795 (super learner) vs 0·746 (logistic regression); calibration slopes 1·02 vs 0·72 (`results/suite_final/metrics_suite.csv`).
- ITN use: adjusted risk ratio 0·94 (0·93–0·95), risk difference −1·49 percentage points (−1·86 to −1·12) (`results/sens_table.csv`).

## Citation

Gmayinaam VU. Vector control and malaria infection in children aged 6–59 months in sub-Saharan Africa: analysis code and aggregated results. Zenodo; 2026. https://doi.org/10.5281/zenodo.24594841 (all versions; v1.0.1: https://doi.org/10.5281/zenodo.24594842). See also `CITATION.cff`. Please also cite the DHS Program and the Malaria Atlas Project when using these methods with their data.

## Licence

Code: MIT (see `LICENSE`). Aggregated results and figures: CC BY 4.0. DHS/MIS data remain subject to the DHS Program terms of use.

## Contact

Vincent Uwumboriyhie Gmayinaam — please open an issue in this repository for questions about the code.
