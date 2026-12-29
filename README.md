# Global Mismatch Between Oncology Trial Sites and Cancer Mortality Across 186 Countries, 2010–2025

Reproducible Python 3.10 and R 4.5.3 (`fixest` 0.14.2 / `sandwich`) analysis pipeline, cleaned ICD-10 25-tumor crosswalk, complete-year 2010–2025 health inequality and leave-one-country-out modeling (including time-varying annual World Bank GDP ranks, exact `t(df=14)` and Newey–West HAC inference), country-clustered Poisson pseudo-maximum likelihood (PPML) models retaining all zero-site cells (plus 7 prespecified sensitivities), income-stratified IAEA DIRAC radiotherapy hurdles, Jann two-fold Oaxaca–Blinder decompositions, trial-clustered phase 3 accrual validation, vector figure generation, and 54/54 independent Python–R cross-verification manifests.

All analyses rely exclusively on open-access ClinicalTrials.gov API v2, IARC GLOBOCAN 2024, IAEA DIRAC 2026, World Bank Open Data (latest and historical 2010–2025 annual series), WHO Global Health Observatory, EU CTIS, and ISRCTN public datasets.

## Contents

### `code/`
- `code/01a_download_ctgov_oncology_2010_2026.py`
- `code/01b_download_global_burden_dirac_wb_gho_registries.py`
- `code/01c_seal_raw_sha256.py`
- `code/02_analyze_p25.py`
- `code/02b_r_crosscheck_p25.R`
- `code/02c_ppml_py_r_crosscheck.py`
- `code/04_make_figures.py`

### `results/`
- `results/annual_inequality.csv`
- `results/calibration_pairs.csv`
- `results/calibration_per_trial_29.csv`
- `results/country_master.csv`
- `results/country_regression_complete.csv`
- `results/country_regression_mvpos.csv`
- `results/country_tumor_panel_2010_2025.csv`
- `results/country_tumor_panel_2016_2025.csv`
- `results/country_tumor_panel_2020_2025.csv`
- `results/master_results.json`
- `results/multiverse_20_specs.csv`
- `results/ppml_fixest_results.json`
- `results/py_extended_crosscheck.json`
- `results/r_crosscheck_results.json`
- `results/r_session_info.txt`
- `results/tumor_25_matrix.csv`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Verification Summary

- **Complete-Year Primary Window**: 2010–2025 (62,481 ClinicalTrials.gov mapped interventional oncology trials; 788,685 facility-site occurrences across 186 GLOBOCAN countries; provisional 2026 entries isolated as right-censored).
- **Cleaned 25-Tumor ICD-10 Crosswalk**: 41,658 mapped trials (603,561 site occurrences; Spearman ρ = −0.65, *P* < .001 vs LMIC death share), paired with umbrella HNSCC merged 22-category (ρ = −0.54) and broad biliary-tract (ρ = −0.63) sensitivities.
- **Cross-Language Parity**: `results/r_crosscheck_results.json` documents **54/54 PASS** checks between Python 3.10 (`statsmodels`/`NumPy`/`SciPy`) and R 4.5.3 (`fixest`/`sandwich`, including both Newey–West HAC lag-1 and lag-2 SEs) within tolerance `≤ 1e-4` (observed maximum absolute difference `5.41e-06`).

## Reproduction

1. Install the Python 3.10 and R 4.5.3 dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify file integrity against `environment/manifest_sha256.json`.
3. Run the data-acquisition scripts (`01a`–`01c`), primary analysis engine (`02_analyze_p25.py`), Python extended PPML cross-check (`02c_ppml_py_r_crosscheck.py`), independent R cross-verification (`02b_r_crosscheck_p25.R`), and figure generator (`04_make_figures.py`) sequentially. Frozen summary outputs matching the manuscript are provided in `results/`.

## License

Released under the MIT License (see `LICENSE`).
