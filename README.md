# Global Mismatch Between Oncology Trial Sites and Cancer Mortality Across 186 Countries, 2010–2025

Reproducible Python and R 4.5.3 scripts for global oncology clinical trial footprint harvesting, concentration-index and Gini health inequality estimation, country-clustered Poisson pseudo-maximum likelihood (PPML via fixest) modeling, vector figure generation, and country-level summary tables accompanying the study above. All analyses use open-access ClinicalTrials.gov v2, IARC GLOBOCAN, IAEA DIRAC, WHO GHO, and World Bank public datasets.

## Contents

### `code/`
- `code/01a_download_ctgov_oncology_2010_2026.py`
- `code/01b_download_global_burden_dirac_wb_gho_registries.py`
- `code/01c_seal_raw_sha256.py`
- `code/02_analyze_p25.py`
- `code/02b_r_crosscheck_p25.R`
- `code/04_make_figures.py`

### `results/`
- `results/annual_inequality.csv`
- `results/calibration_pairs.csv`
- `results/calibration_per_trial_29.csv`
- `results/country_master.csv`
- `results/country_regression_complete.csv`
- `results/country_regression_mvpos.csv`
- `results/country_tumor_panel_2010_2025.csv`
- `results/master_results.json`
- `results/multiverse_20_specs.csv`
- `results/ppml_fixest_results.json`
- `results/r_crosscheck_results.json`
- `results/tumor_25_matrix.csv`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python 3.10 and R 4.5.3 dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify file integrity against `environment/manifest_sha256.json`.
3. Run the numbered data-acquisition, statistical analysis, independent R cross-verification, and figure-generation scripts in `code/` sequentially. Frozen summary outputs matching the published study are provided in `results/`.

## License

Released under the MIT License (see `LICENSE`).
