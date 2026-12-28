#!/usr/bin/env python3
"""
Independent Python 3.10 PPML & Complete-Year 2010-2025 Parity Export
Computes country-clustered Poisson PPML (statsmodels GLM Poisson + 25-tumor fixed effects
+ log(deaths) offset + iso3 cluster-robust SEs) across primary models and key sensitivities
(strict phase 3 only, nonindustry excl. UNKNOWN, MV per 1M population, log GDP, WHO region FE,
lagged 2015 CHE on 2016-2025 sites, and 2020-2025 recent sub-window) plus complete-year
2010-2025 primary metrics for cross-language verification against R 4.5.3 (fixest 0.14.2).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = Path(__file__).resolve().parent.parent
AN_DIR = BASE / "results"
VER_DIR = BASE / "results"
VER_DIR.mkdir(parents=True, exist_ok=True)


def calc_ci(y, rvar, w):
    y = np.asarray(y, dtype=float)
    rvar = np.asarray(rvar, dtype=float)
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(y) & np.isfinite(rvar) & np.isfinite(w) & (w > 0)
    y, rvar, w = y[ok], rvar[ok], w[ok]
    order = np.argsort(rvar, kind="mergesort")
    y, w = y[order], w[order]
    wn = w / np.sum(w)
    R = np.cumsum(wn) - 0.5 * wn
    mu = float(np.sum(wn * y))
    return float(2.0 * np.sum(wn * (y - mu) * (R - 0.5)) / mu)


def fit_ppml_py(df_in, outcome_col, covs, fe_cols=("tumor_code",)):
    sub = df_in.dropna(subset=[outcome_col, "cancer_deaths"] + list(covs) + list(fe_cols)).copy()
    parts = [sub[list(covs)].astype(float)]
    for idx_f, fc in enumerate(fe_cols):
        parts.append(pd.get_dummies(sub[fc].astype(str), prefix=fc, drop_first=(idx_f > 0), dtype=float))
    X = pd.concat(parts, axis=1).to_numpy(float)
    y = sub[outcome_col].to_numpy(float)
    off = np.log(sub["cancer_deaths"].to_numpy(float))
    groups = sub["iso3"].to_numpy()
    m = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit(
        cov_type="cluster", cov_kwds={"groups": groups}, maxiter=250
    )
    out = {}
    for i, v in enumerate(covs):
        b = float(m.params[i])
        se = float(m.bse[i])
        out[v] = {
            "beta": b,
            "se_cluster_iso3": se,
            "irr": float(np.exp(b)),
            "irr_ci_low": float(np.exp(b - 1.96 * se)),
            "irr_ci_high": float(np.exp(b + 1.96 * se)),
        }
    return out


def main():
    df_p = pd.read_csv(AN_DIR / "country_tumor_panel_2010_2025.csv")
    df_p16 = pd.read_csv(AN_DIR / "country_tumor_panel_2016_2025.csv")
    df_p20 = pd.read_csv(AN_DIR / "country_tumor_panel_2020_2025.csv")
    df_c = pd.read_csv(AN_DIR / "country_master.csv")
    df_tm = pd.read_csv(AN_DIR / "calibration_per_trial_29.csv")
    mr = json.loads((AN_DIR / "master_results.json").read_text(encoding="utf-8"))

    covs_base = ["log_che_z", "log1p_mv_1k_z", "log1p_phys_z", "uhc_index_z"]
    ppml_py = {
        "all_sites": fit_ppml_py(df_p, "sites_all", covs_base),
        "industry_sites": fit_ppml_py(df_p, "sites_ind", covs_base),
        "phase3_sites": fit_ppml_py(df_p, "sites_p3", covs_base),
        "phase3_strict_sites": fit_ppml_py(df_p, "sites_p3_strict", covs_base),
        "academic_sites": fit_ppml_py(df_p, "sites_acad", covs_base),
        "academic_nounk_sites": fit_ppml_py(df_p, "sites_acad_nounk", covs_base),
        "mv_per_m_pop_sens": fit_ppml_py(df_p, "sites_all", ["log_che_z", "log1p_mv_per_m_pop_z", "log1p_phys_z", "uhc_index_z"]),
        "gdp_sens": fit_ppml_py(df_p, "sites_all", ["log_gdp_z", "log1p_mv_1k_z", "log1p_phys_z", "uhc_index_z"]),
        "who_region_fe_sens": fit_ppml_py(df_p, "sites_all", covs_base, fe_cols=("tumor_code", "who_region")),
        "lagged_che2015_2016_2025_sens": fit_ppml_py(df_p16, "sites_all", ["log_che_2015_z", "log1p_mv_1k_z", "log1p_phys_z", "uhc_index_z"]),
        "recent_2020_2025_sens": fit_ppml_py(df_p20, "sites_all", covs_base),
    }

    # Exact complete-year 2010-2025 pooled C across all primary and sensitivity strata
    df_g = df_c.dropna(subset=["gdp_pc", "cancer_deaths"]).copy()
    d = df_g["cancer_deaths"].to_numpy(float)
    g = df_g["gdp_pc"].to_numpy(float)
    c25 = {
        "ci_all": calc_ci(1000.0 * df_g["sites_all_2010_2025"].to_numpy(float) / d, g, d),
        "ci_ind": calc_ci(1000.0 * df_g["sites_ind_2010_2025"].to_numpy(float) / d, g, d),
        "ci_p3": calc_ci(1000.0 * df_g["sites_p3_2010_2025"].to_numpy(float) / d, g, d),
        "ci_p3_strict": calc_ci(1000.0 * df_g["sites_p3_strict_2010_2025"].to_numpy(float) / d, g, d),
        "ci_nonind": calc_ci(1000.0 * df_g["sites_acad_2010_2025"].to_numpy(float) / d, g, d),
        "ci_nonind_nounk": calc_ci(1000.0 * df_g["sites_acad_nounk_2010_2025"].to_numpy(float) / d, g, d),
        "ci_unique_trials": calc_ci(1000.0 * df_g["trials_unique_2010_2025"].to_numpy(float) / d, g, d),
        "ci_sw_enroll": calc_ci(1000.0 * df_g["sw_enroll_2010_2025"].to_numpy(float) / d, g, d),
    }

    pt_red_exact = float(100.0 * (df_tm["mae_pt_eq"].mean() - df_tm["mae_pt_sw"].mean()) / df_tm["mae_pt_eq"].mean())
    sh_red_exact = float(100.0 * (df_tm["mae_share_eq_pp"].mean() - df_tm["mae_share_sw_pp"].mean()) / df_tm["mae_share_eq_pp"].mean())
    slp_all = abs(float(mr["annual_trends_2010_2025"]["ci_all"]["slope_per_yr"]))
    slp_nc = abs(float(mr["annual_trends_2010_2025"]["ci_excl_china"]["slope_per_yr"]))
    china_att_exact = float(100.0 * (1.0 - slp_nc / slp_all))

    out = {
        "ppml_statsmodels": ppml_py,
        "complete_2010_2025_c": c25,
        "cal29_share_red_pct_exact": sh_red_exact,
        "cal29_patient_red_pct_exact": pt_red_exact,
        "loo25_china_attenuation_pct_exact": china_att_exact,
    }
    out_p = VER_DIR / "py_extended_crosscheck.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[SAVED] {out_p.name} | C25={c25['ci_all']:.5f}, P3_strict={c25['ci_p3_strict']:.5f}, "
        f"MV_pop_IRR={ppml_py['mv_per_m_pop_sens']['log1p_mv_per_m_pop_z']['irr']:.3f}, "
        f"WHO_FE_MV_IRR={ppml_py['who_region_fe_sens']['log1p_mv_1k_z']['irr']:.3f}, "
        f"Lag2015_CHE_IRR={ppml_py['lagged_che2015_2016_2025_sens']['log_che_2015_z']['irr']:.3f}"
    )


if __name__ == "__main__":
    main()
