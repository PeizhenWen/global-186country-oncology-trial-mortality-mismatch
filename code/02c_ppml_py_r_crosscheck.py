#!/usr/bin/env python3
"""
Article 71 (A71) — Independent Python 3.10 PPML & Complete-Year 2010-2025 Parity Export
Computes country-clustered Poisson PPML (statsmodels GLM Poisson + 25-tumor fixed effects
+ log(deaths) offset + iso3 cluster-robust SEs) and complete-year 2010-2025 primary metrics
for independent cross-language verification against R 4.5.3 (fixest 0.14.2).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = Path(__file__).resolve().parents[2]
AN_DIR = BASE / "_WORK" / "03_analysis"
VER_DIR = BASE / "_WORK" / "06_verification"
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


def main():
    df_p = pd.read_csv(AN_DIR / "country_tumor_panel_2010_2025.csv")
    df_c = pd.read_csv(AN_DIR / "country_master.csv")
    df_tm = pd.read_csv(AN_DIR / "calibration_per_trial_29.csv")
    mr = json.loads((AN_DIR / "master_results.json").read_text(encoding="utf-8"))

    # 1. Python statsmodels country-clustered Poisson PPML across all 4 outcomes
    covs = ["log_che_z", "log1p_mv_1k_z", "log1p_phys_z", "uhc_index_z"]
    dummies = pd.get_dummies(df_p["tumor_code"], prefix="t", drop_first=False, dtype=float)
    X = pd.concat([df_p[covs], dummies], axis=1).to_numpy(float)
    off = np.log(df_p["cancer_deaths"].to_numpy(float))
    groups = df_p["iso3"].to_numpy()

    ppml_py = {}
    for key, col in [
        ("all_sites", "sites_all"),
        ("industry_sites", "sites_ind"),
        ("phase3_sites", "sites_p3"),
        ("academic_sites", "sites_acad"),
    ]:
        m = sm.GLM(df_p[col].to_numpy(float), X, family=sm.families.Poisson(), offset=off).fit(
            cov_type="cluster", cov_kwds={"groups": groups}, maxiter=200
        )
        ppml_py[key] = {}
        for i, v in enumerate(covs):
            b = float(m.params[i])
            se = float(m.bse[i])
            ppml_py[key][v] = {
                "beta": b,
                "se_cluster_iso3": se,
                "irr": float(np.exp(b)),
                "irr_ci_low": float(np.exp(b - 1.96 * se)),
                "irr_ci_high": float(np.exp(b + 1.96 * se)),
            }

    # 2. Exact complete-year 2010-2025 pooled C (all, industry, phase 3, nonindustry)
    df_g = df_c.dropna(subset=["gdp_pc", "cancer_deaths"]).copy()
    d = df_g["cancer_deaths"].to_numpy(float)
    g = df_g["gdp_pc"].to_numpy(float)
    s_all = df_g["sites_all_2010_2025"].to_numpy(float)
    s_ind = df_g["sites_ind_2010_2025"].to_numpy(float)
    s_p3 = df_g["sites_p3_2010_2025"].to_numpy(float)
    s_nonind = s_all - s_ind

    c25 = {
        "ci_all": calc_ci(1000.0 * s_all / d, g, d),
        "ci_ind": calc_ci(1000.0 * s_ind / d, g, d),
        "ci_p3": calc_ci(1000.0 * s_p3 / d, g, d),
        "ci_nonind": calc_ci(1000.0 * s_nonind / d, g, d),
    }

    # 3. Exact unrounded 29-trial patient MAE relative reduction & China 2010-2025 LOO attenuation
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
    print(f"[SAVED] {out_p} | C25_all={c25['ci_all']:.5f}, C25_nonind={c25['ci_nonind']:.5f}, pt_red={pt_red_exact:.4f}%, chn_att={china_att_exact:.4f}%")


if __name__ == "__main__":
    main()
