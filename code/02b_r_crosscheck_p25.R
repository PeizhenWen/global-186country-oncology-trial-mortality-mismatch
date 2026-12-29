#!/usr/bin/env Rscript
# Independent R 4.5.3 + fixest 0.14.2 Cross-Verification & Country-Clustered Poisson PPML Engine
# 1. Country-Clustered Poisson PPML (fixest::fepois with 25-tumor FE & log(deaths) offset, cluster=~iso3)
#    on complete-year 2010-2025 panel + 7 prespecified sensitivity models (with both pr2 & within wpr2!)
# 2. NCT-Cluster-Bootstrapped Per-Trial Accrual-Share & Patient MAE + Pearson r + Spearman rho Parity
# 3. Complete-Year 2010-2025 Longitudinal Trend (HC3 exact t(df=14) & Newey-West HAC lags 1-2) + China LOO Parity
# 4. Complete-Year 2010-2025 Primary Inequality, 25-Tumor Cleaned Spearman, Radiotherapy Hurdle, Oaxaca-Blinder & Multiverse Parity

suppressPackageStartupMessages({
  library(fixest)
  library(sandwich)
  library(lmtest)
  library(jsonlite)
})

args_all <- commandArgs(trailingOnly = FALSE)
script_flag <- "--file="
script_path <- gsub("~\\+~", " ", sub(script_flag, "", args_all[grep(script_flag, args_all)][1]))
base_dir <- normalizePath(file.path(dirname(script_path), ".."), mustWork = TRUE)
an_dir <- file.path(base_dir, "results")
ver_dir <- file.path(base_dir, "results")

py <- fromJSON(file.path(an_dir, "master_results.json"), simplifyVector = TRUE)
df_c <- read.csv(file.path(an_dir, "country_master.csv"), stringsAsFactors = FALSE)
df_reg <- read.csv(file.path(an_dir, "country_regression_complete.csv"), stringsAsFactors = FALSE)
df_t <- read.csv(file.path(an_dir, "tumor_25_matrix.csv"), stringsAsFactors = FALSE)
df_ann <- read.csv(file.path(an_dir, "annual_inequality.csv"), stringsAsFactors = FALSE)
df_cal <- read.csv(file.path(an_dir, "calibration_pairs.csv"), stringsAsFactors = FALSE)
df_tm <- read.csv(file.path(an_dir, "calibration_per_trial_29.csv"), stringsAsFactors = FALSE)
df_panel <- read.csv(file.path(an_dir, "country_tumor_panel_2010_2025.csv"), stringsAsFactors = FALSE)
df_panel16 <- read.csv(file.path(an_dir, "country_tumor_panel_2016_2025.csv"), stringsAsFactors = FALSE)
df_panel20 <- read.csv(file.path(an_dir, "country_tumor_panel_2020_2025.csv"), stringsAsFactors = FALSE)
df_mv <- read.csv(file.path(an_dir, "multiverse_20_specs.csv"), stringsAsFactors = FALSE)

# ------------------------------------------------------------------------------
# A. PRIMARY & SENSITIVITY ECONOMETRIC MODELS: Country-Clustered Poisson PPML
# ------------------------------------------------------------------------------
fit_ppml_block <- function(df_in, outcome_col, rhs = "log_che_z + log1p_mv_1k_z + log1p_phys_z + uhc_index_z", fe = "tumor_code") {
  f <- as.formula(paste0(outcome_col, " ~ ", rhs, " | ", fe))
  m <- fepois(f, data = df_in, offset = ~log(cancer_deaths), cluster = ~iso3)
  ct <- coeftable(m)
  coefs <- list()
  for (v in rownames(ct)) {
    b <- as.numeric(ct[v, 1])
    se <- as.numeric(ct[v, 2])
    pv <- as.numeric(ct[v, 4])
    coefs[[v]] <- list(
      beta = b,
      se_cluster_iso3 = se,
      irr = exp(b),
      irr_ci_low = exp(b - 1.96 * se),
      irr_ci_high = exp(b + 1.96 * se),
      p = pv
    )
  }
  pr2_v <- as.numeric(fitstat(m, "pr2")$pr2)
  wpr2_v <- tryCatch(as.numeric(fitstat(m, "wpr2")$wpr2), error = function(e) NA_real_)
  # Also compute explicit deviance within pseudo-R2 vs FE+offset-only null model!
  f_null <- as.formula(paste0(outcome_col, " ~ 1 | ", fe))
  m_null <- tryCatch(fepois(f_null, data = df_in, offset = ~log(cancer_deaths)), error = function(e) NULL)
  dev_wpr2 <- if (!is.null(m_null)) as.numeric(1 - logLik(m) / logLik(m_null)) else wpr2_v
  used_rows <- if (!is.null(m$obs_selection$obsRemoved)) df_in[-abs(m$obs_selection$obsRemoved), ] else df_in
  list(
    outcome = outcome_col,
    formula = paste0(outcome_col, " ~ ", rhs, " | ", fe),
    n_cells = as.integer(m$nobs),
    n_countries_clusters = length(unique(used_rows$iso3)),
    n_tumors_fe = length(unique(used_rows$tumor_code)),
    n_zero_site_cells = sum(used_rows[[outcome_col]] == 0),
    pseudo_r2 = round(pr2_v, 4),
    within_pseudo_r2 = round(wpr2_v, 4),
    within_mcfadden_r2_vs_fe_offset = round(dev_wpr2, 4),
    coefs = coefs
  )
}

ppml_res <- list(
  fixest_version = as.character(packageVersion("fixest")),
  panel_window = "2010-2025 complete calendar years (cleaned ICD-10 25-tumor crosswalk)",
  offset = "log(cancer_deaths)",
  fixed_effects = "tumor_code (25 GLOBOCAN 2024 tumor types)",
  clustering = "country (iso3)",
  all_sites = fit_ppml_block(df_panel, "sites_all"),
  industry_sites = fit_ppml_block(df_panel, "sites_ind"),
  academic_sites = fit_ppml_block(df_panel, "sites_acad"),
  academic_nounk_sites = fit_ppml_block(df_panel, "sites_acad_nounk"),
  phase3_sites = fit_ppml_block(df_panel, "sites_p3"),
  phase3_strict_sites = fit_ppml_block(df_panel, "sites_p3_strict"),
  mv_per_m_pop_sens = fit_ppml_block(df_panel, "sites_all", rhs = "log_che_z + log1p_mv_per_m_pop_z + log1p_phys_z + uhc_index_z"),
  gdp_sens = fit_ppml_block(df_panel, "sites_all", rhs = "log_gdp_z + log1p_mv_1k_z + log1p_phys_z + uhc_index_z"),
  who_region_fe_sens = fit_ppml_block(df_panel, "sites_all", fe = "tumor_code + who_region"),
  lagged_che2015_2016_2025_sens = fit_ppml_block(df_panel16[!is.na(df_panel16$log_che_2015_z), ], "sites_all", rhs = "log_che_2015_z + log1p_mv_1k_z + log1p_phys_z + uhc_index_z"),
  recent_2020_2025_sens = fit_ppml_block(df_panel20, "sites_all")
)
write_json(ppml_res, file.path(an_dir, "ppml_fixest_results.json"), auto_unbox = TRUE, pretty = TRUE)

# ------------------------------------------------------------------------------
# B. INDEPENDENT PYTHON <-> R PARITY CHECKS (ALL TOLERANCES <= 1e-4)
# ------------------------------------------------------------------------------
calc_gini <- function(v, w) {
  ok <- is.finite(v) & is.finite(w) & (w > 0)
  v <- v[ok]; w <- w[ok]; ord <- order(v); v <- v[ord]; w <- w[ord]
  cw <- c(0, cumsum(w) / sum(w)); cv <- c(0, cumsum(v * w) / sum(v * w))
  1 - 2 * sum(diff(cw) * (cv[-1] + cv[-length(cv)]) / 2)
}
calc_ci <- function(y, rvar, w) {
  ok <- is.finite(y) & is.finite(rvar) & is.finite(w) & (w > 0)
  y <- y[ok]; rvar <- rvar[ok]; w <- w[ok]; ord <- order(rvar); y <- y[ord]; w <- w[ord]
  wn <- w / sum(w); R <- cumsum(wn) - 0.5 * wn; mu <- sum(wn * y)
  2 * sum(wn * (y - mu) * (R - 0.5)) / mu
}

checks <- list()
add_check <- function(name, py_val, r_val, tol = 1e-4) {
  diff_v <- abs(as.numeric(py_val) - as.numeric(r_val))
  ok <- is.finite(diff_v) && (diff_v <= tol)
  checks[[length(checks) + 1]] <<- list(
    metric = name, python = as.numeric(py_val), r = as.numeric(r_val),
    abs_diff = diff_v, tol = tol, status = ifelse(ok, "PASS", "FAIL")
  )
}

# 1. NCT-Clustered Per-Trial Calibration Parity (exact unrounded precision!)
r_sh_sw <- mean(df_tm$mae_share_sw_pp)
r_sh_eq <- mean(df_tm$mae_share_eq_pp)
r_sh_red <- 100 * (r_sh_eq - r_sh_sw) / r_sh_eq
r_pt_sw <- mean(df_tm$mae_pt_sw)
r_pt_eq <- mean(df_tm$mae_pt_eq)
r_pt_red <- 100 * (r_pt_eq - r_pt_sw) / r_pt_eq
r_med_r <- median(df_tm$within_trial_r, na.rm = TRUE)
r_med_rho <- median(df_tm$within_trial_spearman_rho, na.rm = TRUE)
add_check("cal29_per_trial_share_mae_sw_pp", py$calibration_summary$per_trial_share_mae_sw_pp_exact, r_sh_sw, 1e-4)
add_check("cal29_per_trial_share_mae_eq_pp", py$calibration_summary$per_trial_share_mae_eq_pp_exact, r_sh_eq, 1e-4)
add_check("cal29_per_trial_share_red_pct", py$calibration_summary$per_trial_share_mae_reduction_pct_exact, r_sh_red, 1e-4)
add_check("cal29_per_trial_pt_mae_sw", py$calibration_summary$per_trial_patient_mae_sw_exact, r_pt_sw, 1e-4)
add_check("cal29_per_trial_pt_mae_eq", py$calibration_summary$per_trial_patient_mae_eq_exact, r_pt_eq, 1e-4)
add_check("cal29_per_trial_pt_red_pct", py$calibration_summary$per_trial_patient_mae_reduction_pct_exact, r_pt_red, 1e-4)
add_check("cal29_median_within_trial_r", py$calibration_summary$median_within_trial_r_exact, r_med_r, 1e-4)
add_check("cal29_median_within_trial_spearman_rho", py$calibration_summary$median_within_trial_spearman_rho_exact, r_med_rho, 1e-4)

# 2. Cleaned 25-Tumor Spearman Correlations (2010-2025)
add_check("tumor_spearman_all", py$tumor_25_summary$spearman_lmic_death_vs_log2mm_all$rho, cor(df_t$lmic_death_share_pct, df_t$log2_mismatch_sites, method = "spearman"), 1e-6)
add_check("tumor_spearman_ind", py$tumor_25_summary$spearman_lmic_death_vs_log2mm_ind$rho, cor(df_t$lmic_death_share_pct, df_t$log2_mismatch_ind, method = "spearman"), 1e-6)
add_check("tumor_spearman_acad", py$tumor_25_summary$spearman_lmic_death_vs_log2mm_acad$rho, cor(df_t$lmic_death_share_pct, df_t$log2_mismatch_acad, method = "spearman"), 1e-6)

# 3. Primary Complete-Year 2010-2025 Pooled Inequality (All, Excl-China, Industry, Nonindustry, Nonind-excl-UNK, Phase 2/3-3, Strict Phase 3, Unique Trials, Enrollment, Analytic SE)
df_gdp <- df_c[is.finite(df_c$gdp_pc) & is.finite(df_c$cancer_deaths) & is.finite(df_c$pop), ]
df_gdp_nc <- df_gdp[df_gdp$iso3 != "CHN", ]
py_ext <- fromJSON(file.path(ver_dir, "py_extended_crosscheck.json"), simplifyVector = TRUE)

add_check("ineq25_all_ci", py$inequality_2010_2025$all_global$ci_mortality_weighted, calc_ci(df_gdp$sites25_per_1k_deaths, df_gdp$gdp_pc, df_gdp$cancer_deaths), 1e-6)
add_check("ineq25_all_gini", py$inequality_2010_2025$all_global$gini, calc_gini(df_gdp$sites25_per_1k_deaths, df_gdp$cancer_deaths), 1e-6)
add_check("ineq25_excl_china_ci", py$inequality_2010_2025$excl_china$ci_mortality_weighted, calc_ci(df_gdp_nc$sites25_per_1k_deaths, df_gdp_nc$gdp_pc, df_gdp_nc$cancer_deaths), 1e-6)
add_check("ineq25_ind_ci", py$inequality_2010_2025$industry_global$ci_mortality_weighted, calc_ci(df_gdp$ind25_per_1k_deaths, df_gdp$gdp_pc, df_gdp$cancer_deaths), 1e-6)
add_check("ineq25_nonind_ci", py$inequality_2010_2025$academic_global$ci_mortality_weighted, calc_ci(df_gdp$acad25_per_1k_deaths, df_gdp$gdp_pc, df_gdp$cancer_deaths), 1e-6)
add_check("ineq25_nonind_nounk_ci", py$inequality_2010_2025$academic_excl_unknown$ci_mortality_weighted, calc_ci(df_gdp$acad25_nounk_per_1k_deaths, df_gdp$gdp_pc, df_gdp$cancer_deaths), 1e-6)
add_check("ineq25_p3_ci", py$inequality_2010_2025$phase3_global$ci_mortality_weighted, calc_ci(df_gdp$p3_25_per_1k_deaths, df_gdp$gdp_pc, df_gdp$cancer_deaths), 1e-6)
add_check("ineq25_p3_strict_ci", py$inequality_2010_2025$phase3_strict_global$ci_mortality_weighted, calc_ci(df_gdp$p3s_25_per_1k_deaths, df_gdp$gdp_pc, df_gdp$cancer_deaths), 1e-6)
add_check("ineq25_unique_trials_ci", py$inequality_2010_2025$unique_trials_global$ci_mortality_weighted, calc_ci(1000 * df_gdp$trials_unique_2010_2025 / df_gdp$cancer_deaths, df_gdp$gdp_pc, df_gdp$cancer_deaths), 1e-6)
add_check("ineq25_sw_enroll_ci", py$inequality_2010_2025$sw_enroll_global$ci_mortality_weighted, calc_ci(1000 * df_gdp$sw_enroll_2010_2025 / df_gdp$cancer_deaths, df_gdp$gdp_pc, df_gdp$cancer_deaths), 1e-6)

# 2010-2026 sensitivity parity
add_check("ineq26_sens_all_ci", py$inequality_pooled$all_global$ci_mortality_weighted, calc_ci(df_gdp$sites_per_1k_deaths, df_gdp$gdp_pc, df_gdp$cancer_deaths), 1e-6)

# 4. Complete-Year 2010-2025 Trend Regressions (HC3 exact t(df=14) & Newey-West HAC lags 1-2) + China LOO
df_ann25 <- df_ann[df_ann$year <= 2025, ]
df_ann25$t_yr <- df_ann25$year - 2010
m25_all <- lm(ci_all ~ t_yr, data = df_ann25)
ct25_all <- coeftest(m25_all, vcov = vcovHC(m25_all, type = "HC3"))
ct25_all_hac1 <- coeftest(m25_all, vcov = NeweyWest(m25_all, lag = 1, prewhite = FALSE, adjust = TRUE))
ct25_all_hac2 <- coeftest(m25_all, vcov = NeweyWest(m25_all, lag = 2, prewhite = FALSE, adjust = TRUE))
m25_nc <- lm(ci_excl_china ~ t_yr, data = df_ann25)
ct25_nc <- coeftest(m25_nc, vcov = vcovHC(m25_nc, type = "HC3"))
ct25_nc_hac1 <- coeftest(m25_nc, vcov = NeweyWest(m25_nc, lag = 1, prewhite = FALSE, adjust = TRUE))
ct25_nc_hac2 <- coeftest(m25_nc, vcov = NeweyWest(m25_nc, lag = 2, prewhite = FALSE, adjust = TRUE))
add_check("trend25_ci_all_slope", py$annual_trends_2010_2025$ci_all$slope_per_yr, ct25_all["t_yr", "Estimate"], 1e-6)
add_check("trend25_ci_all_se_hc3", py$annual_trends_2010_2025$ci_all$slope_se, ct25_all["t_yr", "Std. Error"], 1e-6)
add_check("trend25_ci_all_p_t14", py$annual_trends_2010_2025$ci_all$slope_p, ct25_all["t_yr", "Pr(>|t|)"], 1e-6)
add_check("trend25_ci_all_se_hac1", py$annual_trends_2010_2025$ci_all$slope_se_hac1, ct25_all_hac1["t_yr", "Std. Error"], 1e-5)
add_check("trend25_ci_all_se_hac2", py$annual_trends_2010_2025$ci_all$slope_se_hac2, ct25_all_hac2["t_yr", "Std. Error"], 1e-5)
add_check("trend25_ci_excl_china_slope", py$annual_trends_2010_2025$ci_excl_china$slope_per_yr, ct25_nc["t_yr", "Estimate"], 1e-6)
add_check("trend25_ci_excl_china_se_hc3", py$annual_trends_2010_2025$ci_excl_china$slope_se, ct25_nc["t_yr", "Std. Error"], 1e-6)
add_check("trend25_ci_excl_china_se_hac1", py$annual_trends_2010_2025$ci_excl_china$slope_se_hac1, ct25_nc_hac1["t_yr", "Std. Error"], 1e-5)
add_check("trend25_ci_excl_china_se_hac2", py$annual_trends_2010_2025$ci_excl_china$slope_se_hac2, ct25_nc_hac2["t_yr", "Std. Error"], 1e-5)
r_chn_att <- 100 * (1 - abs(ct25_nc["t_yr", "Estimate"]) / abs(ct25_all["t_yr", "Estimate"]))
add_check("loo25_china_attenuation_pct", py_ext$loo25_china_attenuation_pct_exact, r_chn_att, 1e-4)

# 5. Primary 2010-2025 Radiotherapy Hurdle (All & Strict Phase 3) + 2010-2025 Oaxaca-Blinder + 2010-2025 Multiverse
has_mv <- df_reg$dirac_mv_units > 0
f_p3 <- fisher.test(matrix(c(sum(!has_mv & df_reg$sites_p3_2010_2025 > 0), sum(!has_mv & df_reg$sites_p3_2010_2025 == 0),
                             sum(has_mv & df_reg$sites_p3_2010_2025 > 0), sum(has_mv & df_reg$sites_p3_2010_2025 == 0)), nrow = 2, byrow = TRUE))
f_p3s <- fisher.test(matrix(c(sum(!has_mv & df_reg$sites_p3_strict_2010_2025 > 0), sum(!has_mv & df_reg$sites_p3_strict_2010_2025 == 0),
                              sum(has_mv & df_reg$sites_p3_strict_2010_2025 > 0), sum(has_mv & df_reg$sites_p3_strict_2010_2025 == 0)), nrow = 2, byrow = TRUE))
add_check("hurdle25_p3_fisher_log10p", log10(py$radiotherapy_prerequisite_hurdle$phase3_sites$fisher_p), log10(f_p3$p.value), 1e-5)
add_check("hurdle25_p3_strict_fisher_log10p", log10(py$radiotherapy_prerequisite_hurdle$phase3_strict_sites$fisher_p), log10(f_p3s$p.value), 1e-5)

run_ob_r <- function(df_in, ycol) {
  sh <- df_in[df_in$is_hic == 1, ]; sl <- df_in[df_in$is_hic == 0, ]
  mp <- lm(as.formula(paste0(ycol, " ~ log1p_mv_1k + log1p_phys + uhc_index + log_che + is_hic")), data = df_in)
  b <- coef(mp)
  dx <- colMeans(sh[, c("log1p_mv_1k", "log1p_phys", "uhc_index", "log_che")]) - colMeans(sl[, c("log1p_mv_1k", "log1p_phys", "uhc_index", "log_che")])
  gap <- mean(sh[[ycol]]) - mean(sl[[ycol]])
  infra <- sum(dx[1:3] * b[c("log1p_mv_1k", "log1p_phys", "uhc_index")]); econ <- dx[4] * b["log_che"]
  list(gap = gap, pct_infra = 100 * infra / gap, pct_econ = 100 * econ / gap, pct_unexpl = 100 * (gap - infra - econ) / gap)
}
ob_all_r <- run_ob_r(df_reg, "log1p_sites25_1k")
ob_p3_r <- run_ob_r(df_reg, "log1p_p3_25_1k")
add_check("ob25_all_pct_market", py$oaxaca_blinder$all_sites$pct_expl_econ, ob_all_r$pct_econ, 1e-5)
add_check("ob25_p3_pct_unexpl", py$oaxaca_blinder$phase3_sites$pct_unexplained, ob_p3_r$pct_unexpl, 1e-5)
add_check("multiverse25_ci_min", py$multiverse_20$ci_min, min(df_mv$ci), 1e-6)
add_check("multiverse25_ci_max", py$multiverse_20$ci_max, max(df_mv$ci), 1e-6)

# 6. Independent Python statsmodels Poisson GLM vs R fixest::fepois PPML (all full-precision, tol <= 1e-4!)
add_check("ppml_all_che_irr", py_ext$ppml_statsmodels$all_sites$log_che_z$irr, ppml_res$all_sites$coefs$log_che_z$irr, 1e-4)
add_check("ppml_all_che_se", py_ext$ppml_statsmodels$all_sites$log_che_z$se_cluster_iso3, ppml_res$all_sites$coefs$log_che_z$se_cluster_iso3, 1e-4)
add_check("ppml_all_mv_irr", py_ext$ppml_statsmodels$all_sites$log1p_mv_1k_z$irr, ppml_res$all_sites$coefs$log1p_mv_1k_z$irr, 1e-4)
add_check("ppml_all_mv_se", py_ext$ppml_statsmodels$all_sites$log1p_mv_1k_z$se_cluster_iso3, ppml_res$all_sites$coefs$log1p_mv_1k_z$se_cluster_iso3, 1e-4)
add_check("ppml_ind_che_irr", py_ext$ppml_statsmodels$industry_sites$log_che_z$irr, ppml_res$industry_sites$coefs$log_che_z$irr, 1e-4)
add_check("ppml_ind_mv_irr", py_ext$ppml_statsmodels$industry_sites$log1p_mv_1k_z$irr, ppml_res$industry_sites$coefs$log1p_mv_1k_z$irr, 1e-4)
add_check("ppml_p3_che_irr", py_ext$ppml_statsmodels$phase3_sites$log_che_z$irr, ppml_res$phase3_sites$coefs$log_che_z$irr, 1e-4)
add_check("ppml_p3_mv_irr", py_ext$ppml_statsmodels$phase3_sites$log1p_mv_1k_z$irr, ppml_res$phase3_sites$coefs$log1p_mv_1k_z$irr, 1e-4)
add_check("ppml_p3_strict_che_irr", py_ext$ppml_statsmodels$phase3_strict_sites$log_che_z$irr, ppml_res$phase3_strict_sites$coefs$log_che_z$irr, 1e-4)
add_check("ppml_p3_strict_mv_irr", py_ext$ppml_statsmodels$phase3_strict_sites$log1p_mv_1k_z$irr, ppml_res$phase3_strict_sites$coefs$log1p_mv_1k_z$irr, 1e-4)
add_check("ppml_nonind_che_irr", py_ext$ppml_statsmodels$academic_sites$log_che_z$irr, ppml_res$academic_sites$coefs$log_che_z$irr, 1e-4)
add_check("ppml_nonind_mv_irr", py_ext$ppml_statsmodels$academic_sites$log1p_mv_1k_z$irr, ppml_res$academic_sites$coefs$log1p_mv_1k_z$irr, 1e-4)
add_check("ppml_nonind_nounk_mv_irr", py_ext$ppml_statsmodels$academic_nounk_sites$log1p_mv_1k_z$irr, ppml_res$academic_nounk_sites$coefs$log1p_mv_1k_z$irr, 1e-4)
add_check("ppml_mv_pop_sens_mv_irr", py_ext$ppml_statsmodels$mv_per_m_pop_sens$log1p_mv_per_m_pop_z$irr, ppml_res$mv_per_m_pop_sens$coefs$log1p_mv_per_m_pop_z$irr, 1e-4)
add_check("ppml_who_fe_sens_mv_irr", py_ext$ppml_statsmodels$who_region_fe_sens$log1p_mv_1k_z$irr, ppml_res$who_region_fe_sens$coefs$log1p_mv_1k_z$irr, 1e-4)
add_check("ppml_lag2015_che_irr", py_ext$ppml_statsmodels$lagged_che2015_2016_2025_sens$log_che_2015_z$irr, ppml_res$lagged_che2015_2016_2025_sens$coefs$log_che_2015_z$irr, 1e-4)

n_tot <- length(checks)
n_pass <- sum(vapply(checks, function(x) x$status == "PASS", logical(1)))
max_diff <- max(vapply(checks, function(x) x$abs_diff, numeric(1)))
cat(sprintf("R 4.5.3 + fixest %s DONE | PPML All: CHE IRR=%.3f (P=%.2e), MV IRR=%.3f (P=%.2e), pr2=%.3f, wpr2=%.3f | MV/M pop IRR=%.3f (P=%.2e) | WHO FE MV IRR=%.3f | Lag2015 CHE IRR=%.3f | Parity %d/%d PASS (max=%.2e)\n",
  as.character(packageVersion("fixest")),
  ppml_res$all_sites$coefs$log_che_z$irr, ppml_res$all_sites$coefs$log_che_z$p,
  ppml_res$all_sites$coefs$log1p_mv_1k_z$irr, ppml_res$all_sites$coefs$log1p_mv_1k_z$p,
  ppml_res$all_sites$pseudo_r2, ppml_res$all_sites$within_pseudo_r2,
  ppml_res$mv_per_m_pop_sens$coefs$log1p_mv_per_m_pop_z$irr, ppml_res$mv_per_m_pop_sens$coefs$log1p_mv_per_m_pop_z$p,
  ppml_res$who_region_fe_sens$coefs$log1p_mv_1k_z$irr,
  ppml_res$lagged_che2015_2016_2025_sens$coefs$log_che_2015_z$irr,
  n_pass, n_tot, max_diff))

out_res <- list(
  r_version = R.version.string,
  fixest_version = as.character(packageVersion("fixest")),
  ppml_fixest = ppml_res,
  total_checks = n_tot,
  passed = n_pass,
  failed = n_tot - n_pass,
  max_abs_diff = max_diff,
  checks = checks
)
write_json(out_res, file.path(ver_dir, "r_crosscheck_results.json"), auto_unbox = TRUE, pretty = TRUE)
capture.output(sessionInfo(), file = file.path(base_dir, "environment", "r_session_info.txt"))
if (n_pass != n_tot) {
  for (ch in checks) {
    if (ch$status != "PASS") {
      cat(sprintf("  [FAIL] %s: py=%.6f r=%.6f diff=%.2e (tol=%.2e)\n", ch$metric, ch$python, ch$r, ch$abs_diff, ch$tol))
    }
  }
  quit(status = 1)
}
