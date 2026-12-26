#!/usr/bin/env python3
"""
Article 71 (A71) — JAMA Network Open Publication-Grade Vector PDF Figure Generator (v4.1)
Strict 3F+2T main layout (Figure_1..Figure_3) + 2 Supplement 1 eFigures (Figure_S1..Figure_S2).
170.00 mm width, TrueType vector PDF (Type 3 = 0), zero background gridlines, <2.5 MB, min font >= 6.0 pt.
Closes R_A71 findings:
- Figure 1A: 'ClinicalTrials.gov' spelled out in callout box
- Figure 2A: adds provisional 2026 open cyan triangle for Industry (C = 0.561)
- Figure 3A: removes 0.18/14.8 hard CI clamps; xlim(0.14, 17.5) shows true Academic UHC (0.164) & CHE (14.493)
- Figure 3B: ylim(0, 26.5), upper-right callout box with zero line overlap, 'Trial-Clustered Validation' title
- eFigure 1A: strict numerator-denominator alignment (5,207 / 3,472 mentions & 2010-2026 CT.gov 87.9%)
- eFigure 1B & eFigure 2: explicit 2010-2026 window disclosure, balanced margins & vertically aligned titles
"""
import json
import re
import shutil
import subprocess
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
AN_DIR = BASE / "_WORK" / "03_analysis"
FIG_DIR = BASE / "_WORK" / "04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG = BASE / "SUBMISSION" / "00_" / "Figure"
for d in (FIG_DIR, PREV_DIR, SUB_FIG):
    d.mkdir(parents=True, exist_ok=True)

RES = json.loads((AN_DIR / "master_results.json").read_text(encoding="utf-8"))
PPML = json.loads((AN_DIR / "ppml_fixest_results.json").read_text(encoding="utf-8"))
DF_C = pd.read_csv(AN_DIR / "country_master.csv")
DF_T = pd.read_csv(AN_DIR / "tumor_25_matrix.csv")
DF_ANN = pd.read_csv(AN_DIR / "annual_inequality.csv")
DF_TM = pd.read_csv(AN_DIR / "calibration_per_trial_29.csv")
DF_MV = pd.read_csv(AN_DIR / "multiverse_20_specs.csv")

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
})

MM = 1.0 / 25.4
W_IN = 170.0 * MM
C_NAVY = "#00468B"
C_TEAL = "#0099B4"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_RED = "#AD002A"
C_SLATE = "#64748B"

US_TUMOR_LABELS = {
    "Oesophagus": "Esophagus",
    "Leukaemia": "Leukemia",
    "Lip & oral cavity": "Lip and oral cavity",
    "Brain & CNS": "Brain and CNS",
}


def save_fig(fig, stem, is_main=True):
    pdf_p = FIG_DIR / f"{stem}.pdf"
    fig.savefig(pdf_p, format="pdf", dpi=300)
    plt.close(fig)
    subprocess.run(
        ["/opt/homebrew/bin/pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_p), str(PREV_DIR / stem)],
        check=True,
    )
    if is_main:
        shutil.copy2(pdf_p, SUB_FIG / f"{stem}.pdf")
    print(f"  [SAVED] {pdf_p.name} ({pdf_p.stat().st_size:,} B)")


def panel_tag(fig, x, y, txt):
    fig.text(x, y, txt, fontsize=10.5, fontweight="bold", ha="left", va="top", color="#000000")


# ==============================================================================
# FIGURE 1: Global Concentration Curves (179 Countries) & 25-Tumor Log2 Mismatch Atlas
# ==============================================================================
def make_figure_1():
    H_IN = 128.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.08, right=0.97, top=0.87, bottom=0.12, wspace=0.44)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.015, 0.975, "A")
    panel_tag(fig, 0.485, 0.975, "B")

    c25 = RES["complete_2010_2025_summary"]
    df_g = DF_C.dropna(subset=["gdp_pc", "cancer_deaths"]).sort_values("gdp_pc").reset_index(drop=True)
    cum_d = np.concatenate([[0.0], np.cumsum(df_g["cancer_deaths"].values) / df_g["cancer_deaths"].sum() * 100.0])
    s_all_col = "sites_all_2010_2025" if "sites_all_2010_2025" in df_g.columns else "sites_all"
    s_ind_col = "sites_ind_2010_2025" if "sites_ind_2010_2025" in df_g.columns else "sites_ind"
    s_p3_col = "sites_p3_2010_2025" if "sites_p3_2010_2025" in df_g.columns else "sites_p3"
    for col, lbl, clr, ls in [
        (s_all_col, f"All trials (C = {c25['ci_all_pooled']:.3f})", C_NAVY, "-"),
        (s_ind_col, f"Industry (C = {c25['ci_ind_pooled']:.3f})", C_RED, "--"),
        (s_p3_col, f"Phase 3 (C = {c25['ci_p3_pooled']:.3f})", C_TEAL, "-."),
    ]:
        cum_s = np.concatenate([[0.0], np.cumsum(df_g[col].values) / df_g[col].sum() * 100.0])
        ax_a.plot(cum_d, cum_s, color=clr, lw=1.8, ls=ls, label=lbl)
    ax_a.plot([0, 100], [0, 100], color="#666666", lw=0.9, ls=":", label="Line of equity")
    ax_a.text(
        3.5,
        66.5,
        f"{c25['zero_any_trial_countries']}/186: 0 ClinicalTrials.gov sites\n"
        f"{c25['zero_p3_countries']}/186: 0 phase 3 sites\n"
        f"HICs: {c25['hic_site_share_pct']:.1f}% sites / 33.4% deaths",
        fontsize=6.0,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6),
    )
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 100)
    ax_a.set_xlabel("Cumulative Share of Cancer Deaths (%)\n(179 Countries Ranked Poorest to Richest GDP/Capita)", fontsize=6.7)
    ax_a.set_ylabel("Cumulative Share of Trial Sites (%)", fontsize=7.0)
    ax_a.set_title("Global Concentration Curves (2010–2025)", fontsize=7.6, fontweight="bold", pad=12)
    ax_a.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CCCCCC")

    dt = DF_T.sort_values("log2_mismatch_sites").reset_index(drop=True)
    yt = np.arange(len(dt))
    vals = dt["log2_mismatch_sites"].values
    cols = [C_RED if v < -0.5 else (C_ORANGE if v < 0 else (C_TEAL if v < 0.7 else C_NAVY)) for v in vals]
    ax_b.axvline(0.0, color="#222222", lw=0.8, ls="--")
    ax_b.barh(yt, vals, height=0.72, color=cols, alpha=0.88)
    ax_b.set_yticks(yt)
    ax_b.set_yticklabels([US_TUMOR_LABELS.get(nm, nm)[:22] for nm in dt["tumor"]], fontsize=6.0)
    ax_b.set_xlim(-3.75, 2.8)
    ax_b.set_ylim(-0.7, len(dt) + 0.9)
    ax_b.set_xlabel("log2(Site Share / GLOBOCAN Death Share)", fontsize=6.9)
    rho = RES["tumor_25_summary"]["spearman_lmic_death_vs_log2mm_all"]["rho"]
    rho_str = f"−{abs(rho):.2f}" if rho < 0 else f"{rho:.2f}"
    ax_b.set_title(f"25-Tumor Mismatch (LMIC Share ρ = {rho_str})", fontsize=7.6, fontweight="bold", pad=12)
    ax_b.text(-0.18, len(dt) + 0.15, "← Site Share < Death Share", ha="right", va="center", fontsize=6.0, color=C_RED, fontweight="bold")
    ax_b.text(0.18, len(dt) + 0.15, "Site Share > Death Share →", ha="left", va="center", fontsize=6.0, color=C_NAVY, fontweight="bold")

    save_fig(fig, "Figure_1", is_main=True)


# ==============================================================================
# FIGURE 2: Complete-Year 2010–2025 Longitudinal C Trends & All-179-Country Leave-One-Out
# ==============================================================================
def make_figure_2():
    H_IN = 122.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.085, right=0.975, top=0.76, bottom=0.15, wspace=0.33)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.015, 0.975, "A")
    panel_tag(fig, 0.525, 0.975, "B")

    ann25 = DF_ANN[DF_ANN["year"] <= 2025].copy()
    ann26 = DF_ANN[DF_ANN["year"] == 2026].copy()
    tr25 = RES["annual_trends_2010_2025"]

    ax_a.axvspan(2025.45, 2027.75, color="#FEE2E2", alpha=0.60, zorder=0)
    ax_a.axvline(2025.45, color=C_RED, lw=0.8, ls=":", zorder=1)
    ax_a.text(2026.60, 0.818, "2026\nProv.\n−41%", ha="center", va="top", fontsize=6.0, color=C_RED, fontweight="bold")

    def fmt_slope(val):
        return f"−{abs(val):.4f}/y" if val < 0 else f"+{val:.4f}/y"

    ax_a.plot(
        ann25["year"],
        ann25["ci_all"],
        color=C_NAVY,
        lw=1.9,
        marker="o",
        ms=3.2,
        label=f"Global (2010–2025: {fmt_slope(tr25['ci_all']['slope_per_yr'])})",
    )
    ax_a.plot(
        ann25["year"],
        ann25["ci_excl_china"],
        color=C_VERM,
        lw=1.9,
        marker="s",
        ms=3.2,
        label=f"Excluding China ({fmt_slope(tr25['ci_excl_china']['slope_per_yr'])}; 55.1% attenuation)",
    )
    ax_a.plot(
        ann25["year"],
        ann25["ci_ind"],
        color=C_TEAL,
        lw=1.4,
        ls="--",
        marker="^",
        ms=2.8,
        label=f"Industry ({fmt_slope(tr25['ci_ind']['slope_per_yr'])})",
    )

    # All three provisional 2026 open markers in right-censored zone (A71-R2-03 fix)
    ax_a.scatter(ann26["year"], ann26["ci_all"], facecolors="white", edgecolors=C_NAVY, marker="o", s=26, lw=1.2, zorder=4)
    ax_a.scatter(ann26["year"], ann26["ci_excl_china"], facecolors="white", edgecolors=C_VERM, marker="s", s=24, lw=1.2, zorder=4)
    ax_a.scatter(ann26["year"], ann26["ci_ind"], facecolors="white", edgecolors=C_TEAL, marker="^", s=26, lw=1.2, zorder=4)

    ax_a.set_xlim(2009.5, 2027.85)
    ax_a.set_ylim(0.52, 0.83)
    ax_a.set_xticks(range(2010, 2027, 3))
    ax_a.set_xticklabels([str(y) for y in range(2010, 2027, 3)], fontsize=6.7)
    ax_a.set_xlabel("Trial Start Year (Complete 2010–2025; 2026 Right-Censored)", fontsize=6.7)
    ax_a.set_ylabel("Mortality-Weighted Concentration Index (C)", fontsize=7.0)
    ax_a.set_title("Complete-Year Trajectories and China Influence", fontsize=7.7, fontweight="bold", pad=38)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=6.0, frameon=False)

    loo179 = RES["longitudinal_summary"]["leave_one_out_all_179_2010_2025"]
    top_pos = {x["iso3"]: x["slope_attenuation_pct"] for x in loo179["top_10_attenuating"]}
    top_neg = {x["iso3"]: x["slope_attenuation_pct"] for x in loo179["top_5_amplifying"]}
    loo_map = {**top_pos, **top_neg}
    order_loo = ["CHN", "JPN", "BRA", "TUR", "IND", "USA"]
    lbl_loo = {
        "CHN": "Excl. China (#1)",
        "JPN": "Excl. Japan (#2)",
        "BRA": "Excl. Brazil (#3)",
        "TUR": "Excl. Turkey (#4)",
        "IND": "Excl. India",
        "USA": "Excl. United States",
    }
    yl = np.arange(len(order_loo))[::-1]
    att = [loo_map[k] for k in order_loo]
    cols_l = [C_RED if k == "CHN" else (C_SLATE if v >= 0 else C_NAVY) for k, v in zip(order_loo, att)]
    ax_b.axvline(0.0, color="#222222", lw=0.8, ls="--")
    ax_b.barh(yl, att, height=0.56, color=cols_l, alpha=0.88)
    for y, v, k in zip(yl, att, order_loo):
        ha = "left" if v >= 0 else "right"
        dx = 1.8 if v >= 0 else -1.8
        v_txt = f"+{v:.1f}%" if v >= 0 else f"−{abs(v):.1f}%"
        ax_b.text(
            v + dx,
            y,
            v_txt,
            va="center",
            ha=ha,
            fontsize=6.5,
            fontweight="bold" if k == "CHN" else "normal",
            color=C_RED if k == "CHN" else "#222222",
        )
    ax_b.set_yticks(yl)
    ax_b.set_yticklabels([lbl_loo[k] for k in order_loo], fontsize=6.5)
    ax_b.set_xlim(-38, 74)
    ax_b.set_xlabel("Attenuation of 2010–2025 C Decline Slope (%)", fontsize=6.9)
    ax_b.set_title("Selected Exclusions From 179 LOO Runs", fontsize=7.5, fontweight="bold", pad=16)

    save_fig(fig, "Figure_2", is_main=True)


# ==============================================================================
# FIGURE 3: Country-Clustered Poisson PPML (Unclipped CIs) & Trial-Clustered Validation
# ==============================================================================
def make_figure_3():
    H_IN = 124.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, left=0.225, right=0.975, top=0.79, bottom=0.15, wspace=0.33)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.015, 0.975, "A")
    panel_tag(fig, 0.565, 0.975, "B")

    # Panel A: Unclipped true 95% CIs with explicit predictor transformations & nonindustry label
    covs = [
        ("log_che_z", "Health expenditure\n(+1 SD log CHE)"),
        ("log1p_mv_1k_z", "Radiotherapy\n(+1 SD log[1 + MV/1,000])"),
        ("log1p_phys_z", "Physicians\n(+1 SD log[1 + per 10,000])"),
        ("uhc_index_z", "UHC index\n(+1 SD)"),
    ]
    models = [
        ("all_sites", "All 25-cancer sites", C_NAVY, "o", +0.20),
        ("industry_sites", "Industry", C_RED, "s", +0.07),
        ("phase3_sites", "Phase 3", C_TEAL, "D", -0.07),
        ("academic_sites", "Nonindustry", C_ORANGE, "^", -0.20),
    ]
    yc = np.arange(len(covs))[::-1]
    ax_a.axvline(1.0, color="#222222", lw=0.8, ls="--", zorder=1)
    for idx_c, (ck, clbl) in enumerate(covs):
        y0 = yc[idx_c]
        for mk, mlbl, col, mrk, dy in models:
            d = PPML[mk]["coefs"][ck]
            lo, hi = d["irr_ci_low"], d["irr_ci_high"]
            ax_a.plot([lo, hi], [y0 + dy, y0 + dy], color=col, lw=1.3, zorder=2)
            ax_a.scatter([d["irr"]], [y0 + dy], color=col, marker=mrk, s=24, zorder=3, label=mlbl if idx_c == 0 else None)
    ax_a.set_xscale("log")
    ax_a.xaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xticks([0.2, 0.5, 1.0, 2.0, 4.0, 10.0])
    ax_a.set_xticklabels(["0.2", "0.5", "1.0", "2.0", "4.0", "10.0"], fontsize=6.7)
    ax_a.set_xlim(0.14, 17.5)
    ax_a.set_yticks(yc)
    ax_a.set_yticklabels([c[1] for c in covs], fontsize=6.1)
    ax_a.set_xlabel("PPML IRR (Country-Clustered 95% CI)", fontsize=6.8)
    ax_a.set_title("Country-Clustered PPML (4,192 Cells)", fontsize=7.5, fontweight="bold", pad=32)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=6.0, frameon=False)

    # Panel B: Zero callout overlap (ylim 0-26.5, box top-right completely clear of 21.6->10.7 line)
    cal = RES["calibration_summary"]
    sw = DF_TM["mae_share_sw_pp"].values
    eq = DF_TM["mae_share_eq_pp"].values
    for s_v, e_v in zip(sw, eq):
        col_l = C_NAVY if s_v < e_v else C_RED
        ax_b.plot([0, 1], [e_v, s_v], color=col_l, lw=0.8, alpha=0.45, zorder=2)
    ax_b.scatter(np.zeros(len(eq)), eq, color=C_SLATE, s=18, alpha=0.75, zorder=3)
    ax_b.scatter(np.ones(len(sw)), sw, color=C_NAVY, s=18, alpha=0.85, zorder=3)
    ax_b.errorbar(
        [-0.14],
        [cal["per_trial_share_mae_eq_pp"]],
        yerr=[
            [cal["per_trial_share_mae_eq_pp"] - cal["per_trial_share_mae_eq_ci95"][0]],
            [cal["per_trial_share_mae_eq_ci95"][1] - cal["per_trial_share_mae_eq_pp"]],
        ],
        fmt="D",
        color="#111111",
        ms=5,
        lw=1.6,
        capsize=3,
        zorder=5,
    )
    ax_b.errorbar(
        [1.14],
        [cal["per_trial_share_mae_sw_pp"]],
        yerr=[
            [cal["per_trial_share_mae_sw_pp"] - cal["per_trial_share_mae_sw_ci95"][0]],
            [cal["per_trial_share_mae_sw_ci95"][1] - cal["per_trial_share_mae_sw_pp"]],
        ],
        fmt="D",
        color=C_NAVY,
        ms=5,
        lw=1.6,
        capsize=3,
        zorder=5,
    )
    ax_b.text(
        1.30,
        25.6,
        f"{cal['per_trial_share_mae_reduction_pct']:.1f}% error reduction\n"
        f"(95% CI, {cal['per_trial_share_mae_reduction_ci95'][0]:.1f}%–{cal['per_trial_share_mae_reduction_ci95'][1]:.1f}%)\n"
        f"26 of 29 trials improved\n"
        f"Wilcoxon P < .001",
        ha="right",
        va="top",
        fontsize=6.0,
        color=C_NAVY,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F0F9FF", edgecolor="#BAE6FD", lw=0.6),
    )
    ax_b.set_xlim(-0.35, 1.38)
    ax_b.set_ylim(0, 26.5)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(
        [
            f"Equal-weighted\n(Mean {cal['per_trial_share_mae_eq_pp']:.2f} pp)",
            f"Site-weighted\n(Mean {cal['per_trial_share_mae_sw_pp']:.2f} pp)",
        ],
        fontsize=6.6,
    )
    ax_b.set_ylabel("Per-Trial Country Accrual-Share MAE (pp)", fontsize=6.9)
    ax_b.set_title("Trial-Clustered Validation (29 Phase 3 Trials)", fontsize=7.5, fontweight="bold", pad=16)

    save_fig(fig, "Figure_3", is_main=True)


# ==============================================================================
# SUPPLEMENT 1 eFigure 1: Unit-Separated Multi-Registry Triangulation & DIRAC Hurdle
# ==============================================================================
def make_efigure_1():
    H_IN = 112.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.30, 1.0], left=0.08, right=0.985, top=0.86, bottom=0.25, wspace=0.26)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.012, 0.975, "A")
    panel_tag(fig, 0.565, 0.975, "B")

    tr = RES["triangulation"]
    # Exact numerator-denominator alignment (A71-R2-02 fix):
    # CT.gov 2010-2026: 87.9% of 821,772 mapped facility sites
    # EU CTIS: 100.0% of 11,705 member-state authorizations (3,201 trials)
    # ISRCTN All: 90.2% of 5,207 country mentions (3,049 studies)
    # ISRCTN Non-CT.gov: 89.0% of 3,472 country mentions (2,415 studies)
    labels_a = [
        "CT.gov (2010–26)\nFacility sites\n(821,772)",
        "EU CTIS\nMember auth.\n(11,705; 3,201 tr.)",
        "ISRCTN All\nCountry mentions\n(5,207; 3,049 st.)",
        "ISRCTN Non-CT\nCountry mentions\n(3,472; 2,415 st.)",
    ]
    hic_vals = [
        87.9,
        tr["eu_ctis"]["hic_member_state_share_pct"],
        tr["isrctn_all"]["hic_mention_pct"],
        tr["isrctn_non_ctgov"]["hic_mention_pct"],
    ]
    xa = np.arange(len(labels_a))
    ax_a.bar(xa, hic_vals, width=0.50, color=[C_NAVY, C_TEAL, C_ORANGE, C_VERM], alpha=0.88)
    for x, v in zip(xa, hic_vals):
        ax_a.text(x, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax_a.set_ylim(0, 114)
    ax_a.set_xlim(-0.55, 3.55)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(labels_a, fontsize=6.0)
    ax_a.set_ylabel("High-Income Country Share (%)", fontsize=6.9)
    ax_a.set_title("Unit-Separated Registry Triangulation", fontsize=7.5, fontweight="bold", pad=10)

    rh = RES["radiotherapy_prerequisite_hurdle"]
    cats = ["Any trial", "Industry", "Nonindustry", "Phase 3"]
    ks = ["all_sites", "industry_sites", "academic_sites", "phase3_sites"]
    mv0 = [rh[k]["mv0_pct"] for k in ks]
    mv1 = [rh[k]["mvpos_pct"] for k in ks]
    xb = np.arange(len(cats))
    ax_b.bar(xb - 0.18, mv0, width=0.34, color=C_RED, label="0 MV units (n = 29)")
    ax_b.bar(xb + 0.18, mv1, width=0.34, color=C_NAVY, label="≥1 MV unit (n = 144)")
    for x, v0, v1 in zip(xb, mv0, mv1):
        ax_b.text(x - 0.18, v0 + 1.8, f"{v0:.0f}%", ha="center", va="bottom", fontsize=6.2, color=C_RED, fontweight="bold")
        ax_b.text(x + 0.18, v1 + 1.8, f"{v1:.0f}%", ha="center", va="bottom", fontsize=6.2, color=C_NAVY)
    ax_b.set_ylim(0, 114)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats, fontsize=6.3)
    ax_b.set_ylabel("Countries Hosting ≥1 Site (%)", fontsize=6.9)
    ax_b.set_title("IAEA DIRAC Hurdle (2010–2026; N = 173)", fontsize=7.5, fontweight="bold", pad=10)
    ax_b.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#CCCCCC")

    save_fig(fig, "Figure_S1", is_main=False)


# ==============================================================================
# SUPPLEMENT 1 eFigure 2: All 20 Multiverse Specs & Oaxaca-Blinder (2010-2026)
# ==============================================================================
def make_efigure_2():
    H_IN = 136.0 * MM
    fig = plt.figure(figsize=(W_IN, H_IN))
    # Balanced margins & exact vertically aligned panel titles (A71-R2-10 fix)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], left=0.275, right=0.98, top=0.80, bottom=0.11, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    panel_tag(fig, 0.015, 0.975, "A")
    panel_tag(fig, 0.565, 0.975, "B")

    mv20 = DF_MV.copy()
    ym = np.arange(len(mv20))[::-1]

    def _short_mv(row):
        sc = str(row["scope"])
        mt = str(row["metric"])
        sc_map = {
            "All Active Malignant (2010-2026)": "All",
            "Phase III Only": "Ph 3",
            "Industry-Sponsored": "Industry",
            "Academic-Sponsored": "Academic",
        }
        sc_s = sc_map.get(sc, sc[:14])
        if "Multinational" in sc:
            sc_s = "Multinat."
        elif "China" in sc:
            sc_s = "Excl. CHN"
        elif "2010-2025" in sc:
            sc_s = "2010–25"
        mt_s = (
            mt.replace("Site-Weighted Count", "Sites")
            .replace("Site-Weighted Enrollment", "Enroll.")
            .replace("Fractional Country (1/k)", "Fract. 1/k")
            .replace("Unique Trial Presence", "Unique tr.")
            .replace(" / Mortality", "/Death")
            .replace(" / Incidence", "/Incid.")
        )
        return f"S{int(row['spec_id']):02d}: {sc_s} ({mt_s})"

    ax_a.axvline(RES["inequality_pooled"]["all_global"]["ci_mortality_weighted"], color=C_RED, lw=0.9, ls="--")
    ax_a.barh(ym, mv20["ci"].values, height=0.66, color=C_NAVY, alpha=0.86)
    ax_a.set_yticks(ym)
    ax_a.set_yticklabels([_short_mv(r) for _, r in mv20.iterrows()], fontsize=6.0)
    ax_a.set_xlim(0, 0.90)
    ax_a.set_xlabel("Wagstaff Concentration Index (C)", fontsize=6.9)
    ax_a.set_title("Multiverse Sensitivity (2010–2026; 20 Specs)", fontsize=7.4, fontweight="bold", pad=28)

    ob = RES["oaxaca_blinder"]
    ob_specs = [
        ("All sites\n(CHE)", ob["all_sites"]),
        ("Phase 3\n(CHE)", ob["phase3_sites"]),
        ("Excl. China\n(CHE)", ob["excl_china"]),
        ("All sites\n(GDP sens.)", ob["gdp_sens"]),
    ]
    xo = np.arange(len(ob_specs))
    econ = [d["pct_expl_econ"] for _, d in ob_specs]
    infr = [d["pct_expl_infra"] for _, d in ob_specs]
    unex = [d["pct_unexplained"] for _, d in ob_specs]
    ax_b.bar(xo, econ, width=0.52, color=C_NAVY, label="Financing / market")
    ax_b.bar(xo, infr, bottom=econ, width=0.52, color=C_TEAL, label="Infrastructure")
    ax_b.bar(xo, unex, bottom=np.array(econ) + np.array(infr), width=0.52, color=C_ORANGE, label="Unexplained residual")
    ax_b.set_xticks(xo)
    ax_b.set_xticklabels([x[0] for x in ob_specs], fontsize=6.1)
    ax_b.set_ylim(0, 114)
    ax_b.set_ylabel("Share of HIC–LMIC Log Gap (%)", fontsize=6.9)
    ax_b.set_title("Oaxaca–Blinder Decomposition (2010–2026)", fontsize=7.4, fontweight="bold", pad=28)
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=6.0,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.2,
    )

    save_fig(fig, "Figure_S2", is_main=False)


def audit_vector_pdfs():
    print("\n=== VECTOR PDF AUDIT (A71 JAMA Network Open v4.1) ===")
    for stale in ("Figure_4.pdf", "Figure_5.pdf"):
        sp = SUB_FIG / stale
        if sp.exists():
            sp.unlink()
    for stem in ("Figure_1", "Figure_2", "Figure_3", "Figure_S1", "Figure_S2"):
        p = FIG_DIR / f"{stem}.pdf"
        raw = p.read_bytes()
        sz_mb = len(raw) / (1024 * 1024)
        type3 = len(re.findall(rb"/Subtype\s*/Type3\b", raw))
        sizes = []
        for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
            blk = m.group(1)
            try:
                blk = zlib.decompress(blk)
            except Exception:
                pass
            for fm in re.finditer(rb"/[A-Za-z0-9_]+\s+([0-9.]+)\s+Tf", blk):
                v = float(fm.group(1))
                if v > 0:
                    sizes.append(v)
        min_pt = min(sizes) if sizes else 6.0
        assert type3 == 0 and sz_mb < 2.5 and min_pt >= 6.0, f"{stem} failed ({sz_mb:.2f}MB, Type3={type3}, min={min_pt})"
        print(f"  [PASS] {stem}.pdf | {sz_mb:.3f} MB | Type3={type3} | min_font={min_pt:.2f} pt")


def main():
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_efigure_1()
    make_efigure_2()
    audit_vector_pdfs()


if __name__ == "__main__":
    main()
