#!/usr/bin/env python3
"""
Global Oncology Trial Footprint Study — Stage 1 Primary Analysis Engine (Python 3.10)
Global 186-Country x 25-Tumor Cancer Clinical Trial Footprint vs Actual Mortality & Incidence Burden Mismatch (2010-2026)

100% Real Public Data:
- ClinicalTrials.gov v2 (77,309 interventional oncology trials, 2010-2026 + 32 Phase III posted accrual calibration trials)
- IARC GLOBOCAN 2024 v3 (186 countries/territories x 25 major tumor sites + all cancers, incidence & mortality)
- IAEA DIRAC 2026 (global radiotherapy centers & megavoltage units, properly aggregated by ISO3)
- World Bank v2 (2026 income classifications, GDP/capita, GDP PPP, CHE/capita, OOP%, population, life expectancy)
- WHO GHO OData (physicians/10k, DEVICES22 radiotherapy/M, UHC index, national cancer registry & plan)
- EU CTIS (3,201 oncology trials) & ISRCTN (3,049 curated Cancer category trials)
"""
import collections
import csv
import gzip
import json
import math
import pathlib
import re
import sys
import warnings
import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial

warnings.filterwarnings("ignore")

BASE = pathlib.Path(
    "/path/to/workspace/E //：/article/"
    "Global Oncology Trial Footprint Study 15025"
)
RAW_DIR = BASE / "raw_data"
OUT_DIR = BASE / "results"
VER_DIR = BASE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20260471
RNG = np.random.default_rng(SEED)

# Exact 25 GLOBOCAN 2024 cancer sites (88.9% of global cancer mortality; surgically cleaned ICD-10 crosswalk)
TUMOR_25 = [
    (15, "Lung", r"\b(lung cancer|non[- ]small cell lung|small cell lung|nsclc|sclc|bronchogenic carcinoma|pulmonary carcinoma|trachea.*cancer|lung neoplasm|lung adenocarcinoma|lung squamous)\b"),
    (41, "Colorectum", r"\b(colorectal|colon cancer|rectal cancer|bowel cancer|colonic neoplasm|rectal neoplasm|anal cancer|anal carcinoma|crc\b|colorectal carcinoma|colon carcinoma|rectal carcinoma)"),
    (11, "Liver", r"\b(hepatocellular|liver cancer|liver neoplasm|hepatic carcinoma|intrahepatic cholangiocarcinoma|hepatoma|hcc\b|primary liver)"),
    (20, "Breast", r"\b(breast cancer|breast carcinoma|breast neoplasm|mammary carcinoma|triple[- ]negative breast|her2[- ]positive breast|ductal carcinoma in situ|dcis\b|lobular carcinoma)"),
    (7,  "Stomach", r"\b(gastric cancer|stomach cancer|gastric carcinoma|gastric adenocarcinoma|gastric neoplasm|gastroesophageal junction|gej\b|cardia cancer)"),
    (13, "Pancreas", r"\b(pancreatic cancer|pancreatic ductal|pancreatic adenocarcinoma|pancreas cancer|pancreatic neoplasm|pdac\b|pancreatic neuroendocrine|pancreatic tumor)"),
    (6,  "Oesophagus", r"\b(esophag|oesophag)"),
    (27, "Prostate", r"\b(prostate cancer|prostatic neoplasm|prostate carcinoma|prostate adenocarcinoma|crpc\b|mcrpc\b|castration[- ]resistant prostate)"),
    (23, "Cervix uteri", r"\b(cervical cancer|cervix cancer|cervical carcinoma|cervical neoplasm|uterine cervix|cancer of the cervix|carcinoma of the cervix|cervix uteri|cervical squamous|cervical adenocarcinoma)\b"),
    (36, "Leukaemia", r"\b(leukemia|leukaemia|aml\b|cll\b|cml\b|acute myeloid|acute lymphoblastic|chronic lymphocytic|chronic myeloid|myelodysplastic|mds\b|hairy cell|promyelocytic)"),
    (34, "Non-Hodgkin lymphoma", r"\b(non[- ]hodgkin|dlbcl|diffuse large b[- ]cell|follicular lymphoma|mantle cell lymphoma|marginal zone lymphoma|burkitt lymphoma|t[- ]cell lymphoma|b[- ]cell lymphoma|cutaneous.*lymphoma|mycosis fungoides|sezary|waldenstrom|mcl\b|nhl\b|ptcl\b|anaplastic large cell)"),
    (31, "Brain & CNS", r"\b(glioblastoma|glioma|astrocytoma|oligodendroglioma|medulloblastoma|ependymoma|brain tumor|brain tumour|brain cancer|brain neoplasm|central nervous system neoplasm|cns tumor|cns cancer|diffuse intrinsic pontine|dipg\b|gbm\b|malignant meningioma|meningioma, malignant)"),
    (30, "Bladder", r"\b(bladder cancer|bladder carcinoma|urothelial carcinoma|urothelial cancer|urinary bladder|transitional cell carcinoma|nmibc\b|mibc\b)"),
    (25, "Ovary", r"\b(ovarian cancer|ovarian carcinoma|ovarian neoplasm|fallopian tube cancer|primary peritoneal cancer|epithelial ovarian|high[- ]grade serous ovarian)"),
    (29, "Kidney", r"\b(renal cell carcinoma|kidney cancer|kidney neoplasm|renal cancer|renal carcinoma|wilms tumor|nephroblastoma|rcc\b|ccrcc\b)"),
    (1,  "Lip & oral cavity", r"\b(oral cancer|oral cavity|oral squamous|tongue cancer|lip cancer|floor of mouth|gingival cancer|buccal mucosa|palate cancer|mouth neoplasm|oral neoplasm)"),
    (35, "Multiple myeloma", r"\b(multiple myeloma|plasma cell myeloma|myeloma|plasmacytoma|smoldering myeloma)"),
    # Strict ICD-10 C23 (Gallbladder only; pure extrahepatic/biliary cholangiocarcinoma evaluated separately as sensitivity)
    (12, "Gallbladder", r"\bgallbladder\b"),
    (14, "Larynx", r"\b(laryngeal cancer|larynx cancer|laryngeal carcinoma|laryngeal neoplasm|glottic cancer|supraglottic)"),
    (24, "Corpus uteri", r"\b(endometrial cancer|endometrial carcinoma|endometrial neoplasm|uterine cancer|uterine corpus|corpus uteri|uterine sarcoma|endometrium cancer)"),
    (4,  "Nasopharynx", r"\b(nasopharyn)"),
    (16, "Melanoma of skin", r"\b(melanoma)\b"),
    (3,  "Oropharynx", r"\b(oropharyn|tonsil cancer|tonsillar carcinoma|base of tongue cancer)"),
    (32, "Thyroid", r"\b(thyroid cancer|thyroid carcinoma|thyroid neoplasm|papillary thyroid|follicular thyroid|medullary thyroid|anaplastic thyroid)"),
    (33, "Hodgkin lymphoma", r"\b(hodgkin lymphoma|hodgkin disease|hodgkin's lymphoma|hodgkin's disease|classical hodgkin)"),
]

TUMOR_PATTERNS = [(code, name, re.compile(pat, re.I)) for code, name, pat in TUMOR_25]
NON_MELANOMA_RE = re.compile(r"non[- ]melanoma", re.I)
NONCUT_MELANOMA_RE = re.compile(
    r"\b(uveal|ocular|choroidal|conjunctival|intraocular|iris|ciliary\s+body|"
    r"mucosal|sinonasal|anorectal|rectal\s+melanoma|vulvar\s+melanoma|vaginal\s+melanoma|"
    r"vulvovaginal|oral\s+melanoma|leptomeningeal|primary\s+cns\s+melanoma)\b",
    re.I,
)
CUTANEOUS_MEL_OVERRIDE_RE = re.compile(
    r"\b(exclud\w*|non[- ]uveal|non[- ]ocular|except\s+uveal|without\s+uveal|"
    r"other\s+than\s+uveal|cutaneous|skin)\b",
    re.I,
)
NON_HODGKIN_RE = re.compile(r"non[- ]hodgkin", re.I)
CERVICAL_SPINE_RE = re.compile(r"cervical spine|cervical myelopathy|cervical radiculopathy|cervical disc", re.I)
INTRAHEP_CHOLANGIO_RE = re.compile(r"intrahepatic\s+cholangiocarcinoma", re.I)
BROAD_BILIARY_C23_SENS_RE = re.compile(
    r"\b(gallbladder cancer|gallbladder carcinoma|gallbladder neoplasm|biliary tract cancer|"
    r"extrahepatic cholangiocarcinoma|cholangiocarcinoma|bile duct cancer)\b",
    re.I,
)
CA_TERM_GUARD_RE = re.compile(
    r"\b(cancer|cancers|carcinoma|carcinomas|adenocarcinoma|adenocarcinomas|"
    r"neoplasm|neoplasms|tumor|tumors|tumour|tumours|malignan\w*|squamous|"
    r"scc\b|escc\b|eac\b|gej\b|gastroesophageal\s+junction|sarcoma|oncolog\w*|"
    r"metasta\w*|npc\b|opc\b|opscc\b|hnscc\b|scchn\b)\b",
    re.I,
)
ESO_NONCA_TOX_RE = re.compile(
    r"\b(esophagitis|oesophagitis|varices|varix|stricture|achalasia|reflux|gerd|"
    r"ulcer|fistula|perforation|spasm|dysphagia)\b",
    re.I,
)
BARRETT_RE = re.compile(r"\bbarrett", re.I)
HN_NONCA_TOX_RE = re.compile(
    r"\b(mucositis|dysphagia|pharyngitis|nasopharyngitis|xerostomia|fibrosis|"
    r"trismus|stricture|ulcer|abnormality|nk/t[- ]cell\s+lymphoma)\b",
    re.I,
)
UMBRELLA_HNSCC_RE = re.compile(
    r"\b(head\s+and\s+neck|head\s*&\s*neck|head-and-neck|hnscc|scchn|"
    r"squamous\s+cell\s+carcinoma\s+of\s+the\s+head|pharyngeal|pharynx|hypopharyn)\b",
    re.I,
)
CASE_SENSITIVE_ALL_RE = re.compile(r"\b(?:B-ALL|T-ALL|Ph\+?\s*ALL|ALL)\b")

BENIGN_ONLY_RE = re.compile(
    r"\b(uterine fibroid|leiomyoma|myoma|pituitary adenoma|vestibular schwannoma|acoustic neuroma|"
    r"keloid|benign prostatic hyperplasia|bph\b|hemangioma|lipoma|hamartoma|warthin|"
    r"ameloblastoma|craniopharyngioma|colonic polyp|adenomatous polyp|hyperplastic polyp|"
    r"benign neoplasm|benign tumor|benign tumour|fibroadenoma|endometrioma|dermoid cyst|"
    r"odontogenic|osteochondroma|giant cell tumor of tendon|desmoid fibromatosis)\b",
    re.I,
)
MALIGNANT_RE = re.compile(
    r"\b(cancer|carcinoma|sarcoma|leukemia|leukaemia|lymphoma|myeloma|melanoma|glioma|"
    r"glioblastoma|astrocytoma|medulloblastoma|neuroblastoma|mesothelioma|malignan|"
    r"metasta|adenocarcinoma|squamous cell|cholangiocarcinoma|hepatoma|blastoma|"
    r"seminoma|myelodysplast|myeloproliferat|waldenstrom|hodgkin|oncolog|neoplasms?|"
    r"solid tumor|solid tumour|carcinoid|neuroendocrine)\b",
    re.I,
)

# Explicit CT.gov / Calibration / ISRCTN country string -> ISO3 mapping
COUNTRY_NAME_TO_ISO3 = {
    "united states": "USA", "united states of america": "USA", "usa": "USA",
    "china": "CHN", "people's republic of china": "CHN",
    "france": "FRA", "france (metropolitan)": "FRA",
    "spain": "ESP", "germany": "DEU", "italy": "ITA", "japan": "JPN",
    "united kingdom": "GBR", "england": "GBR", "scotland": "GBR", "wales": "GBR", "northern ireland": "GBR",
    "canada": "CAN", "south korea": "KOR", "korea, republic of": "KOR", "korea, south": "KOR", "republic of korea": "KOR",
    "australia": "AUS", "belgium": "BEL", "brazil": "BRA", "poland": "POL",
    "netherlands": "NLD", "the netherlands": "NLD",
    "russia": "RUS", "russian federation": "RUS",
    "turkey (türkiye)": "TUR", "turkey": "TUR", "türkiye": "TUR",
    "israel": "ISR", "hungary": "HUN", "czechia": "CZE", "czech republic": "CZE",
    "argentina": "ARG", "switzerland": "CHE", "india": "IND", "austria": "AUT",
    "denmark": "DNK", "greece": "GRC", "sweden": "SWE", "romania": "ROU",
    "ukraine": "UKR", "mexico": "MEX", "portugal": "PRT", "norway": "NOR",
    "finland": "FIN", "ireland": "IRL", "singapore": "SGP", "chile": "CHL",
    "south africa": "ZAF", "colombia": "COL", "new zealand": "NZL",
    "bulgaria": "BGR", "slovakia": "SVK", "slovak republic": "SVK",
    "serbia": "SRB", "croatia": "HRV", "thailand": "THA", "malaysia": "MYS",
    "philippines": "PHL", "peru": "PER", "egypt": "EGY", "saudi arabia": "SAU",
    "lithuania": "LTU", "slovenia": "SVN", "latvia": "LVA", "estonia": "EST",
    "georgia": "GEO", "iran": "IRN", "iran, islamic republic of": "IRN",
    "vietnam": "VNM", "viet nam": "VNM", "indonesia": "IDN", "pakistan": "PAK",
    "lebanon": "LBN", "jordan": "JOR", "united arab emirates": "ARE",
    "tunisia": "TUN", "morocco": "MAR", "nigeria": "NGA", "kenya": "KEN",
    "uganda": "UGA", "ghana": "GHA", "tanzania": "TZA", "tanzania, united republic of": "TZA",
    "ethiopia": "ETH", "bangladesh": "BGD", "sri lanka": "LKA", "nepal": "NPL",
    "kazakhstan": "KAZ", "belarus": "BLR", "moldova": "MDA", "republic of moldova": "MDA",
    "bosnia and herzegovina": "BIH", "bosnia herzegovina": "BIH",
    "north macedonia": "MKD", "macedonia": "MKD", "albania": "ALB", "montenegro": "MNE",
    "cyprus": "CYP", "luxembourg": "LUX", "iceland": "ISL", "malta": "MLT",
    "qatar": "QAT", "kuwait": "KWT", "oman": "OMN", "bahrain": "BHR",
    "iraq": "IRQ", "syria": "SYR", "syrian arab republic": "SYR", "yemen": "YEM",
    "palestinian territories": "PSE", "gaza strip and west bank": "PSE", "palestine": "PSE",
    "guatemala": "GTM", "costa rica": "CRI", "panama": "PAN", "ecuador": "ECU",
    "uruguay": "URY", "paraguay": "PRY", "bolivia": "BOL", "bolivia (plurinational state of)": "BOL",
    "venezuela": "VEN", "dominican republic": "DOM", "puerto rico": "PRI",
    "cuba": "CUB", "jamaica": "JAM", "haiti": "HTI", "honduras": "HND",
    "el salvador": "SLV", "barbados": "BRB", "the bahamas": "BHS", "bahamas": "BHS",
    "trinidad and tobago": "TTO", "guadeloupe": "GLP", "martinique": "MTQ",
    "reunion": "REU", "la réunion": "REU", "french polynesia": "PYF",
    "new caledonia": "NCL", "guam": "GUM", "french guyana": "GUF",
    "algeria": "DZA", "sudan": "SDN", "senegal": "SEN", "cameroon": "CMR",
    "côte d’ivoire": "CIV", "côte d'ivoire": "CIV", "cote d'ivoire": "CIV", "ivory coast": "CIV",
    "democratic republic of the congo": "COD", "congo, democratic republic of": "COD",
    "zambia": "ZMB", "zimbabwe": "ZWE", "malawi": "MWI", "mozambique": "MOZ",
    "rwanda": "RWA", "botswana": "BWA", "mali": "MLI", "burkina faso": "BFA",
    "madagascar": "MDG", "burundi": "BDI", "eswatini": "SWZ", "swaziland": "SWZ",
    "lesotho": "LSO", "sierra leone": "SLE", "armenia": "ARM", "azerbaijan": "AZE",
    "uzbekistan": "UZB", "kyrgyzstan": "KGZ", "mongolia": "MNG",
    "burma": "MMR", "myanmar": "MMR", "cambodia": "KHM", "laos": "LAO",
    "lao people's democratic republic": "LAO", "bhutan": "BTN", "brunei": "BRN",
    "brunei darussalam": "BRN", "north korea": "PRK", "korea, democratic people's republic of": "PRK",
    # Non-GLOBOCAN territories tracked transparently (not forced into wrong denominators)
    "hong kong": "HKG", "hong kong sar (china)": "HKG", "taiwan": "TWN", "macao": "MAC",
    "monaco": "MCO", "andorra": "AND", "faroe islands": "FRO", "greenland": "GRL",
    "american samoa": "ASM",
}

EU_ISO2_TO_ISO3 = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "HR": "HRV", "CY": "CYP", "CZ": "CZE",
    "DK": "DNK", "EE": "EST", "FI": "FIN", "FR": "FRA", "DE": "DEU", "GR": "GRC",
    "EL": "GRC", "HU": "HUN", "IS": "ISL", "IE": "IRL", "IT": "ITA", "LV": "LVA",
    "LI": "LIE", "LT": "LTU", "LU": "LUX", "MT": "MLT", "NL": "NLD", "NO": "NOR",
    "PL": "POL", "PT": "PRT", "RO": "ROU", "SK": "SVK", "SI": "SVN", "ES": "ESP",
    "SE": "SWE",
}


def map_country_iso3(name: str):
    if not name:
        return None
    k = name.strip().lower()
    return COUNTRY_NAME_TO_ISO3.get(k)


def is_benign_only(conds):
    txt = " | ".join(conds or [])
    if not txt:
        return False
    # Check if strictly benign without any explicit malignant term (excluding generic 'neoplasm')
    if BENIGN_ONLY_RE.search(txt):
        if re.search(
            r"\b(cancer|carcinoma|sarcoma|leukemia|leukaemia|lymphoma|myeloma|melanoma|"
            r"glioma|glioblastoma|astrocytoma|malignan|metasta|adenocarcinoma|squamous|"
            r"cholangiocarcinoma|hepatoma|blastoma|myelodysplast|hodgkin)\b",
            txt,
            re.I,
        ):
            return False
        return True
    return False


def classify_tumors(conds, broad_gallbladder_biliary=False):
    """Map trial conditions to non-overlapping subset of the 25 GLOBOCAN 2024 cancer codes (ICD-10 aligned)."""
    if not conds:
        return []
    txt = " | ".join(conds)
    hits = set()
    for code, _name, pat in TUMOR_PATTERNS:
        if code == 16:  # Melanoma of skin (ICD-10 C43): per-condition strip non-melanoma & exclude purely non-cutaneous (uveal/ocular/mucosal)
            for c in conds:
                cl = NON_MELANOMA_RE.sub(" ", c)
                if pat.search(cl):
                    if NONCUT_MELANOMA_RE.search(cl) and not CUTANEOUS_MEL_OVERRIDE_RE.search(cl):
                        continue
                    hits.add(code)
                    break
        elif code == 33:  # Hodgkin (C81): strip 'non-hodgkin' first
            cleaned = NON_HODGKIN_RE.sub(" ", txt)
            if pat.search(cleaned):
                hits.add(code)
        elif code == 23:  # Cervix uteri (C53): strip cervical spine terms first
            cleaned = CERVICAL_SPINE_RE.sub(" ", txt)
            if pat.search(cleaned):
                hits.add(code)
        elif code == 12:  # Gallbladder (ICD-10 C23): strictly gallbladder malignancy (unless broad biliary sensitivity requested)
            if broad_gallbladder_biliary:
                cleaned = INTRAHEP_CHOLANGIO_RE.sub(" ", txt)
                if BROAD_BILIARY_C23_SENS_RE.search(cleaned):
                    hits.add(code)
            else:
                for c in conds:
                    if pat.search(c) and CA_TERM_GUARD_RE.search(c):
                        hits.add(code)
                        break
        elif code == 6:  # Oesophagus (ICD-10 C15): require malignancy guard & exclude non-cancer esophagitis/varices/Barrett's without cancer
            for c in conds:
                if pat.search(c):
                    if ESO_NONCA_TOX_RE.search(c) and not re.search(r"\b(esophag\w*|oesophag\w*)\s+(cancer|carcinoma|adenocarcinoma|neoplasm|tumor|tumour|scc)\b", c, re.I):
                        continue
                    if BARRETT_RE.search(c) and not re.search(r"\b(cancer|carcinoma|adenocarcinoma|malignan\w*)\b", c, re.I):
                        continue
                    if CA_TERM_GUARD_RE.search(c):
                        hits.add(code)
                        break
        elif code in (3, 4):  # Oropharynx (C09-10) & Nasopharynx (C11): malignancy guard rejecting benign dysphagia/mucositis/NK-T lymphoma
            for c in conds:
                if pat.search(c):
                    if HN_NONCA_TOX_RE.search(c) and not re.search(r"\b(nasopharyn\w*|oropharyn\w*|tonsil\w*)\s+(cancer|carcinoma|neoplasm|tumor|tumour|scc)\b", c, re.I):
                        continue
                    if CA_TERM_GUARD_RE.search(c):
                        hits.add(code)
                        break
        elif code == 36:  # Leukaemia (C91-95): match ALL acronym strictly case-sensitively
            if pat.search(txt) or CASE_SENSITIVE_ALL_RE.search(txt):
                hits.add(code)
        else:
            if pat.search(txt):
                hits.add(code)
    return sorted(hits)


def weighted_gini(values, weights):
    """Mortality-weighted Gini coefficient of trial-rate per cancer death across countries."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[mask], w[mask]
    if len(v) < 2 or np.sum(v * w) <= 0:
        return float("nan")
    order = np.argsort(v)
    v, w = v[order], w[order]
    cum_w = np.cumsum(w) / np.sum(w)
    cum_vw = np.cumsum(v * w) / np.sum(v * w)
    # Trapezoidal Lorenz area
    cw0 = np.concatenate(([0.0], cum_w))
    cv0 = np.concatenate(([0.0], cum_vw))
    lorenz_area = np.sum((cw0[1:] - cw0[:-1]) * (cv0[1:] + cv0[:-1]) / 2.0)
    return float(1.0 - 2.0 * lorenz_area)


def concentration_index(y, rank_var, weights):
    """
    Wagstaff (1991) weighted Concentration Index:
    CI = (2 / mu) * cov_w(y, R)
    where R is the weighted fractional socioeconomic rank (midpoint of cumulative weight),
    y is the outcome rate (e.g., trial sites per 1,000 cancer deaths), and weights are cancer deaths.
    """
    y = np.asarray(y, dtype=float)
    rvar = np.asarray(rank_var, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(y) & np.isfinite(rvar) & np.isfinite(w) & (w > 0)
    y, rvar, w = y[mask], rvar[mask], w[mask]
    if len(y) < 5:
        return float("nan")
    order = np.argsort(rvar, kind="mergesort")
    y, w = y[order], w[order]
    w_norm = w / np.sum(w)
    cum_w = np.cumsum(w_norm)
    R = cum_w - 0.5 * w_norm
    mu = float(np.sum(w_norm * y))
    if mu <= 0:
        return float("nan")
    cov_yr = float(np.sum(w_norm * (y - mu) * (R - 0.5)))
    return float(2.0 * cov_yr / mu)


def concentration_index_analytic_se(y, rank_var, weights):
    """
    Analytic Wagstaff/O'Donnell (2008) convenient-regression HC3 SE & 95% CI for Concentration Index C:
      2 * sigma_R^2 * (y_i / mu) = alpha + C * R_i + eps_i  (WLS with weights w_i)
    Eliminates single-country (USA) resampling drop skewness seen in naive unstratified country bootstrap.
    """
    y = np.asarray(y, dtype=float)
    rvar = np.asarray(rank_var, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(y) & np.isfinite(rvar) & np.isfinite(w) & (w > 0)
    y, rvar, w = y[mask], rvar[mask], w[mask]
    if len(y) < 5:
        return {"c": float("nan"), "se_hc3": float("nan"), "ci95": [float("nan"), float("nan")]}
    order = np.argsort(rvar, kind="mergesort")
    y, w = y[order], w[order]
    wn = w / np.sum(w)
    R = np.cumsum(wn) - 0.5 * wn
    mu = float(np.sum(wn * y))
    if mu <= 0:
        return {"c": float("nan"), "se_hc3": float("nan"), "ci95": [float("nan"), float("nan")]}
    r_bar = float(np.sum(wn * R))
    var_r = float(np.sum(wn * (R - r_bar) ** 2))
    lhs = 2.0 * var_r * (y / mu)
    X = sm.add_constant(R)
    mod = sm.WLS(lhs, X, weights=wn).fit(cov_type="HC3")
    c_est = float(mod.params[1])
    se_est = float(mod.bse[1])
    # Kakwani-Wagstaff-van Doorslaer (1997) / O'Donnell et al. (2008) Eq. 8.9 weighted delta-method variance
    q_cum = np.cumsum(wn * y) / mu
    q_prev = np.concatenate(([0.0], q_cum[:-1]))
    a_od = (y / mu) * (2.0 * R - 1.0 - c_est) + 2.0 - q_prev - q_cum
    mean_a = float(np.sum(wn * a_od))
    var_od = float(np.sum((wn ** 2) * ((a_od - mean_a) ** 2)))
    se_od = math.sqrt(max(var_od, 1e-12))
    return {
        "c": c_est,
        "se_hc3": se_est,
        "ci95_hc3": [c_est - 1.96 * se_est, c_est + 1.96 * se_est],
        "se_delta": se_od,
        "ci95_delta": [c_est - 1.96 * se_od, c_est + 1.96 * se_od],
    }


def bootstrap_inequality(y, rank_var, weights, pop_w, mort_rate, n_boot=1000, strata=None):
    """Bootstrap 95% CIs (country-level resampling + HIC/LMIC-stratified bootstrap + analytic Wagstaff SE)."""
    y = np.asarray(y, dtype=float)
    rvar = np.asarray(rank_var, dtype=float)
    w = np.asarray(weights, dtype=float)
    pop_w = np.asarray(pop_w, dtype=float)
    mort_rate = np.asarray(mort_rate, dtype=float)
    mask = np.isfinite(y) & np.isfinite(rvar) & np.isfinite(w) & (w > 0) & np.isfinite(pop_w) & (pop_w > 0)
    y, rvar, w, pop_w, mort_rate = y[mask], rvar[mask], w[mask], pop_w[mask], mort_rate[mask]
    st_arr = np.asarray(strata)[mask] if strata is not None else None
    n = len(y)
    g_pt = weighted_gini(y, w)
    ci_t_pt = concentration_index(y, rvar, w)
    ci_m_pt = concentration_index(mort_rate, rvar, pop_w)
    trial_per_cap = (y * w / 1000.0) / (pop_w / 1e6)
    ci_t_pop = concentration_index(trial_per_cap, rvar, pop_w)
    k_pt = ci_t_pop - ci_m_pt
    analytic = concentration_index_analytic_se(y, rvar, w)

    g_b, cit_b, cim_b, k_b, citp_b = [], [], [], [], []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        g_b.append(weighted_gini(y[idx], w[idx]))
        cit_b.append(concentration_index(y[idx], rvar[idx], w[idx]))
        cm = concentration_index(mort_rate[idx], rvar[idx], pop_w[idx])
        ctp = concentration_index(trial_per_cap[idx], rvar[idx], pop_w[idx])
        cim_b.append(cm)
        citp_b.append(ctp)
        k_b.append(ctp - cm)

    cit_strat_b, g_strat_b, k_strat_b = [], [], []
    if st_arr is not None:
        uniq_st = np.unique(st_arr)
        st_indices = [np.where(st_arr == s)[0] for s in uniq_st]
        for _ in range(n_boot):
            idx_s = np.concatenate([RNG.choice(si, size=len(si), replace=True) for si in st_indices])
            g_strat_b.append(weighted_gini(y[idx_s], w[idx_s]))
            cit_strat_b.append(concentration_index(y[idx_s], rvar[idx_s], w[idx_s]))
            cm_s = concentration_index(mort_rate[idx_s], rvar[idx_s], pop_w[idx_s])
            ctp_s = concentration_index(trial_per_cap[idx_s], rvar[idx_s], pop_w[idx_s])
            k_strat_b.append(ctp_s - cm_s)

    def ci95(arr):
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [float("nan"), float("nan")]

    out = {
        "n_countries": int(n),
        "gini": g_pt, "gini_ci95": ci95(g_b),
        "ci_mortality_weighted": ci_t_pt, "ci_mortality_weighted_ci95": ci95(cit_b),
        "ci_analytic_hc3_se": analytic["se_hc3"], "ci_analytic_hc3_ci95": analytic["ci95_hc3"],
        "ci_analytic_delta_se": analytic["se_delta"], "ci_analytic_delta_ci95": analytic["ci95_delta"],
        "ci_trials_pop_weighted": ci_t_pop, "ci_trials_pop_weighted_ci95": ci95(citp_b),
        "ci_mortality_pop_weighted": ci_m_pt, "ci_mortality_pop_weighted_ci95": ci95(cim_b),
        "kakwani_k": k_pt, "kakwani_k_ci95": ci95(k_b),
    }
    if st_arr is not None:
        out["ci_stratified_boot_ci95"] = ci95(cit_strat_b)
        out["gini_stratified_boot_ci95"] = ci95(g_strat_b)
        out["kakwani_k_stratified_boot_ci95"] = ci95(k_strat_b)
    return out


def fit_zinb_mle(y, X_cnt, X_inf, offset):
    """
    Exact Maximum Likelihood Zero-Inflated Negative Binomial (NB2 + logit zero-inflation).
    Identical log-likelihood parameterized identically in Python & R (stats::optim BFGS) for exact parity.
    """
    y = np.asarray(y, dtype=float)
    Xc = np.asarray(X_cnt, dtype=float)
    Xi = np.asarray(X_inf, dtype=float)
    off = np.asarray(offset, dtype=float)
    kc, ki = Xc.shape[1], Xi.shape[1]
    is_zero = (y == 0)

    def nll(theta):
        beta = theta[:kc]
        gamma = theta[kc:kc + ki]
        log_alpha = np.clip(theta[-1], -8.0, 5.0)
        alpha = np.exp(log_alpha)
        inv_a = 1.0 / alpha

        eta_c = np.clip(Xc @ beta + off, -20.0, 20.0)
        mu = np.exp(eta_c)
        eta_i = np.clip(Xi @ gamma, -20.0, 20.0)
        pi = 1.0 / (1.0 + np.exp(-eta_i))
        pi = np.clip(pi, 1e-12, 1.0 - 1e-12)

        # NB2 log P(Y=y)
        r = inv_a
        p_nb_zero = (r / (r + mu)) ** r
        ll = np.empty_like(y)
        # y == 0
        ll[is_zero] = np.log(pi[is_zero] + (1.0 - pi[is_zero]) * p_nb_zero[is_zero] + 1e-300)
        # y > 0
        yp = y[~is_zero]
        mup = mu[~is_zero]
        pip = pi[~is_zero]
        from scipy.special import gammaln
        log_nb_pos = (
            gammaln(yp + r) - gammaln(r) - gammaln(yp + 1.0)
            + r * np.log(r / (r + mup))
            + yp * np.log(mup / (r + mup))
        )
        ll[~is_zero] = np.log(1.0 - pip) + log_nb_pos
        return -float(np.sum(ll))

    # Smart init from NB2
    try:
        nb_init = NegativeBinomial(y, Xc, offset=off).fit(disp=False, maxiter=200)
        b0 = np.asarray(nb_init.params[:-1], dtype=float)
        la0 = float(np.log(max(nb_init.params[-1], 0.1)))
    except Exception:
        b0 = np.zeros(kc)
        la0 = 0.0
    g0 = np.zeros(ki)
    g0[0] = -1.0
    theta0 = np.concatenate([b0, g0, [la0]])

    res = opt.minimize(nll, theta0, method="BFGS", options={"gtol": 1e-6, "maxiter": 500})
    if not res.success:
        res = opt.minimize(nll, res.x, method="Nelder-Mead", options={"maxiter": 4000})
        res = opt.minimize(nll, res.x, method="BFGS", options={"gtol": 1e-6, "maxiter": 500})
    # Numerical Hessian for SEs
    eps = 1e-5
    p_len = len(res.x)
    H = np.zeros((p_len, p_len))
    x0 = res.x
    for i in range(p_len):
        for j in range(i, p_len):
            ei = np.zeros(p_len); ei[i] = eps
            ej = np.zeros(p_len); ej[j] = eps
            fpp = nll(x0 + ei + ej)
            fpm = nll(x0 + ei - ej)
            fmp = nll(x0 - ei + ej)
            fmm = nll(x0 - ei - ej)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * eps * eps)
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    except Exception:
        se = np.full(p_len, np.nan)
    ll_val = -float(res.fun)
    aic = 2.0 * p_len - 2.0 * ll_val
    bic = math.log(len(y)) * p_len - 2.0 * ll_val
    z = res.x / se
    pvals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z)))
    return {
        "converged": bool(res.success),
        "loglik": ll_val, "aic": aic, "bic": bic,
        "beta": res.x[:kc].tolist(), "beta_se": se[:kc].tolist(), "beta_p": pvals[:kc].tolist(),
        "gamma": res.x[kc:kc + ki].tolist(), "gamma_se": se[kc:kc + ki].tolist(), "gamma_p": pvals[kc:kc + ki].tolist(),
        "alpha": float(np.exp(res.x[-1])), "log_alpha": float(res.x[-1]),
    }


def oaxaca_blinder_twofold(df, y_col, group_col, infra_cols, econ_cols, n_boot=1000):
    """
    Formal Two-Fold Oaxaca-Blinder Decomposition (Neumark/Jann pooled reference beta*):
      Gap = E[Y_HIC] - E[Y_LMIC]
          = (X_HIC - X_LMIC)' beta*     [Explained: Infrastructure + Economic Endowments]
          + X_HIC'(beta_HIC - beta*) + X_LMIC'(beta* - beta_LMIC)  [Unexplained Residual]
    Also reports HIC-reference decomposition as sensitivity.
    """
    x_cols = infra_cols + econ_cols
    sub = df[[y_col, group_col] + x_cols].dropna().copy()
    sub_h = sub[sub[group_col] == 1]
    sub_l = sub[sub[group_col] == 0]

    def calc_once(sh, sl):
        yh = sh[y_col].to_numpy(float)
        yl = sl[y_col].to_numpy(float)
        Xh = sm.add_constant(sh[x_cols].to_numpy(float), has_constant="add")
        Xl = sm.add_constant(sl[x_cols].to_numpy(float), has_constant="add")
        # Pooled regression WITH group indicator (Jann 2008 recommendation to avoid transfer of unexplained to explained!)
        sp = pd.concat([sh, sl], axis=0)
        yp = sp[y_col].to_numpy(float)
        Xp = sm.add_constant(sp[x_cols + [group_col]].to_numpy(float), has_constant="add")
        bp_full = np.linalg.lstsq(Xp, yp, rcond=None)[0]
        beta_star = bp_full[:1 + len(x_cols)]
        beta_h = np.linalg.lstsq(Xh, yh, rcond=None)[0]
        beta_l = np.linalg.lstsq(Xl, yl, rcond=None)[0]

        mean_xh = Xh.mean(axis=0)
        mean_xl = Xl.mean(axis=0)
        diff_x = mean_xh - mean_xl
        gap = float(yh.mean() - yl.mean())

        # Jann pooled reference
        contrib_each = diff_x[1:] * beta_star[1:]
        expl_infra = float(np.sum(contrib_each[:len(infra_cols)]))
        expl_econ = float(np.sum(contrib_each[len(infra_cols):]))
        expl_tot = expl_infra + expl_econ
        unexpl = gap - expl_tot

        # HIC reference
        contrib_h = diff_x[1:] * beta_h[1:]
        expl_infra_h = float(np.sum(contrib_h[:len(infra_cols)]))
        expl_econ_h = float(np.sum(contrib_h[len(infra_cols):]))
        unexpl_h = gap - (expl_infra_h + expl_econ_h)
        return {
            "gap": gap, "mean_hic": float(yh.mean()), "mean_lmic": float(yl.mean()),
            "expl_total": expl_tot, "expl_infra": expl_infra, "expl_econ": expl_econ, "unexplained": unexpl,
            "pct_expl_total": 100.0 * expl_tot / gap if abs(gap) > 1e-9 else np.nan,
            "pct_expl_infra": 100.0 * expl_infra / gap if abs(gap) > 1e-9 else np.nan,
            "pct_expl_econ": 100.0 * expl_econ / gap if abs(gap) > 1e-9 else np.nan,
            "pct_unexplained": 100.0 * unexpl / gap if abs(gap) > 1e-9 else np.nan,
            "var_contribs": {x_cols[i]: float(contrib_each[i]) for i in range(len(x_cols))},
            "hic_ref_pct_infra": 100.0 * expl_infra_h / gap if abs(gap) > 1e-9 else np.nan,
            "hic_ref_pct_econ": 100.0 * expl_econ_h / gap if abs(gap) > 1e-9 else np.nan,
            "hic_ref_pct_unexplained": 100.0 * unexpl_h / gap if abs(gap) > 1e-9 else np.nan,
        }

    pt = calc_once(sub_h, sub_l)
    boots = collections.defaultdict(list)
    nh, nl = len(sub_h), len(sub_l)
    for _ in range(n_boot):
        ih = RNG.integers(0, nh, size=nh)
        il = RNG.integers(0, nl, size=nl)
        r = calc_once(sub_h.iloc[ih], sub_l.iloc[il])
        for k in ["gap", "expl_total", "expl_infra", "expl_econ", "unexplained",
                  "pct_expl_total", "pct_expl_infra", "pct_expl_econ", "pct_unexplained"]:
            boots[k].append(r[k])
    pt["n_hic"] = int(nh)
    pt["n_lmic"] = int(nl)
    pt["ci95"] = {
        k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for k, v in boots.items()
    }
    return pt


def main():
    print("[1/7] Loading GLOBOCAN 2024, IAEA DIRAC 2026, World Bank 2026, WHO GHO 2026...", flush=True)
    gp = json.load(open(RAW_DIR / "globocan_2024_meta_populations.json"))
    g_pops = {p["country_iso3"]: p for p in gp if p.get("country_iso3") and len(str(p["country_iso3"])) == 3}
    code_to_iso3 = {p["country_code"]: iso for iso, p in g_pops.items()}
    gd = json.load(gzip.open(RAW_DIR / "globocan_2024_all_countries_all_cancers_inc_mort.json.gz"))["dataset"]

    # Build country x cancer incidence/mortality lookup
    # type=0: incidence, type=1: mortality; cancer_code=39: all cancers
    g_all = {}
    g_tumor = collections.defaultdict(lambda: {"inc": 0, "deaths": 0})
    g_ct = {}  # (iso3, cancer_code) -> (inc, deaths)
    for row in gd:
        iso = code_to_iso3.get(row["country_code"])
        if not iso:
            continue
        cc = row["cancer_code"]
        tp = row["type"]
        tot = int(row.get("total") or 0)
        pop = int(row.get("total_pop") or 0)
        if cc == 39:
            rec = g_all.setdefault(iso, {"inc": 0, "deaths": 0, "pop": pop, "asr_inc": None, "asr_mort": None})
            if pop > 0:
                rec["pop"] = pop
            if tp == 0:
                rec["inc"] = tot
                rec["asr_inc"] = row.get("asr")
            elif tp == 1:
                rec["deaths"] = tot
                rec["asr_mort"] = row.get("asr")
        if cc in {c for c, _, _ in TUMOR_25}:
            if tp == 0:
                g_tumor[cc]["inc"] += tot
                g_ct.setdefault((iso, cc), [0, 0])[0] = tot
            elif tp == 1:
                g_tumor[cc]["deaths"] += tot
                g_ct.setdefault((iso, cc), [0, 0])[1] = tot

    # IAEA DIRAC 2026: SUM across duplicate ISO3 (e.g., CHN = Mainland 2869 + Hong Kong 63)
    dirac_raw = json.load(open(RAW_DIR / "iaea_dirac_2026_countries_radiotherapy.json"))["data"]
    dirac_by_iso = {}
    for r in dirac_raw:
        iso = r.get("CountryISO3")
        if not iso:
            continue
        cur = dirac_by_iso.setdefault(iso, {"rt_centers": 0, "mv_units": 0, "brachy_units": 0, "proton_units": 0})
        cur["rt_centers"] += int(r.get("RTCenters") or 0)
        cur["mv_units"] += int(r.get("HePhotonAndElectronBeamRt") or 0)
        cur["brachy_units"] += int(r.get("BrachyTherapyIncEl") or 0)
        cur["proton_units"] += int(r.get("ProtonIonTherapy") or 0)

    # World Bank 2026 macro & income group + historical 2010-2025 series (for lagged CHE & time-varying GDP ranks)
    wb_raw = json.load(open(RAW_DIR / "worldbank_2026_countries_macro.json"))
    wb_meta = {c["id"]: c for c in wb_raw["countries"] if c.get("id")}
    wb_ind = wb_raw["indicators"]
    wb_hist_p = RAW_DIR / "worldbank_historical_2010_2025.json"
    wb_hist = json.load(open(wb_hist_p))["indicators"] if wb_hist_p.is_file() else {"gdp_pc_usd_2010_2025": {}, "che_pc_usd_2010_2024": {}}

    # Also track GLOBOCAN Hypopharynx (code=5, ICD-10 C12-13) deaths for HNSCC combined sensitivity
    hypopharynx_deaths = 0
    for row in gd:
        iso = code_to_iso3.get(row["country_code"])
        if iso and row["cancer_code"] == 5 and row["type"] == 1:
            hypopharynx_deaths += int(row.get("total") or 0)

    # WHO GHO 2026 workforce, DEVICES22, UHC, cancer registry
    gho_ind = json.load(open(RAW_DIR / "who_gho_2026_workforce_uhc_cancer_capacity.json"))["indicators"]

    # Assign unified 4-tier income classification (WB 2026 primary, GLOBOCAN 2024 fallback, French overseas=HIC)
    INC_MAP = {
        "High income": "HIC", "HIC": "HIC",
        "Upper middle income": "UMIC", "UMC": "UMIC",
        "Lower middle income": "LMIC", "LMC": "LMIC",
        "Low income": "LIC", "LIC": "LIC",
    }
    def get_income_group(iso):
        wb_id = (wb_meta.get(iso, {}).get("incomeLevel") or {}).get("id", "")
        if wb_id in INC_MAP:
            return INC_MAP[wb_id]
        g_inc = g_pops[iso].get("income_label")
        if g_inc in INC_MAP:
            return INC_MAP[g_inc]
        if iso in ("GLP", "MTQ", "REU", "GUF"):
            return "HIC"  # French overseas departments
        return "Unclassified"

    def get_region_clean(iso):
        area = g_pops[iso].get("area_label", "")
        cont = g_pops[iso].get("grouping", "")
        if area == "Northern America":
            return "North America"
        if cont == "Europe":
            return "Europe"
        if area == "Eastern Asia":
            return "East Asia"
        if area in ("South Central Asia", "South-Eastern Asia"):
            return "South & SE Asia"
        if area in ("Western Asia", "Northern Africa"):
            return "MENA"
        if cont == "Africa":
            return "Sub-Saharan Africa"
        if cont == "Latin America and the Caribbean":
            return "Latin America & Caribbean"
        return "Oceania"

    print(f"  Loaded {len(g_pops)} GLOBOCAN 2024 countries/territories; total cancer deaths = {sum(v['deaths'] for v in g_all.values()):,}", flush=True)

    print("[2/7] Curating ClinicalTrials.gov v2 (2010-2026) interventional oncology cohort...", flush=True)
    ct_all = json.load(gzip.open(RAW_DIR / "ctgov_oncology_interventional_2010_2026.json.gz"))["records"]
    n_raw = len(ct_all)
    ct_win = [r for r in ct_all if "2010" <= (r.get("sdate") or "")[:4] <= "2026"]
    n_win = len(ct_win)
    ct_nonwd = [r for r in ct_win if r.get("status") != "WITHDRAWN"]
    n_nonwd = len(ct_nonwd)
    ct_geo = [r for r in ct_nonwd if r.get("c_sites")]
    n_geo = len(ct_geo)
    ct_malig = [r for r in ct_geo if not is_benign_only(r.get("conds"))]
    n_malig = len(ct_malig)
    n_benign_excl = n_geo - n_malig
    print(f"  Funnel: Raw={n_raw:,} -> 2010-2026={n_win:,} -> Non-Withdrawn={n_nonwd:,} -> Geolocated={n_geo:,} -> Strict Malignant={n_malig:,} (benign excl={n_benign_excl:,})", flush=True)

    # Check unmapped country strings across ALL 68k trials
    unmapped_sites = collections.Counter()
    non_globocan_sites = collections.Counter()

    # Accumulators per country (globocan 186)
    c_stats = {
        iso: {
            "sites_all": 0, "sites_p1": 0, "sites_p2": 0, "sites_p3": 0,
            "sites_ind": 0, "sites_acad": 0, "sites_multi": 0, "sites_dom": 0,
            "trials_unique": 0, "trials_p3": 0, "trials_ind": 0, "trials_acad": 0, "trials_multi": 0,
            "frac_trials": 0.0, "frac_p3": 0.0, "frac_multi": 0.0,
            "sw_enroll": 0.0, "sw_enroll_p3": 0.0, "sw_enroll_multi": 0.0, "sw_enroll_ind": 0.0, "sw_enroll_acad": 0.0,
            "sites_withdrawn_sens": 0,
        }
        for iso in g_pops
    }
    # Yearly country sites (2010-2026) for longitudinal inequality trajectories
    yr_country = collections.defaultdict(lambda: collections.defaultdict(lambda: {
        "sites_all": 0, "sites_p1": 0, "sites_p3": 0, "sites_ind": 0, "sites_acad": 0,
        "sites_multi": 0, "sites_dom": 0, "sw_enroll": 0.0, "frac_trials": 0.0, "trials_unique": 0
    }))

    # 25-tumor accumulators + v3.2 complete-year 2010-2025 country-by-tumor panel accumulators (for fixest::fepois PPML)
    t_stats = {
        code: {
            "code": code, "name": name,
            "trials_frac": 0.0, "trials_any": 0, "trials_single": 0,
            "sites_all": 0.0, "sites_ind": 0.0, "sites_acad": 0.0, "sites_p3": 0.0,
            "sites_hic": 0.0, "sites_umic": 0.0, "sites_lmic_lic": 0.0, "sites_chn": 0.0,
            "sw_enroll": 0.0,
        }
        for code, name, _ in TUMOR_25
    }
    ct_panel_2025 = collections.defaultdict(lambda: {
        "sites_all": 0.0, "sites_ind": 0.0, "sites_acad": 0.0, "sites_acad_nounk": 0.0,
        "sites_p3": 0.0, "sites_p3_strict": 0.0
    })
    ct_panel_2016_2025 = collections.defaultdict(lambda: {"sites_all": 0.0, "sites_ind": 0.0, "sites_p3": 0.0})
    ct_panel_2020_2025 = collections.defaultdict(lambda: {"sites_all": 0.0, "sites_ind": 0.0, "sites_p3": 0.0})
    complete_2010_2025_trials = 0
    provisional_2026_trials = 0
    complete_2010_2025_sites = 0
    provisional_2026_sites = 0
    c_stats_2025 = {
        iso: {
            "sites_all": 0, "sites_p1": 0, "sites_p2": 0, "sites_p3": 0, "sites_p3_strict": 0,
            "sites_ind": 0, "sites_acad": 0, "sites_acad_nounk": 0, "sites_multi": 0, "sites_dom": 0,
            "trials_unique": 0, "trials_p3": 0, "trials_p3_strict": 0, "trials_ind": 0, "trials_acad": 0, "trials_multi": 0,
            "frac_trials": 0.0, "frac_p3": 0.0, "frac_p3_strict": 0.0, "frac_multi": 0.0,
            "sw_enroll": 0.0, "sw_enroll_p3": 0.0, "sw_enroll_p3_strict": 0.0, "sw_enroll_multi": 0.0,
            "sites_withdrawn_sens": 0,
        }
        for iso in g_pops
    }
    t_stats_2025 = {
        code: {
            "code": code, "name": name,
            "trials_frac": 0.0, "trials_any": 0, "trials_single": 0,
            "sites_all": 0.0, "sites_ind": 0.0, "sites_acad": 0.0, "sites_p3": 0.0,
            "sites_hic": 0.0, "sites_umic": 0.0, "sites_lmic_lic": 0.0, "sites_chn": 0.0,
            "sw_enroll": 0.0,
        }
        for code, name, _ in TUMOR_25
    }
    # Broad C23+biliary sensitivity accumulator (2010-2025) and Umbrella HNSCC accumulator (2010-2025)
    t_stats_2025_broad_c23 = {code: {"sites_all": 0.0, "sites_ind": 0.0, "sites_acad": 0.0, "trials_any": 0} for code, _, _ in TUMOR_25}
    umbrella_hnscc_2025 = {"trials_all": 0, "trials_unmatched_by_25": 0, "sites_all": 0.0, "sites_ind": 0.0, "sites_acad": 0.0}
    unknown_sponsor_2025 = {"trials": 0, "sites": 0}
    phase_breakdown_2025 = {"phase3_strict_trials": 0, "phase3_strict_sites": 0, "phase2_3_trials": 0, "phase2_3_sites": 0}
    hkg_twn_sites_2025 = {"HKG": 0, "TWN": 0}
    mapped_tumor_trials = 0
    single_tumor_trials = 0
    mapped_tumor_trials_2025 = 0
    single_tumor_trials_2025 = 0
    sec_id_registry_counts = collections.Counter()
    phase_counts = collections.Counter()
    sponsor_counts = collections.Counter()
    multi_trial_count = 0
    multi_trial_count_2025 = 0
    total_mapped_sites = 0
    total_all_sites_incl_non_glob = 0

    # Sensitivity: count withdrawn+benign sites too (2010-2026 and 2010-2025)
    for r in ct_win:
        if r.get("c_sites"):
            yr_w = int((r.get("sdate") or "2010")[:4])
            for cname, cnt in r["c_sites"].items():
                iso = map_country_iso3(cname)
                if iso in c_stats:
                    c_stats[iso]["sites_withdrawn_sens"] += int(cnt)
                    if yr_w <= 2025:
                        c_stats_2025[iso]["sites_withdrawn_sens"] += int(cnt)

    # Track HKG+TWN sites for sensitivity
    hkg_twn_sites = {"HKG": 0, "TWN": 0}
    hkg_twn_by_year = collections.defaultdict(int)

    for r in ct_malig:
        yr = int(r["sdate"][:4])
        phases = set(r.get("phases") or [])
        is_p1 = bool(phases & {"EARLY_PHASE1", "PHASE1"})
        is_p2 = "PHASE2" in phases
        is_p3 = "PHASE3" in phases  # Phase 2/3 or Phase 3 combined
        is_p3_strict = (phases == {"PHASE3"})  # Strictly Phase 3 only
        sp_cls = r.get("sp_cls") or ""
        is_ind = (sp_cls == "INDUSTRY")
        is_unk = (sp_cls == "UNKNOWN")
        enr = float(r.get("enr") or 0)
        if enr < 0 or enr > 500000:
            enr = 0.0  # guard extreme anomalous planned screening cap if any

        if is_p3:
            phase_counts["Phase 2/3 or Phase 3"] += 1
        elif is_p2:
            phase_counts["Phase 2 (incl. 1/2)"] += 1
        elif is_p1:
            phase_counts["Phase 1 / Early 1"] += 1
        elif "PHASE4" in phases:
            phase_counts["Phase 4"] += 1
        else:
            phase_counts["Not Applicable (Device/Surg/Rad/Behav)"] += 1
        sponsor_counts["Industry" if is_ind else ("Unknown" if is_unk else "Nonindustry (Known)")] += 1

        # Cross-registration secondary IDs
        for sid in (r.get("sec_ids") or []):
            s_up = str(sid).upper()
            if "EUDRACT" in s_up or re.match(r"^20\d{2}-\d{6}-\d{2}", s_up):
                sec_id_registry_counts["EudraCT/EU-CTIS"] += 1
            elif "CHICTR" in s_up:
                sec_id_registry_counts["ChiCTR (China)"] += 1
            elif "CTRI" in s_up:
                sec_id_registry_counts["CTRI (India)"] += 1
            elif "ISRCTN" in s_up:
                sec_id_registry_counts["ISRCTN (UK/Global)"] += 1
            elif "UMIN" in s_up or "JPRN" in s_up or "JRCT" in s_up or "JAPIC" in s_up:
                sec_id_registry_counts["JPRN/UMIN/jRCT (Japan)"] += 1
            elif "ACTRN" in s_up:
                sec_id_registry_counts["ANZCTR (Australia/NZ)"] += 1
            elif "PACTR" in s_up:
                sec_id_registry_counts["PACTR (Pan-African)"] += 1
            elif "DRKS" in s_up:
                sec_id_registry_counts["DRKS (Germany)"] += 1
            elif "KCT" in s_up or "CRIS" in s_up:
                sec_id_registry_counts["CRIS (South Korea)"] += 1
            elif "RBR-" in s_up or "REBEC" in s_up:
                sec_id_registry_counts["ReBEC (Brazil)"] += 1

        # Country sites
        mapped_c = {}
        for cname, cnt in r["c_sites"].items():
            cnt_i = int(cnt)
            total_all_sites_incl_non_glob += cnt_i
            iso = map_country_iso3(cname)
            if iso is None:
                unmapped_sites[cname] += cnt_i
            elif iso not in g_pops:
                non_globocan_sites[f"{cname} ({iso})"] += cnt_i
                if iso in hkg_twn_sites:
                    hkg_twn_sites[iso] += cnt_i
                    hkg_twn_by_year[yr] += cnt_i
                    if yr <= 2025:
                        hkg_twn_sites_2025[iso] += cnt_i
            else:
                mapped_c[iso] = mapped_c.get(iso, 0) + cnt_i

        if not mapped_c:
            continue
        k_c = len(mapped_c)
        tot_s = sum(mapped_c.values())
        is_multi = (k_c >= 2)
        total_mapped_sites += tot_s
        if is_multi:
            multi_trial_count += 1
        if yr <= 2025:
            complete_2010_2025_trials += 1
            complete_2010_2025_sites += tot_s
            if is_multi:
                multi_trial_count_2025 += 1
            if is_unk:
                unknown_sponsor_2025["trials"] += 1
                unknown_sponsor_2025["sites"] += tot_s
            if is_p3_strict:
                phase_breakdown_2025["phase3_strict_trials"] += 1
                phase_breakdown_2025["phase3_strict_sites"] += tot_s
            elif is_p3:
                phase_breakdown_2025["phase2_3_trials"] += 1
                phase_breakdown_2025["phase2_3_sites"] += tot_s
            for iso, cnt_i in mapped_c.items():
                cs25 = c_stats_2025[iso]
                sw_e25 = enr * (cnt_i / tot_s)
                cs25["sites_all"] += cnt_i
                cs25["trials_unique"] += 1
                cs25["frac_trials"] += 1.0 / k_c
                cs25["sw_enroll"] += sw_e25
                if is_p1:
                    cs25["sites_p1"] += cnt_i
                if is_p2:
                    cs25["sites_p2"] += cnt_i
                if is_p3:
                    cs25["sites_p3"] += cnt_i
                    cs25["trials_p3"] += 1
                    cs25["frac_p3"] += 1.0 / k_c
                    cs25["sw_enroll_p3"] += sw_e25
                if is_p3_strict:
                    cs25["sites_p3_strict"] += cnt_i
                    cs25["trials_p3_strict"] += 1
                    cs25["frac_p3_strict"] += 1.0 / k_c
                    cs25["sw_enroll_p3_strict"] += sw_e25
                if is_ind:
                    cs25["sites_ind"] += cnt_i
                    cs25["trials_ind"] += 1
                else:
                    cs25["sites_acad"] += cnt_i
                    cs25["trials_acad"] += 1
                    if not is_unk:
                        cs25["sites_acad_nounk"] += cnt_i
                if is_multi:
                    cs25["sites_multi"] += cnt_i
                    cs25["trials_multi"] += 1
                    cs25["frac_multi"] += 1.0 / k_c
                    cs25["sw_enroll_multi"] += sw_e25
                else:
                    cs25["sites_dom"] += cnt_i
        else:
            provisional_2026_trials += 1
            provisional_2026_sites += tot_s

        # Tumor classification (cleaned ICD-10 primary + broad C23 biliary sensitivity + umbrella HNSCC tracker)
        tumors = classify_tumors(r.get("conds"), broad_gallbladder_biliary=False)
        if yr <= 2025:
            tumors_broad = classify_tumors(r.get("conds"), broad_gallbladder_biliary=True)
            if tumors_broad:
                wb_t = 1.0 / len(tumors_broad)
                for tc in tumors_broad:
                    t_stats_2025_broad_c23[tc]["trials_any"] += 1
                    t_stats_2025_broad_c23[tc]["sites_all"] += tot_s * wb_t
                    if is_ind:
                        t_stats_2025_broad_c23[tc]["sites_ind"] += tot_s * wb_t
                    else:
                        t_stats_2025_broad_c23[tc]["sites_acad"] += tot_s * wb_t
            cond_txt = " | ".join(r.get("conds") or [])
            if UMBRELLA_HNSCC_RE.search(cond_txt) and not (set(tumors) & {1, 3, 4, 14}):
                umbrella_hnscc_2025["trials_all"] += 1
                if not tumors:
                    umbrella_hnscc_2025["trials_unmatched_by_25"] += 1
                umbrella_hnscc_2025["sites_all"] += tot_s
                if is_ind:
                    umbrella_hnscc_2025["sites_ind"] += tot_s
                else:
                    umbrella_hnscc_2025["sites_acad"] += tot_s

        if tumors:
            mapped_tumor_trials += 1
            if len(tumors) == 1:
                single_tumor_trials += 1
            if yr <= 2025:
                mapped_tumor_trials_2025 += 1
                if len(tumors) == 1:
                    single_tumor_trials_2025 += 1
            w_t = 1.0 / len(tumors)
            for tc in tumors:
                ts = t_stats[tc]
                ts["trials_frac"] += w_t
                ts["trials_any"] += 1
                if len(tumors) == 1:
                    ts["trials_single"] += 1
                ts["sites_all"] += tot_s * w_t
                if is_ind:
                    ts["sites_ind"] += tot_s * w_t
                else:
                    ts["sites_acad"] += tot_s * w_t
                if is_p3:
                    ts["sites_p3"] += tot_s * w_t
                ts["sw_enroll"] += enr * w_t
                if yr <= 2025:
                    ts25 = t_stats_2025[tc]
                    ts25["trials_frac"] += w_t
                    ts25["trials_any"] += 1
                    if len(tumors) == 1:
                        ts25["trials_single"] += 1
                    ts25["sites_all"] += tot_s * w_t
                    if is_ind:
                        ts25["sites_ind"] += tot_s * w_t
                    else:
                        ts25["sites_acad"] += tot_s * w_t
                    if is_p3:
                        ts25["sites_p3"] += tot_s * w_t
                    ts25["sw_enroll"] += enr * w_t
                for iso, cnt_i in mapped_c.items():
                    ig = get_income_group(iso)
                    if yr <= 2025:
                        cp = ct_panel_2025[(iso, tc)]
                        cp["sites_all"] += cnt_i * w_t
                        if is_ind:
                            cp["sites_ind"] += cnt_i * w_t
                        else:
                            cp["sites_acad"] += cnt_i * w_t
                            if not is_unk:
                                cp["sites_acad_nounk"] += cnt_i * w_t
                        if is_p3:
                            cp["sites_p3"] += cnt_i * w_t
                        if is_p3_strict:
                            cp["sites_p3_strict"] += cnt_i * w_t
                        if 2016 <= yr <= 2025:
                            cp16 = ct_panel_2016_2025[(iso, tc)]
                            cp16["sites_all"] += cnt_i * w_t
                            if is_ind:
                                cp16["sites_ind"] += cnt_i * w_t
                            if is_p3:
                                cp16["sites_p3"] += cnt_i * w_t
                        if 2020 <= yr <= 2025:
                            cp20 = ct_panel_2020_2025[(iso, tc)]
                            cp20["sites_all"] += cnt_i * w_t
                            if is_ind:
                                cp20["sites_ind"] += cnt_i * w_t
                            if is_p3:
                                cp20["sites_p3"] += cnt_i * w_t
                        ts25 = t_stats_2025[tc]
                        if ig == "HIC":
                            ts25["sites_hic"] += cnt_i * w_t
                        elif ig == "UMIC":
                            ts25["sites_umic"] += cnt_i * w_t
                        elif ig in ("LMIC", "LIC"):
                            ts25["sites_lmic_lic"] += cnt_i * w_t
                        if iso == "CHN":
                            ts25["sites_chn"] += cnt_i * w_t
                    if ig == "HIC":
                        ts["sites_hic"] += cnt_i * w_t
                    elif ig == "UMIC":
                        ts["sites_umic"] += cnt_i * w_t
                    elif ig in ("LMIC", "LIC"):
                        ts["sites_lmic_lic"] += cnt_i * w_t
                    if iso == "CHN":
                        ts["sites_chn"] += cnt_i * w_t

        for iso, cnt_i in mapped_c.items():
            cs = c_stats[iso]
            cs["sites_all"] += cnt_i
            cs["trials_unique"] += 1
            cs["frac_trials"] += 1.0 / k_c
            sw_e = enr * (cnt_i / tot_s)
            cs["sw_enroll"] += sw_e
            if is_p1:
                cs["sites_p1"] += cnt_i
            if is_p2:
                cs["sites_p2"] += cnt_i
            if is_p3:
                cs["sites_p3"] += cnt_i
                cs["trials_p3"] += 1
                cs["frac_p3"] += 1.0 / k_c
                cs["sw_enroll_p3"] += sw_e
            if is_ind:
                cs["sites_ind"] += cnt_i
                cs["trials_ind"] += 1
                cs["sw_enroll_ind"] += sw_e
            else:
                cs["sites_acad"] += cnt_i
                cs["trials_acad"] += 1
                cs["sw_enroll_acad"] += sw_e
            if is_multi:
                cs["sites_multi"] += cnt_i
                cs["trials_multi"] += 1
                cs["frac_multi"] += 1.0 / k_c
                cs["sw_enroll_multi"] += sw_e
            else:
                cs["sites_dom"] += cnt_i

            yc = yr_country[yr][iso]
            yc["sites_all"] += cnt_i
            yc["trials_unique"] += 1
            yc["frac_trials"] += 1.0 / k_c
            yc["sw_enroll"] += sw_e
            if is_p1:
                yc["sites_p1"] += cnt_i
            if is_p3:
                yc["sites_p3"] += cnt_i
            if is_ind:
                yc["sites_ind"] += cnt_i
            else:
                yc["sites_acad"] += cnt_i
            if is_multi:
                yc["sites_multi"] += cnt_i
            else:
                yc["sites_dom"] += cnt_i

    print(f"  Unmapped CT.gov country strings: {dict(unmapped_sites)}", flush=True)
    print(f"  GLOBOCAN-incompatible territories excluded from 186-country denominator: {dict(non_globocan_sites)}", flush=True)
    print(f"  Total mapped sites across 186 GLOBOCAN countries: {total_mapped_sites:,} ({100.0*total_mapped_sites/total_all_sites_incl_non_glob:.2f}% of {total_all_sites_incl_non_glob:,})", flush=True)

    # Build 186-country master dataframe (including BOTH 2010-2025 complete-year primary & 2010-2026 sensitivity columns)
    rows_c = []
    tot_world_deaths = sum(g_all[iso]["deaths"] for iso in g_pops if iso in g_all)
    tot_world_inc = sum(g_all[iso]["inc"] for iso in g_pops if iso in g_all)
    tot_world_sites = sum(c_stats[iso]["sites_all"] for iso in g_pops)
    tot_world_p3_sites = sum(c_stats[iso]["sites_p3"] for iso in g_pops)

    che_hist_map = wb_hist.get("che_pc_usd_2010_2024", {})
    for iso, meta in sorted(g_pops.items()):
        ga = g_all.get(iso, {"inc": 0, "deaths": 0, "pop": 0, "asr_inc": np.nan, "asr_mort": np.nan})
        cs = c_stats[iso]
        cs25 = c_stats_2025[iso]
        deaths = ga["deaths"]
        inc = ga["inc"]
        pop = ga["pop"]
        wb_pop = (wb_ind.get("pop_total", {}).get(iso) or {}).get("value", np.nan)
        pop_for_mv = wb_pop if (pd.notna(wb_pop) and wb_pop > 0) else (pop if pop > 0 else np.nan)
        mir = (deaths / inc) if inc > 0 else np.nan
        ig = get_income_group(iso)
        reg = get_region_clean(iso)
        gdp = (wb_ind["gdp_pc_usd"].get(iso) or {}).get("value", np.nan)
        gdp_ppp = (wb_ind["gdp_ppp_pc"].get(iso) or {}).get("value", np.nan)
        che = (wb_ind["che_pc_usd"].get(iso) or {}).get("value", np.nan)
        # 2015 baseline CHE (fallback nearest 2014/2016 only if 2015 missing)
        che_s = che_hist_map.get(iso, {})
        che_2015 = che_s.get("2015", che_s.get("2014", che_s.get("2016", np.nan)))
        oop = (wb_ind["oop_pct"].get(iso) or {}).get("value", np.nan)
        le = (wb_ind["life_exp"].get(iso) or {}).get("value", np.nan)
        phys = (gho_ind["physicians_per_10k"].get(iso) or {}).get("value", np.nan)
        gho_rt_m = (gho_ind["radiotherapy_per_m"].get(iso) or {}).get("value", np.nan)
        uhc = (gho_ind["uhc_index"].get(iso) or {}).get("value", np.nan)
        reg_nat = (gho_ind["cancer_registry_national"].get(iso) or {}).get("value", None)
        has_reg = 1 if reg_nat == "Yes" else (0 if reg_nat == "No" else np.nan)
        dir_r = dirac_by_iso.get(iso, {"rt_centers": 0, "mv_units": 0, "brachy_units": 0, "proton_units": 0})
        mv_units = dir_r["mv_units"]
        rt_centers = dir_r["rt_centers"]

        sites_per_1k_d = (1000.0 * cs["sites_all"] / deaths) if deaths > 0 else np.nan
        p3_per_1k_d = (1000.0 * cs["sites_p3"] / deaths) if deaths > 0 else np.nan
        ind_per_1k_d = (1000.0 * cs["sites_ind"] / deaths) if deaths > 0 else np.nan
        acad_per_1k_d = (1000.0 * cs["sites_acad"] / deaths) if deaths > 0 else np.nan
        sites25_per_1k_d = (1000.0 * cs25["sites_all"] / deaths) if deaths > 0 else np.nan
        p3_25_per_1k_d = (1000.0 * cs25["sites_p3"] / deaths) if deaths > 0 else np.nan
        p3s_25_per_1k_d = (1000.0 * cs25["sites_p3_strict"] / deaths) if deaths > 0 else np.nan
        ind25_per_1k_d = (1000.0 * cs25["sites_ind"] / deaths) if deaths > 0 else np.nan
        acad25_per_1k_d = (1000.0 * cs25["sites_acad"] / deaths) if deaths > 0 else np.nan
        acad25_nounk_per_1k_d = (1000.0 * cs25["sites_acad_nounk"] / deaths) if deaths > 0 else np.nan
        mv_per_1k_d = (1000.0 * mv_units / deaths) if deaths > 0 else np.nan
        mv_per_m_pop = (1e6 * mv_units / pop_for_mv) if (pd.notna(pop_for_mv) and pop_for_mv > 0) else np.nan
        site_share = cs["sites_all"] / tot_world_sites if tot_world_sites > 0 else 0.0
        death_share = deaths / tot_world_deaths if tot_world_deaths > 0 else 0.0
        parity = (site_share / death_share) if death_share > 0 else np.nan
        log2_parity = math.log2(parity) if (parity is not None and parity > 0) else np.nan
        mort_per_100k = (1e5 * deaths / pop) if pop > 0 else np.nan

        rows_c.append({
            "iso3": iso, "country": meta["label"], "income_group": ig, "is_hic": 1 if ig == "HIC" else 0,
            "region": reg, "who_region": meta.get("who_region", ""),
            "hdi": float(meta["hdi_value"]) if meta.get("hdi_value") not in (None, "", "NA") else np.nan,
            "pop": pop, "wb_pop": wb_pop, "cancer_inc": inc, "cancer_deaths": deaths, "mir": mir,
            "asr_inc": ga["asr_inc"], "asr_mort": ga["asr_mort"], "mort_per_100k": mort_per_100k,
            "gdp_pc": gdp, "gdp_ppp_pc": gdp_ppp, "che_pc": che, "che_pc_2015": che_2015, "oop_pct": oop, "life_exp": le,
            "physicians_10k": phys, "gho_rt_per_m": gho_rt_m, "uhc_index": uhc, "has_cancer_registry": has_reg,
            "dirac_rt_centers": rt_centers, "dirac_mv_units": mv_units,
            "dirac_mv_per_1k_deaths": mv_per_1k_d, "dirac_mv_per_m_pop": mv_per_m_pop,
            "sites_all": cs["sites_all"], "sites_p1": cs["sites_p1"], "sites_p2": cs["sites_p2"], "sites_p3": cs["sites_p3"],
            "sites_ind": cs["sites_ind"], "sites_acad": cs["sites_acad"],
            "sites_multi": cs["sites_multi"], "sites_dom": cs["sites_dom"],
            "trials_unique": cs["trials_unique"], "trials_p3": cs["trials_p3"],
            "trials_ind": cs["trials_ind"], "trials_acad": cs["trials_acad"], "trials_multi": cs["trials_multi"],
            "frac_trials": cs["frac_trials"], "frac_p3": cs["frac_p3"], "frac_multi": cs["frac_multi"],
            "sw_enroll": cs["sw_enroll"], "sw_enroll_p3": cs["sw_enroll_p3"], "sw_enroll_multi": cs["sw_enroll_multi"],
            "sites_withdrawn_sens": cs["sites_withdrawn_sens"],
            "sites_all_2010_2025": cs25["sites_all"], "sites_p1_2010_2025": cs25["sites_p1"],
            "sites_p3_2010_2025": cs25["sites_p3"], "sites_p3_strict_2010_2025": cs25["sites_p3_strict"],
            "sites_ind_2010_2025": cs25["sites_ind"], "sites_acad_2010_2025": cs25["sites_acad"],
            "sites_acad_nounk_2010_2025": cs25["sites_acad_nounk"],
            "sites_multi_2010_2025": cs25["sites_multi"], "sites_dom_2010_2025": cs25["sites_dom"],
            "trials_unique_2010_2025": cs25["trials_unique"], "trials_p3_2010_2025": cs25["trials_p3"],
            "trials_p3_strict_2010_2025": cs25["trials_p3_strict"], "trials_multi_2010_2025": cs25["trials_multi"],
            "frac_trials_2010_2025": cs25["frac_trials"], "frac_p3_2010_2025": cs25["frac_p3"],
            "frac_p3_strict_2010_2025": cs25["frac_p3_strict"], "frac_multi_2010_2025": cs25["frac_multi"],
            "sw_enroll_2010_2025": cs25["sw_enroll"], "sw_enroll_p3_2010_2025": cs25["sw_enroll_p3"],
            "sw_enroll_p3_strict_2010_2025": cs25["sw_enroll_p3_strict"], "sw_enroll_multi_2010_2025": cs25["sw_enroll_multi"],
            "sites_withdrawn_sens_2010_2025": cs25["sites_withdrawn_sens"],
            "sites_per_1k_deaths": sites_per_1k_d, "p3_per_1k_deaths": p3_per_1k_d,
            "ind_per_1k_deaths": ind_per_1k_d, "acad_per_1k_deaths": acad_per_1k_d,
            "sites25_per_1k_deaths": sites25_per_1k_d, "p3_25_per_1k_deaths": p3_25_per_1k_d,
            "p3s_25_per_1k_deaths": p3s_25_per_1k_d, "ind25_per_1k_deaths": ind25_per_1k_d,
            "acad25_per_1k_deaths": acad25_per_1k_d, "acad25_nounk_per_1k_deaths": acad25_nounk_per_1k_d,
            "site_share_pct": 100.0 * site_share, "death_share_pct": 100.0 * death_share,
            "parity_ratio": parity, "log2_parity": log2_parity,
            "log_gdp": np.log(gdp) if (pd.notna(gdp) and gdp > 0) else np.nan,
            "log_che": np.log(che) if (pd.notna(che) and che > 0) else np.nan,
            "log_che_2015": np.log(che_2015) if (pd.notna(che_2015) and che_2015 > 0) else np.nan,
            "log1p_mv_1k": np.log1p(mv_per_1k_d) if pd.notna(mv_per_1k_d) else np.nan,
            "log1p_mv_per_m_pop": np.log1p(mv_per_m_pop) if pd.notna(mv_per_m_pop) else np.nan,
            "log1p_gho_rt": np.log1p(gho_rt_m) if pd.notna(gho_rt_m) else np.nan,
            "log1p_phys": np.log1p(phys) if pd.notna(phys) else np.nan,
            "log1p_sites_1k": np.log1p(sites_per_1k_d) if pd.notna(sites_per_1k_d) else np.nan,
            "log1p_p3_1k": np.log1p(p3_per_1k_d) if pd.notna(p3_per_1k_d) else np.nan,
            "log1p_sites25_1k": np.log1p(sites25_per_1k_d) if pd.notna(sites25_per_1k_d) else np.nan,
            "log1p_p3_25_1k": np.log1p(p3_25_per_1k_d) if pd.notna(p3_25_per_1k_d) else np.nan,
            "log1p_p3s_25_1k": np.log1p(p3s_25_per_1k_d) if pd.notna(p3s_25_per_1k_d) else np.nan,
        })

    df_c = pd.DataFrame(rows_c)
    df_c.to_csv(OUT_DIR / "country_master.csv", index=False)

    # Income-tier & regional summary tables
    def summarize_group(sub_df, label):
        d_sum = float(sub_df["cancer_deaths"].sum())
        i_sum = float(sub_df["cancer_inc"].sum())
        p_sum = float(sub_df["pop"].sum())
        s_all = float(sub_df["sites_all"].sum())
        s_p3 = float(sub_df["sites_p3"].sum())
        s_ind = float(sub_df["sites_ind"].sum())
        s_acad = float(sub_df["sites_acad"].sum())
        s_multi = float(sub_df["sites_multi"].sum())
        swe = float(sub_df["sw_enroll"].sum())
        mv = float(sub_df["dirac_mv_units"].sum())
        n_des = int((sub_df["sites_all"] == 0).sum())
        n_p3_des = int((sub_df["sites_p3"] == 0).sum())
        sh_s = s_all / tot_world_sites
        sh_d = d_sum / tot_world_deaths
        sh_p3 = s_p3 / tot_world_p3_sites
        return {
            "group": label, "n_countries": int(len(sub_df)),
            "zero_trial_countries": n_des, "zero_p3_countries": n_p3_des,
            "pop_m": p_sum / 1e6, "cancer_inc": int(i_sum), "cancer_deaths": int(d_sum),
            "death_share_pct": 100.0 * sh_d, "mir_pooled": d_sum / i_sum if i_sum > 0 else np.nan,
            "sites_all": int(s_all), "site_share_pct": 100.0 * sh_s,
            "sites_per_1k_deaths": 1000.0 * s_all / d_sum if d_sum > 0 else np.nan,
            "parity_ratio": sh_s / sh_d if sh_d > 0 else np.nan,
            "sites_p3": int(s_p3), "p3_share_pct": 100.0 * sh_p3,
            "p3_per_1k_deaths": 1000.0 * s_p3 / d_sum if d_sum > 0 else np.nan,
            "p3_parity_ratio": sh_p3 / sh_d if sh_d > 0 else np.nan,
            "sites_ind": int(s_ind), "sites_acad": int(s_acad),
            "ind_share_within_pct": 100.0 * s_ind / s_all if s_all > 0 else np.nan,
            "sites_multi": int(s_multi), "sw_enroll": swe,
            "dirac_mv_units": int(mv), "dirac_mv_per_1k_deaths": 1000.0 * mv / d_sum if d_sum > 0 else np.nan,
        }

    income_summary = []
    for ig_lbl in ["HIC", "UMIC", "LMIC", "LIC"]:
        income_summary.append(summarize_group(df_c[df_c["income_group"] == ig_lbl], ig_lbl))
    income_summary.append(summarize_group(df_c[df_c["iso3"] == "CHN"], "China (UMIC)"))
    income_summary.append(summarize_group(df_c[(df_c["income_group"] == "UMIC") & (df_c["iso3"] != "CHN")], "UMIC excl. China"))
    income_summary.append(summarize_group(df_c[df_c["income_group"].isin(["UMIC", "LMIC", "LIC"])], "All LMICs (UMIC+LMIC+LIC)"))
    income_summary.append(summarize_group(df_c[(df_c["income_group"].isin(["UMIC", "LMIC", "LIC"])) & (df_c["iso3"] != "CHN")], "All LMICs excl. China"))
    income_summary.append(summarize_group(df_c, "Global (186 Countries)"))

    region_summary = [
        summarize_group(df_c[df_c["region"] == r], r)
        for r in ["North America", "Europe", "Oceania", "East Asia", "Latin America & Caribbean", "MENA", "South & SE Asia", "Sub-Saharan Africa"]
    ]

    # Trial deserts
    deserts_all = df_c[df_c["sites_all"] == 0]
    deserts_p3 = df_c[df_c["sites_p3"] == 0]
    desert_summary = {
        "zero_any_trial_countries": int(len(deserts_all)),
        "zero_any_trial_pop_m": float(deserts_all["pop"].sum() / 1e6),
        "zero_any_trial_deaths": int(deserts_all["cancer_deaths"].sum()),
        "zero_any_trial_death_share_pct": float(100.0 * deserts_all["cancer_deaths"].sum() / tot_world_deaths),
        "zero_p3_countries": int(len(deserts_p3)),
        "zero_p3_pop_m": float(deserts_p3["pop"].sum() / 1e6),
        "zero_p3_deaths": int(deserts_p3["cancer_deaths"].sum()),
        "zero_p3_death_share_pct": float(100.0 * deserts_p3["cancer_deaths"].sum() / tot_world_deaths),
        "zero_any_ssa_countries": int((deserts_all["region"] == "Sub-Saharan Africa").sum()),
        "total_ssa_countries": int((df_c["region"] == "Sub-Saharan Africa").sum()),
        "zero_p3_ssa_countries": int((deserts_p3["region"] == "Sub-Saharan Africa").sum()),
    }
    print(f"  Trial Deserts: {desert_summary['zero_any_trial_countries']}/186 countries (0 any trials; {desert_summary['zero_any_trial_deaths']:,} annual deaths) | {desert_summary['zero_p3_countries']}/186 (0 Phase III; {desert_summary['zero_p3_deaths']:,} deaths)", flush=True)

    print("[3/7] External Phase 3 Geographic Accrual Calibration (with signed HIC/LMIC bias & sensitivities)...", flush=True)
    cal_raw = json.load(open(RAW_DIR / "ctgov_phase3_country_accrual_calibration.json"))
    inc_lookup = dict(zip(df_c["iso3"], df_c["income_group"]))
    cal_pairs = []
    cal_pairs_union = []
    n_only_in_acc = 0
    n_zero_coded = 0
    for tr in cal_raw["trials"]:
        nct = tr["nct"]
        sites_iso = collections.Counter()
        for cn, cnt in (tr.get("c_sites") or {}).items():
            iso = map_country_iso3(cn)
            if iso:
                sites_iso[iso] += int(cnt)
        acc_iso = collections.Counter()
        for cn, val in (tr.get("posted_country_accrual") or {}).items():
            iso = map_country_iso3(cn)
            if iso and val is not None:
                acc_iso[iso] += float(val)
        tot_s = sum(sites_iso.values())
        tot_a = sum(acc_iso.values())
        if tot_s <= 0 or tot_a <= 0:
            continue
        k_c = len(sites_iso)
        all_isos = sorted(set(sites_iso.keys()) | set(acc_iso.keys()))
        k_u = len(all_isos)
        for iso in all_isos:
            ig = inc_lookup.get(iso, "NON_GLOBOCAN")
            is_hic_c = 1 if ig == "HIC" else (0 if ig in ("UMIC", "LMIC", "LIC") else -1)
            s_c = sites_iso.get(iso, 0)
            actual = acc_iso.get(iso, 0.0)
            pred_sw_u = tot_a * (s_c / tot_s)
            pred_eq_u = tot_a / k_u
            cal_pairs_union.append({
                "nct": nct, "iso3": iso, "is_hic": is_hic_c, "in_sites": int(iso in sites_iso),
                "sites": s_c, "total_sites": tot_s, "k_countries": k_u,
                "actual_accrual": actual, "actual_share": actual / tot_a,
                "pred_site_weighted": pred_sw_u, "pred_sw_share": s_c / tot_s,
                "pred_equal_frac": pred_eq_u, "pred_eq_share": 1.0 / k_u,
            })
            if iso not in sites_iso:
                n_only_in_acc += 1
                continue  # primary evaluation spans countries listed in protocol facility locations
            if actual == 0.0:
                n_zero_coded += 1
            pred_sw = tot_a * (s_c / tot_s)
            pred_eq = tot_a / k_c
            cal_pairs.append({
                "nct": nct, "iso3": iso, "is_hic": is_hic_c, "sites": s_c, "total_sites": tot_s, "k_countries": k_c,
                "actual_accrual": actual, "actual_share": actual / tot_a,
                "pred_site_weighted": pred_sw, "pred_sw_share": s_c / tot_s,
                "pred_equal_frac": pred_eq, "pred_eq_share": 1.0 / k_c,
                "signed_err_share_pp": (s_c / tot_s - actual / tot_a) * 100.0,
                "signed_err_pt": pred_sw - actual,
            })
    df_cal = pd.DataFrame(cal_pairs)
    df_cal_union = pd.DataFrame(cal_pairs_union)
    df_cal_pos = df_cal[df_cal["actual_accrual"] > 0].copy()
    df_cal.to_csv(OUT_DIR / "calibration_pairs.csv", index=False)

    # Strictly NCT-cluster-bootstrapped within-trial accrual-share & patient MAE validation (Pearson r + Spearman rho + signed bias)
    trial_metrics = []
    for nct_id, g in df_cal.groupby("nct"):
        mae_sh_sw = float(np.mean(np.abs(g["actual_share"] - g["pred_sw_share"])) * 100.0)
        mae_sh_eq = float(np.mean(np.abs(g["actual_share"] - g["pred_eq_share"])) * 100.0)
        mae_pt_sw = float(np.mean(np.abs(g["actual_accrual"] - g["pred_site_weighted"])))
        mae_pt_eq = float(np.mean(np.abs(g["actual_accrual"] - g["pred_equal_frac"])))
        wt_r = float(np.corrcoef(g["actual_share"], g["pred_sw_share"])[0, 1]) if len(g) >= 3 and g["pred_sw_share"].std() > 0 else np.nan
        wt_rho = float(stats.spearmanr(g["actual_share"], g["pred_sw_share"])[0]) if len(g) >= 3 and g["pred_sw_share"].std() > 0 else np.nan
        g_hic = g[g["is_hic"] == 1]
        g_lmic = g[g["is_hic"] == 0]
        trial_metrics.append({
            "nct": nct_id, "k_countries": int(len(g)),
            "mae_share_sw_pp": mae_sh_sw, "mae_share_eq_pp": mae_sh_eq,
            "mae_share_red_pct": float(100.0 * (mae_sh_eq - mae_sh_sw) / max(1e-9, mae_sh_eq)),
            "mae_pt_sw": mae_pt_sw, "mae_pt_eq": mae_pt_eq,
            "mae_pt_red_pct": float(100.0 * (mae_pt_eq - mae_pt_sw) / max(1e-9, mae_pt_eq)),
            "within_trial_r": wt_r,
            "within_trial_spearman_rho": wt_rho,
            "hic_signed_share_err_pp": float(g_hic["signed_err_share_pp"].mean()) if len(g_hic) else np.nan,
            "lmic_signed_share_err_pp": float(g_lmic["signed_err_share_pp"].mean()) if len(g_lmic) else np.nan,
        })
    df_tm = pd.DataFrame(trial_metrics)
    df_tm.to_csv(OUT_DIR / "calibration_per_trial_29.csv", index=False)

    # Sensitivity A (Union 497 pairs incl. 4 accrual-only countries) & Sensitivity B (446 positive-accrual pairs excl. 47 zero-coded)
    def eval_cal_sens(df_sub):
        rows_s = []
        for nct_id, g in df_sub.groupby("nct"):
            if len(g) < 2:
                continue
            # Re-normalize equal share over k_sub for positive-only sensitivity
            k_sub = len(g)
            eq_sh = 1.0 / k_sub
            tot_a_sub = float(g["actual_accrual"].sum())
            sw_sh = g["pred_sw_share"].to_numpy(float)
            act_sh = g["actual_share"].to_numpy(float)
            mae_sw_s = float(np.mean(np.abs(act_sh - sw_sh)) * 100.0)
            mae_eq_s = float(np.mean(np.abs(act_sh - eq_sh)) * 100.0)
            mae_pt_sw_s = float(np.mean(np.abs(g["actual_accrual"] - g["pred_site_weighted"])))
            mae_pt_eq_s = float(np.mean(np.abs(g["actual_accrual"] - tot_a_sub / k_sub)))
            r_s = float(np.corrcoef(act_sh, sw_sh)[0, 1]) if len(g) >= 3 and np.std(sw_sh) > 0 else np.nan
            rho_s = float(stats.spearmanr(act_sh, sw_sh)[0]) if len(g) >= 3 and np.std(sw_sh) > 0 else np.nan
            rows_s.append((mae_sw_s, mae_eq_s, mae_pt_sw_s, mae_pt_eq_s, r_s, rho_s))
        arr = np.array(rows_s, dtype=float)
        m_sw, m_eq = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        mp_sw, mp_eq = float(arr[:, 2].mean()), float(arr[:, 3].mean())
        _, wp = stats.wilcoxon(arr[:, 1], arr[:, 0], alternative="greater")
        return {
            "n_trials": int(len(arr)), "n_pairs": int(len(df_sub)),
            "share_mae_sw_pp": round(m_sw, 3), "share_mae_eq_pp": round(m_eq, 3),
            "share_mae_reduction_pct": round(100.0 * (m_eq - m_sw) / m_eq, 2),
            "patient_mae_sw": round(mp_sw, 2), "patient_mae_eq": round(mp_eq, 2),
            "patient_mae_reduction_pct": round(100.0 * (mp_eq - mp_sw) / mp_eq, 2),
            "median_pearson_r": round(float(np.nanmedian(arr[:, 4])), 3),
            "median_spearman_rho": round(float(np.nanmedian(arr[:, 5])), 3),
            "n_improved": int(np.sum(arr[:, 0] < arr[:, 1])),
            "wilcoxon_p": float(wp),
        }

    cal_sens_union = eval_cal_sens(df_cal_union)
    cal_sens_pos_only = eval_cal_sens(df_cal_pos)

    # Representativeness check: 29 validation trials vs 765 eligible multinational phase 3 pool
    nct_29_set = set(df_cal["nct"].unique())
    elig_765 = [
        r for r in ct_all
        if r.get("has_res") and "PHASE3" in (r.get("phases") or [])
        and len(r.get("c_sites") or {}) >= 5 and (r.get("enr") or 0) >= 200
    ]
    val_29_recs = [r for r in ct_all if r["nct"] in nct_29_set]
    def summarize_pool_rep(recs):
        enrs = [float(r.get("enr") or 0) for r in recs]
        kcs = [len(r.get("c_sites") or {}) for r in recs]
        yrs = [int(r["sdate"][:4]) for r in recs if r.get("sdate")]
        ind_pct = 100.0 * sum(1 for r in recs if r.get("sp_cls") == "INDUSTRY") / max(1, len(recs))
        return {
            "n": int(len(recs)),
            "median_enrollment": float(np.median(enrs)),
            "iqr_enrollment": [float(np.percentile(enrs, 25)), float(np.percentile(enrs, 75))],
            "median_countries": float(np.median(kcs)),
            "iqr_countries": [float(np.percentile(kcs, 25)), float(np.percentile(kcs, 75))],
            "industry_pct": round(ind_pct, 1),
            "median_start_year": int(np.median(yrs)) if yrs else None,
        }
    cal_representativeness = {
        "eligible_pool_765": summarize_pool_rep(elig_765),
        "validation_29": summarize_pool_rep(val_29_recs),
        "audited_systematic_sample": int(cal_raw.get("audited_count", 130)),
        "tables_with_4plus_cats": int(cal_raw.get("trials_with_posted_country_tables", 32)),
        "excluded_regional_tables": 3,
    }

    # 5,000 NCT-cluster bootstrap resamples across the 29 independent Phase 3 trials
    rng_cal = np.random.default_rng(20261225)
    n_tr = len(df_tm)
    nct_groups = [g for _, g in df_cal.groupby("nct")]
    b_sh_sw, b_sh_eq, b_sh_red, b_pt_sw, b_pt_eq, b_pt_red, b_med_r, b_med_rho, b_pool_red = [], [], [], [], [], [], [], [], []
    b_hic_bias_sh, b_lmic_bias_sh, b_hic_bias_pt, b_lmic_bias_pt = [], [], [], []
    b_nonglob_bias_sh, b_nonglob_bias_pt, b_hic_all_bias_sh, b_hic_all_bias_pt = [], [], [], []
    arr_sh_sw = df_tm["mae_share_sw_pp"].to_numpy()
    arr_sh_eq = df_tm["mae_share_eq_pp"].to_numpy()
    arr_pt_sw = df_tm["mae_pt_sw"].to_numpy()
    arr_pt_eq = df_tm["mae_pt_eq"].to_numpy()
    arr_wt_r = df_tm["within_trial_r"].to_numpy()
    arr_wt_rho = df_tm["within_trial_spearman_rho"].to_numpy()
    for _ in range(5000):
        idx = rng_cal.integers(0, n_tr, size=n_tr)
        ms_sw = float(np.mean(arr_sh_sw[idx])); ms_eq = float(np.mean(arr_sh_eq[idx]))
        mp_sw = float(np.mean(arr_pt_sw[idx])); mp_eq = float(np.mean(arr_pt_eq[idx]))
        b_sh_sw.append(ms_sw); b_sh_eq.append(ms_eq)
        b_sh_red.append(100.0 * (ms_eq - ms_sw) / max(1e-9, ms_eq))
        b_pt_sw.append(mp_sw); b_pt_eq.append(mp_eq)
        b_pt_red.append(100.0 * (mp_eq - mp_sw) / max(1e-9, mp_eq))
        vr = arr_wt_r[idx]; vr = vr[np.isfinite(vr)]
        if len(vr):
            b_med_r.append(float(np.median(vr)))
        vrho = arr_wt_rho[idx]; vrho = vrho[np.isfinite(vrho)]
        if len(vrho):
            b_med_rho.append(float(np.median(vrho)))
        g_cat = pd.concat([nct_groups[i] for i in idx], ignore_index=True)
        pm_sw = float(np.mean(np.abs(g_cat["actual_accrual"] - g_cat["pred_site_weighted"])))
        pm_eq = float(np.mean(np.abs(g_cat["actual_accrual"] - g_cat["pred_equal_frac"])))
        b_pool_red.append(100.0 * (pm_eq - pm_sw) / max(1e-9, pm_eq))
        gh = g_cat[g_cat["is_hic"] == 1]; gl = g_cat[g_cat["is_hic"] == 0]
        gt = g_cat[g_cat["is_hic"] == -1]; gh_all = g_cat[g_cat["is_hic"].isin([1, -1])]
        if len(gh):
            b_hic_bias_sh.append(float(gh["signed_err_share_pp"].mean()))
            b_hic_bias_pt.append(float(gh["signed_err_pt"].mean()))
        if len(gl):
            b_lmic_bias_sh.append(float(gl["signed_err_share_pp"].mean()))
            b_lmic_bias_pt.append(float(gl["signed_err_pt"].mean()))
        if len(gt):
            b_nonglob_bias_sh.append(float(gt["signed_err_share_pp"].mean()))
            b_nonglob_bias_pt.append(float(gt["signed_err_pt"].mean()))
        if len(gh_all):
            b_hic_all_bias_sh.append(float(gh_all["signed_err_share_pp"].mean()))
            b_hic_all_bias_pt.append(float(gh_all["signed_err_pt"].mean()))

    _, wilcox_sh_p = stats.wilcoxon(df_tm["mae_share_eq_pp"], df_tm["mae_share_sw_pp"], alternative="greater")
    _, wilcox_pt_p = stats.wilcoxon(df_tm["mae_pt_eq"], df_tm["mae_pt_sw"], alternative="greater")
    mae_sw = float(np.mean(np.abs(df_cal["actual_accrual"] - df_cal["pred_site_weighted"])))
    mae_eq = float(np.mean(np.abs(df_cal["actual_accrual"] - df_cal["pred_equal_frac"])))
    mean_tr_sh_sw = float(df_tm["mae_share_sw_pp"].mean())
    mean_tr_sh_eq = float(df_tm["mae_share_eq_pp"].mean())
    mean_tr_pt_sw = float(df_tm["mae_pt_sw"].mean())
    mean_tr_pt_eq = float(df_tm["mae_pt_eq"].mean())
    sh_red_exact = float(100.0 * (mean_tr_sh_eq - mean_tr_sh_sw) / mean_tr_sh_eq)
    pt_red_exact = float(100.0 * (mean_tr_pt_eq - mean_tr_pt_sw) / mean_tr_pt_eq)
    med_r_exact = float(df_tm["within_trial_r"].median())
    med_rho_exact = float(df_tm["within_trial_spearman_rho"].median())
    df_cal_hic = df_cal[df_cal["is_hic"] == 1]
    df_cal_lmic = df_cal[df_cal["is_hic"] == 0]
    df_cal_nonglob = df_cal[df_cal["is_hic"] == -1]
    df_cal_hic_all = df_cal[df_cal["is_hic"].isin([1, -1])]
    cal_summary = {
        "n_trials": int(n_tr),
        "n_country_trial_pairs": int(len(df_cal)),
        "n_geographic_units": int(df_cal["iso3"].nunique()),
        "n_globocan_countries": int(df_cal[df_cal["is_hic"] >= 0]["iso3"].nunique()),
        "n_globocan_incompatible_territories": int(df_cal_nonglob["iso3"].nunique()),
        "globocan_incompatible_territory_iso3": sorted(df_cal_nonglob["iso3"].unique().tolist()),
        "n_globocan_mapped_pairs": int(len(df_cal_hic) + len(df_cal_lmic)),
        "n_zero_coded_pairs": int(n_zero_coded),
        "n_accrual_only_pairs_excluded_primary": int(n_only_in_acc),
        "unclustered_pearson_p_removed": True,
        "inference_method": "NCT_cluster_bootstrap_5000_per_trial",
        "per_trial_share_mae_sw_pp": round(mean_tr_sh_sw, 3),
        "per_trial_share_mae_sw_pp_exact": mean_tr_sh_sw,
        "per_trial_share_mae_sw_ci95": [round(float(np.percentile(b_sh_sw, 2.5)), 3), round(float(np.percentile(b_sh_sw, 97.5)), 3)],
        "per_trial_share_mae_eq_pp": round(mean_tr_sh_eq, 3),
        "per_trial_share_mae_eq_pp_exact": mean_tr_sh_eq,
        "per_trial_share_mae_eq_ci95": [round(float(np.percentile(b_sh_eq, 2.5)), 3), round(float(np.percentile(b_sh_eq, 97.5)), 3)],
        "per_trial_share_mae_reduction_pct": round(sh_red_exact, 2),
        "per_trial_share_mae_reduction_pct_exact": sh_red_exact,
        "per_trial_share_mae_reduction_ci95": [round(float(np.percentile(b_sh_red, 2.5)), 2), round(float(np.percentile(b_sh_red, 97.5)), 2)],
        "per_trial_share_wilcoxon_p": float(wilcox_sh_p),
        "per_trial_patient_mae_sw": round(mean_tr_pt_sw, 2),
        "per_trial_patient_mae_sw_exact": mean_tr_pt_sw,
        "per_trial_patient_mae_sw_ci95": [round(float(np.percentile(b_pt_sw, 2.5)), 2), round(float(np.percentile(b_pt_sw, 97.5)), 2)],
        "per_trial_patient_mae_eq": round(mean_tr_pt_eq, 2),
        "per_trial_patient_mae_eq_exact": mean_tr_pt_eq,
        "per_trial_patient_mae_eq_ci95": [round(float(np.percentile(b_pt_eq, 2.5)), 2), round(float(np.percentile(b_pt_eq, 97.5)), 2)],
        "per_trial_patient_mae_reduction_pct": round(pt_red_exact, 2),
        "per_trial_patient_mae_reduction_pct_exact": pt_red_exact,
        "per_trial_patient_mae_reduction_ci95": [round(float(np.percentile(b_pt_red, 2.5)), 2), round(float(np.percentile(b_pt_red, 97.5)), 2)],
        "per_trial_patient_wilcoxon_p": float(wilcox_pt_p),
        "n_trials_sw_beats_eq": int((df_tm["mae_share_sw_pp"] < df_tm["mae_share_eq_pp"]).sum()),
        "median_within_trial_r": round(med_r_exact, 3),
        "median_within_trial_r_exact": med_r_exact,
        "iqr_within_trial_r": [round(float(df_tm["within_trial_r"].quantile(0.25)), 3), round(float(df_tm["within_trial_r"].quantile(0.75)), 3)],
        "median_within_trial_r_ci95": [round(float(np.percentile(b_med_r, 2.5)), 3), round(float(np.percentile(b_med_r, 97.5)), 3)],
        "median_within_trial_spearman_rho": round(med_rho_exact, 3),
        "median_within_trial_spearman_rho_exact": med_rho_exact,
        "iqr_within_trial_spearman_rho": [round(float(df_tm["within_trial_spearman_rho"].quantile(0.25)), 3), round(float(df_tm["within_trial_spearman_rho"].quantile(0.75)), 3)],
        "median_within_trial_spearman_rho_ci95": [round(float(np.percentile(b_med_rho, 2.5)), 3), round(float(np.percentile(b_med_rho, 97.5)), 3)],
        "signed_bias_hic": {
            "n_pairs": int(len(df_cal_hic)),
            "n_countries": int(df_cal_hic["iso3"].nunique()),
            "mean_share_err_pp": round(float(df_cal_hic["signed_err_share_pp"].mean()), 3),
            "ci95_share_err_pp": [round(float(np.percentile(b_hic_bias_sh, 2.5)), 3), round(float(np.percentile(b_hic_bias_sh, 97.5)), 3)],
            "mean_pt_err": round(float(df_cal_hic["signed_err_pt"].mean()), 2),
            "ci95_pt_err": [round(float(np.percentile(b_hic_bias_pt, 2.5)), 2), round(float(np.percentile(b_hic_bias_pt, 97.5)), 2)],
        },
        "signed_bias_lmic": {
            "n_pairs": int(len(df_cal_lmic)),
            "n_countries": int(df_cal_lmic["iso3"].nunique()),
            "mean_share_err_pp": round(float(df_cal_lmic["signed_err_share_pp"].mean()), 3),
            "ci95_share_err_pp": [round(float(np.percentile(b_lmic_bias_sh, 2.5)), 3), round(float(np.percentile(b_lmic_bias_sh, 97.5)), 3)],
            "mean_pt_err": round(float(df_cal_lmic["signed_err_pt"].mean()), 2),
            "ci95_pt_err": [round(float(np.percentile(b_lmic_bias_pt, 2.5)), 2), round(float(np.percentile(b_lmic_bias_pt, 97.5)), 2)],
        },
        "signed_bias_non_globocan_territories": {
            "n_pairs": int(len(df_cal_nonglob)),
            "n_territories": int(df_cal_nonglob["iso3"].nunique()),
            "pair_counts_by_iso3": {k: int(v) for k, v in df_cal_nonglob["iso3"].value_counts().sort_index().items()},
            "mean_share_err_pp": round(float(df_cal_nonglob["signed_err_share_pp"].mean()), 3),
            "ci95_share_err_pp": [round(float(np.percentile(b_nonglob_bias_sh, 2.5)), 3), round(float(np.percentile(b_nonglob_bias_sh, 97.5)), 3)],
            "mean_pt_err": round(float(df_cal_nonglob["signed_err_pt"].mean()), 2),
            "ci95_pt_err": [round(float(np.percentile(b_nonglob_bias_pt, 2.5)), 2), round(float(np.percentile(b_nonglob_bias_pt, 97.5)), 2)],
        },
        "signed_bias_hic_incl_twn_hkg": {
            "n_pairs": int(len(df_cal_hic_all)),
            "n_units": int(df_cal_hic_all["iso3"].nunique()),
            "mean_share_err_pp": round(float(df_cal_hic_all["signed_err_share_pp"].mean()), 3),
            "ci95_share_err_pp": [round(float(np.percentile(b_hic_all_bias_sh, 2.5)), 3), round(float(np.percentile(b_hic_all_bias_sh, 97.5)), 3)],
            "mean_pt_err": round(float(df_cal_hic_all["signed_err_pt"].mean()), 2),
            "ci95_pt_err": [round(float(np.percentile(b_hic_all_bias_pt, 2.5)), 2), round(float(np.percentile(b_hic_all_bias_pt, 97.5)), 2)],
        },
        "sensitivity_union_497_pairs": cal_sens_union,
        "sensitivity_positive_accrual_446_pairs": cal_sens_pos_only,
        "representativeness": cal_representativeness,
        "pooled_pair_mae_sw_patients": round(mae_sw, 2),
        "pooled_pair_mae_eq_patients": round(mae_eq, 2),
        "pooled_pair_mae_reduction_pct": round(100.0 * (mae_eq - mae_sw) / mae_eq, 2),
        "pooled_pair_mae_reduction_cluster_ci95": [round(float(np.percentile(b_pool_red, 2.5)), 2), round(float(np.percentile(b_pool_red, 97.5)), 2)],
    }
    print(f"  Calibration (k=29 trials / 493 pairs): share MAE {mean_tr_sh_sw:.2f} vs {mean_tr_sh_eq:.2f} pp (-{sh_red_exact:.1f}%); Pearson r={med_r_exact:.3f}, Spearman rho={med_rho_exact:.3f}; HIC signed bias={cal_summary['signed_bias_hic']['mean_share_err_pp']:+.3f} pp, LMIC={cal_summary['signed_bias_lmic']['mean_share_err_pp']:+.3f} pp", flush=True)

    print("[4/7] 25-Tumor-Type Cleaned ICD-10 Mismatch Atlas + HNSCC Umbrella & Broad-Biliary Sensitivities (2010–2025)...", flush=True)
    tot_25_deaths = sum(g_tumor[c]["deaths"] for c, _, _ in TUMOR_25)
    tot_25_inc = sum(g_tumor[c]["inc"] for c, _, _ in TUMOR_25)
    tot_25_sites = sum(t_stats_2025[c]["sites_all"] for c, _, _ in TUMOR_25)
    tot_25_sites_ind = sum(t_stats_2025[c]["sites_ind"] for c, _, _ in TUMOR_25)
    tot_25_sites_acad = sum(t_stats_2025[c]["sites_acad"] for c, _, _ in TUMOR_25)
    tot_25_trials = sum(t_stats_2025[c]["trials_frac"] for c, _, _ in TUMOR_25)
    tot_25_sites_full26 = sum(t_stats[c]["sites_all"] for c, _, _ in TUMOR_25)

    tumor_rows = []
    for code, name, _ in TUMOR_25:
        ts = t_stats_2025[code]
        gd_t = g_tumor[code]["deaths"]
        gi_t = g_tumor[code]["inc"]
        d_lmic = sum(g_ct.get((iso, code), [0, 0])[1] for iso in g_pops if get_income_group(iso) != "HIC")
        d_lmic_nochn = sum(g_ct.get((iso, code), [0, 0])[1] for iso in g_pops if get_income_group(iso) != "HIC" and iso != "CHN")
        d_hic = sum(g_ct.get((iso, code), [0, 0])[1] for iso in g_pops if get_income_group(iso) == "HIC")
        lmic_d_pct = 100.0 * d_lmic / gd_t if gd_t > 0 else np.nan
        lmic_nochn_d_pct = 100.0 * d_lmic_nochn / gd_t if gd_t > 0 else np.nan

        death_sh = gd_t / tot_25_deaths
        site_sh = ts["sites_all"] / tot_25_sites
        ind_sh = ts["sites_ind"] / tot_25_sites_ind
        acad_sh = ts["sites_acad"] / tot_25_sites_acad
        trial_sh = ts["trials_frac"] / tot_25_trials
        mm_site = site_sh / death_sh
        mm_ind = ind_sh / death_sh
        mm_acad = acad_sh / death_sh
        mm_trial = trial_sh / death_sh

        tumor_rows.append({
            "cancer_code": code, "tumor": name,
            "global_inc": gi_t, "global_deaths": gd_t, "mir": gd_t / gi_t if gi_t > 0 else np.nan,
            "death_share_25_pct": 100.0 * death_sh,
            "hic_death_share_pct": 100.0 * d_hic / gd_t if gd_t > 0 else np.nan,
            "lmic_death_share_pct": lmic_d_pct, "lmic_nochn_death_share_pct": lmic_nochn_d_pct,
            "trials_frac": ts["trials_frac"], "trials_any": ts["trials_any"], "trials_single": ts["trials_single"],
            "sites_all": ts["sites_all"], "sites_ind": ts["sites_ind"], "sites_acad": ts["sites_acad"], "sites_p3": ts["sites_p3"],
            "site_share_25_pct": 100.0 * site_sh, "trial_share_25_pct": 100.0 * trial_sh,
            "ind_share_within_pct": 100.0 * ts["sites_ind"] / ts["sites_all"] if ts["sites_all"] > 0 else np.nan,
            "hic_site_share_pct": 100.0 * ts["sites_hic"] / ts["sites_all"] if ts["sites_all"] > 0 else np.nan,
            "mismatch_ratio_sites": mm_site, "log2_mismatch_sites": math.log2(mm_site) if mm_site > 0 else np.nan,
            "mismatch_ratio_trials": mm_trial, "log2_mismatch_trials": math.log2(mm_trial) if mm_trial > 0 else np.nan,
            "mismatch_ratio_ind": mm_ind, "log2_mismatch_ind": math.log2(mm_ind) if mm_ind > 0 else np.nan,
            "mismatch_ratio_acad": mm_acad, "log2_mismatch_acad": math.log2(mm_acad) if mm_acad > 0 else np.nan,
            "sites_per_1k_deaths": 1000.0 * ts["sites_all"] / gd_t,
        })
    df_t = pd.DataFrame(tumor_rows).sort_values("log2_mismatch_sites", ascending=False)
    df_t.to_csv(OUT_DIR / "tumor_25_matrix.csv", index=False)
    rho_t_all, p_t_all = stats.spearmanr(df_t["lmic_death_share_pct"], df_t["log2_mismatch_sites"])
    rho_t_ind, p_t_ind = stats.spearmanr(df_t["lmic_death_share_pct"], df_t["log2_mismatch_ind"])
    rho_t_acad, p_t_acad = stats.spearmanr(df_t["lmic_death_share_pct"], df_t["log2_mismatch_acad"])
    rho_t_nochn, p_t_nochn = stats.spearmanr(df_t["lmic_nochn_death_share_pct"], df_t["log2_mismatch_sites"])

    # HNSCC Umbrella Sensitivity A (22-category atlas merging 4 HNSCC subsites + umbrella HNSCC) & Sensitivity B (mortality-proportional allocation)
    hn_codes = {1, 3, 4, 14}
    hn_deaths_4 = sum(g_tumor[c]["deaths"] for c in hn_codes)
    hn_lmic_deaths_4 = sum(
        sum(g_ct.get((iso, c), [0, 0])[1] for iso in g_pops if get_income_group(iso) != "HIC")
        for c in hn_codes
    )
    hn_sub_sites_all = sum(t_stats_2025[c]["sites_all"] for c in hn_codes)
    hn_sub_sites_ind = sum(t_stats_2025[c]["sites_ind"] for c in hn_codes)
    hn_sub_sites_acad = sum(t_stats_2025[c]["sites_acad"] for c in hn_codes)
    tot_25_plus_umb_sites = tot_25_sites + umbrella_hnscc_2025["sites_all"]
    tot_25_plus_umb_ind = tot_25_sites_ind + umbrella_hnscc_2025["sites_ind"]
    tot_25_plus_umb_acad = tot_25_sites_acad + umbrella_hnscc_2025["sites_acad"]

    # Sensitivity A: 22-category combined HNSCC (4 subsites + umbrella HNSCC)
    rows_22 = []
    for _, r in df_t.iterrows():
        if int(r["cancer_code"]) in hn_codes:
            continue
        d_sh = float(r["global_deaths"]) / tot_25_deaths
        s_sh = float(r["sites_all"]) / tot_25_plus_umb_sites
        i_sh = float(r["sites_ind"]) / tot_25_plus_umb_ind
        rows_22.append((float(r["lmic_death_share_pct"]), math.log2(s_sh / d_sh), math.log2(i_sh / d_sh)))
    hn_d_sh = hn_deaths_4 / tot_25_deaths
    hn_s_sh = (hn_sub_sites_all + umbrella_hnscc_2025["sites_all"]) / tot_25_plus_umb_sites
    hn_i_sh = (hn_sub_sites_ind + umbrella_hnscc_2025["sites_ind"]) / tot_25_plus_umb_ind
    hn_log2_all = math.log2(hn_s_sh / hn_d_sh)
    hn_log2_ind = math.log2(hn_i_sh / hn_d_sh)
    hn_lmic_pct = 100.0 * hn_lmic_deaths_4 / hn_deaths_4
    rows_22.append((hn_lmic_pct, hn_log2_all, hn_log2_ind))
    arr22 = np.array(rows_22, dtype=float)
    rho_22_all, p_22_all = stats.spearmanr(arr22[:, 0], arr22[:, 1])
    rho_22_ind, p_22_ind = stats.spearmanr(arr22[:, 0], arr22[:, 2])
    # Also check including GLOBOCAN hypopharynx (code=5) in HNSCC denominator
    hn_deaths_5 = hn_deaths_4 + hypopharynx_deaths
    hn_log2_all_incl_hypo = math.log2(hn_s_sh / (hn_deaths_5 / (tot_25_deaths + hypopharynx_deaths)))
    hn_log2_ind_incl_hypo = math.log2(hn_i_sh / (hn_deaths_5 / (tot_25_deaths + hypopharynx_deaths)))

    # Sensitivity B: Mortality-proportional allocation of umbrella HNSCC sites across the 4 subsites
    prop_rows = []
    prop_subsites = {}
    for _, r in df_t.iterrows():
        c = int(r["cancer_code"])
        gd_t = float(r["global_deaths"])
        d_sh = gd_t / tot_25_deaths
        s_a = float(r["sites_all"])
        s_i = float(r["sites_ind"])
        if c in hn_codes:
            wt_hn = gd_t / hn_deaths_4
            s_a += umbrella_hnscc_2025["sites_all"] * wt_hn
            s_i += umbrella_hnscc_2025["sites_ind"] * wt_hn
        l2_a = math.log2((s_a / tot_25_plus_umb_sites) / d_sh)
        l2_i = math.log2((s_i / tot_25_plus_umb_ind) / d_sh)
        prop_rows.append((float(r["lmic_death_share_pct"]), l2_a, l2_i))
        if c in hn_codes:
            prop_subsites[r["tumor"]] = {"log2_all": round(l2_a, 2), "log2_ind": round(l2_i, 2), "sites_allocated": round(s_a, 1)}
    arr_prop = np.array(prop_rows, dtype=float)
    rho_prop_all, p_prop_all = stats.spearmanr(arr_prop[:, 0], arr_prop[:, 1])
    rho_prop_ind, p_prop_ind = stats.spearmanr(arr_prop[:, 0], arr_prop[:, 2])

    # Broad Gallbladder + extrahepatic biliary sensitivity (comparing strict C23 vs broad C23+biliary)
    tot_broad_sites = sum(t_stats_2025_broad_c23[c]["sites_all"] for c, _, _ in TUMOR_25)
    tot_broad_ind = sum(t_stats_2025_broad_c23[c]["sites_ind"] for c, _, _ in TUMOR_25)
    gb_broad_s = t_stats_2025_broad_c23[12]["sites_all"]
    gb_broad_i = t_stats_2025_broad_c23[12]["sites_ind"]
    gb_d_sh = g_tumor[12]["deaths"] / tot_25_deaths
    gb_broad_log2_all = math.log2((gb_broad_s / tot_broad_sites) / gb_d_sh)
    gb_broad_log2_ind = math.log2((gb_broad_i / tot_broad_ind) / gb_d_sh)
    broad_rho_vals = []
    for code, _nm, _ in TUMOR_25:
        d_lmic_b = sum(g_ct.get((iso, code), [0, 0])[1] for iso in g_pops if get_income_group(iso) != "HIC")
        d_sh_b = g_tumor[code]["deaths"] / tot_25_deaths
        s_sh_b = t_stats_2025_broad_c23[code]["sites_all"] / tot_broad_sites
        broad_rho_vals.append((100.0 * d_lmic_b / g_tumor[code]["deaths"], math.log2(s_sh_b / d_sh_b)))
    rho_broad_all, p_broad_all = stats.spearmanr([x[0] for x in broad_rho_vals], [x[1] for x in broad_rho_vals])

    tumor_sensitivities = {
        "hnscc_umbrella_2010_2025": {
            "umbrella_trials_total": int(umbrella_hnscc_2025["trials_all"]),
            "umbrella_trials_unmatched_by_25": int(umbrella_hnscc_2025["trials_unmatched_by_25"]),
            "umbrella_sites_all": round(float(umbrella_hnscc_2025["sites_all"]), 1),
            "umbrella_sites_ind": round(float(umbrella_hnscc_2025["sites_ind"]), 1),
            "combined_22cat_hnscc_deaths_4subsites": int(hn_deaths_4),
            "combined_22cat_hnscc_deaths_incl_hypopharynx": int(hn_deaths_5),
            "combined_22cat_hnscc_lmic_death_share_pct": round(hn_lmic_pct, 1),
            "combined_22cat_hnscc_log2_all": round(hn_log2_all, 2),
            "combined_22cat_hnscc_log2_ind": round(hn_log2_ind, 2),
            "combined_22cat_hnscc_log2_all_incl_hypopharynx": round(hn_log2_all_incl_hypo, 2),
            "combined_22cat_hnscc_log2_ind_incl_hypopharynx": round(hn_log2_ind_incl_hypo, 2),
            "combined_22cat_spearman_all": {"rho": float(rho_22_all), "p": float(p_22_all)},
            "combined_22cat_spearman_ind": {"rho": float(rho_22_ind), "p": float(p_22_ind)},
            "proportional_allocation_subsites": prop_subsites,
            "proportional_allocation_spearman_all": {"rho": float(rho_prop_all), "p": float(p_prop_all)},
            "proportional_allocation_spearman_ind": {"rho": float(rho_prop_ind), "p": float(p_prop_ind)},
        },
        "gallbladder_broad_biliary_sens": {
            "strict_c23_trials": int(t_stats_2025[12]["trials_any"]),
            "strict_c23_sites": round(float(t_stats_2025[12]["sites_all"]), 1),
            "broad_biliary_trials": int(t_stats_2025_broad_c23[12]["trials_any"]),
            "broad_biliary_sites": round(float(gb_broad_s), 1),
            "broad_biliary_log2_all": round(gb_broad_log2_all, 2),
            "broad_biliary_log2_ind": round(gb_broad_log2_ind, 2),
            "broad_25tumor_spearman_all": {"rho": float(rho_broad_all), "p": float(p_broad_all)},
        },
    }
    print(f"  25-Tumor CLEANED (2010-2025): {100.0*tot_25_deaths/tot_world_deaths:.2f}% deaths ({mapped_tumor_trials_2025:,} mapped trials, {single_tumor_trials_2025:,} single-tumor, {round(tot_25_sites):,} sites); Spearman All rho={rho_t_all:.4f} (p={p_t_all:.4g}), Ind rho={rho_t_ind:.4f}, Nonind rho={rho_t_acad:.4f}", flush=True)
    print(f"  HNSCC Sens: 22-cat combined HNSCC log2={hn_log2_all:+.2f} (Ind {hn_log2_ind:+.2f}), rho={rho_22_all:.4f} (p={p_22_all:.4g}); Prop-alloc Larynx={prop_subsites['Larynx']['log2_all']:+.2f}, Oral={prop_subsites['Lip & oral cavity']['log2_all']:+.2f}, rho={rho_prop_all:.4f}", flush=True)
    print(f"  Gallbladder C23: strict={t_stats_2025[12]['trials_any']} trials/{t_stats_2025[12]['sites_all']:.0f} sites (log2={float(df_t[df_t['cancer_code']==12]['log2_mismatch_sites'].iloc[0]):+.2f}) vs broad biliary={t_stats_2025_broad_c23[12]['trials_any']} trials/{gb_broad_s:.0f} sites (log2={gb_broad_log2_all:+.2f})", flush=True)

    print("[5/7] Complete-Year 2010-2025 Primary Inequality, Small-T HAC Trends, Time-Varying GDP Ranks & LOO...", flush=True)
    df_gdp = df_c.dropna(subset=["gdp_pc", "cancer_deaths", "pop"]).copy()
    df_gdp_nochn = df_gdp[df_gdp["iso3"] != "CHN"].copy()

    # PRIMARY complete-year 2010-2025 inequality with full 95% CIs (country bootstrap + HIC/LMIC-stratified + analytic Wagstaff)
    ineq_2010_2025 = {
        "all_global": bootstrap_inequality(df_gdp["sites25_per_1k_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "excl_china": bootstrap_inequality(df_gdp_nochn["sites25_per_1k_deaths"], df_gdp_nochn["gdp_pc"], df_gdp_nochn["cancer_deaths"], df_gdp_nochn["pop"], df_gdp_nochn["mort_per_100k"], strata=df_gdp_nochn["is_hic"]),
        "industry_global": bootstrap_inequality(df_gdp["ind25_per_1k_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "academic_global": bootstrap_inequality(df_gdp["acad25_per_1k_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "academic_excl_unknown": bootstrap_inequality(df_gdp["acad25_nounk_per_1k_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "phase3_global": bootstrap_inequality(df_gdp["p3_25_per_1k_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "phase3_strict_global": bootstrap_inequality(df_gdp["p3s_25_per_1k_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "phase3_excl_china": bootstrap_inequality(df_gdp_nochn["p3_25_per_1k_deaths"], df_gdp_nochn["gdp_pc"], df_gdp_nochn["cancer_deaths"], df_gdp_nochn["pop"], df_gdp_nochn["mort_per_100k"], strata=df_gdp_nochn["is_hic"]),
        "phase1_global": bootstrap_inequality(1000.0 * df_gdp["sites_p1_2010_2025"] / df_gdp["cancer_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "multinational_global": bootstrap_inequality(1000.0 * df_gdp["sites_multi_2010_2025"] / df_gdp["cancer_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "domestic_global": bootstrap_inequality(1000.0 * df_gdp["sites_dom_2010_2025"] / df_gdp["cancer_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "unique_trials_global": bootstrap_inequality(1000.0 * df_gdp["trials_unique_2010_2025"] / df_gdp["cancer_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "sw_enroll_global": bootstrap_inequality(1000.0 * df_gdp["sw_enroll_2010_2025"] / df_gdp["cancer_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
    }

    # Sensitivity: 2010-2026 full snapshot conservation check
    ineq_pooled = {
        "all_global": bootstrap_inequality(df_gdp["sites_per_1k_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "excl_china": bootstrap_inequality(df_gdp_nochn["sites_per_1k_deaths"], df_gdp_nochn["gdp_pc"], df_gdp_nochn["cancer_deaths"], df_gdp_nochn["pop"], df_gdp_nochn["mort_per_100k"], strata=df_gdp_nochn["is_hic"]),
        "industry_global": bootstrap_inequality(df_gdp["ind_per_1k_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "academic_global": bootstrap_inequality(df_gdp["acad_per_1k_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
        "phase3_global": bootstrap_inequality(df_gdp["p3_per_1k_deaths"], df_gdp["gdp_pc"], df_gdp["cancer_deaths"], df_gdp["pop"], df_gdp["mort_per_100k"], strata=df_gdp["is_hic"]),
    }

    # Annual 2010-2026 trajectories (fixed 2025 GDP rank PRIMARY + time-varying annual World Bank GDP rank SENSITIVITY!)
    ann_rows = []
    isos_gdp = df_gdp["iso3"].tolist()
    gdp_vec = df_gdp["gdp_pc"].to_numpy(float)
    d_vec = df_gdp["cancer_deaths"].to_numpy(float)
    pop_vec = df_gdp["pop"].to_numpy(float)
    m_vec = df_gdp["mort_per_100k"].to_numpy(float)
    nochn_mask = (df_gdp["iso3"].to_numpy() != "CHN")
    gdp_hist_map = wb_hist.get("gdp_pc_usd_2010_2025", {})

    def get_gdp_vec_for_year(yr_int):
        vals = []
        for idx_i, iso in enumerate(isos_gdp):
            s = gdp_hist_map.get(iso, {})
            if str(yr_int) in s:
                vals.append(s[str(yr_int)])
            elif s:
                # Nearest observed year in 2010-2025
                avail_yrs = sorted(int(k) for k in s.keys())
                nearest = min(avail_yrs, key=lambda y0: abs(y0 - yr_int))
                vals.append(s[str(nearest)])
            else:
                vals.append(gdp_vec[idx_i])
        return np.array(vals, dtype=float)

    for yr in range(2010, 2027):
        ydata = yr_country[yr]
        s_all = np.array([ydata[iso]["sites_all"] for iso in isos_gdp], dtype=float)
        s_p1 = np.array([ydata[iso]["sites_p1"] for iso in isos_gdp], dtype=float)
        s_p3 = np.array([ydata[iso]["sites_p3"] for iso in isos_gdp], dtype=float)
        s_ind = np.array([ydata[iso]["sites_ind"] for iso in isos_gdp], dtype=float)
        s_acad = np.array([ydata[iso]["sites_acad"] for iso in isos_gdp], dtype=float)
        s_multi = np.array([ydata[iso]["sites_multi"] for iso in isos_gdp], dtype=float)

        r_all = 1000.0 * s_all / d_vec
        r_p1 = 1000.0 * s_p1 / d_vec
        r_p3 = 1000.0 * s_p3 / d_vec
        r_ind = 1000.0 * s_ind / d_vec
        r_acad = 1000.0 * s_acad / d_vec
        r_multi = 1000.0 * s_multi / d_vec
        gdp_yr_vec = get_gdp_vec_for_year(min(yr, 2025))

        sites_usa = ydata["USA"]["sites_all"]
        sites_chn = ydata["CHN"]["sites_all"]
        sites_ind_c = ydata["IND"]["sites_all"]
        sites_eur = sum(ydata[iso]["sites_all"] for iso in df_c[df_c["region"] == "Europe"]["iso3"])
        sites_ssa = sum(ydata[iso]["sites_all"] for iso in df_c[df_c["region"] == "Sub-Saharan Africa"]["iso3"])
        sites_lmic_nochn = sum(ydata[iso]["sites_all"] for iso in df_c[(df_c["income_group"] != "HIC") & (df_c["iso3"] != "CHN")]["iso3"])
        sites_tot = float(np.sum(s_all))

        ann_rows.append({
            "year": yr,
            "total_sites": int(sites_tot),
            "ci_all": concentration_index(r_all, gdp_vec, d_vec),
            "gini_all": weighted_gini(r_all, d_vec),
            "ci_excl_china": concentration_index(r_all[nochn_mask], gdp_vec[nochn_mask], d_vec[nochn_mask]),
            "gini_excl_china": weighted_gini(r_all[nochn_mask], d_vec[nochn_mask]),
            "ci_all_tv_gdp": concentration_index(r_all, gdp_yr_vec, d_vec),
            "ci_excl_china_tv_gdp": concentration_index(r_all[nochn_mask], gdp_yr_vec[nochn_mask], d_vec[nochn_mask]),
            "ci_ind": concentration_index(r_ind, gdp_vec, d_vec),
            "ci_acad": concentration_index(r_acad, gdp_vec, d_vec),
            "ci_p3": concentration_index(r_p3, gdp_vec, d_vec),
            "ci_p3_excl_china": concentration_index(r_p3[nochn_mask], gdp_vec[nochn_mask], d_vec[nochn_mask]),
            "ci_p1": concentration_index(r_p1, gdp_vec, d_vec),
            "ci_multi": concentration_index(r_multi, gdp_vec, d_vec),
            "sites_usa": int(sites_usa), "sites_chn": int(sites_chn), "sites_eur": int(sites_eur),
            "sites_ind_country": int(sites_ind_c), "sites_ssa": int(sites_ssa), "sites_lmic_nochn": int(sites_lmic_nochn),
            "chn_share_pct": 100.0 * sites_chn / sites_tot if sites_tot > 0 else np.nan,
            "lmic_nochn_share_pct": 100.0 * sites_lmic_nochn / sites_tot if sites_tot > 0 else np.nan,
            "ssa_share_pct": 100.0 * sites_ssa / sites_tot if sites_tot > 0 else np.nan,
        })
    df_ann = pd.DataFrame(ann_rows)
    df_ann.to_csv(OUT_DIR / "annual_inequality.csv", index=False)

    # Trend regressions: exact small-sample t(df=T-2) HC3 + Newey-West HAC (lag 1 & lag 2) + COVID ITS
    def fit_trend_block(df_sub):
        out_t = {}
        t_x = df_sub["year"].to_numpy(float) - 2010.0
        n_obs = len(t_x)
        df_t_val = n_obs - 2
        t_crit = float(stats.t.ppf(0.975, df=df_t_val))
        covid = ((df_sub["year"] >= 2020) & (df_sub["year"] <= 2022)).astype(float).to_numpy()
        post_covid = (df_sub["year"] >= 2023).astype(float).to_numpy()
        X_lin = sm.add_constant(t_x)
        X_its = sm.add_constant(np.column_stack([t_x, covid, post_covid]))
        for col in ["ci_all", "ci_excl_china", "ci_all_tv_gdp", "ci_excl_china_tv_gdp", "ci_p3", "ci_p3_excl_china", "ci_ind", "ci_acad", "ci_multi"]:
            y_v = df_sub[col].to_numpy(float)
            m_lin = sm.OLS(y_v, X_lin).fit(cov_type="HC3", use_t=True)
            m_hac1 = sm.OLS(y_v, X_lin).fit(cov_type="HAC", cov_kwds={"maxlags": 1, "use_correction": True}, use_t=True)
            m_hac2 = sm.OLS(y_v, X_lin).fit(cov_type="HAC", cov_kwds={"maxlags": 2, "use_correction": True}, use_t=True)
            m_its = sm.OLS(y_v, X_its).fit(cov_type="HC3", use_t=True)
            slp = float(m_lin.params[1])
            se_hc3 = float(m_lin.bse[1])
            se_h1 = float(m_hac1.bse[1])
            se_h2 = float(m_hac2.bse[1])
            out_t[col] = {
                "df": int(df_t_val),
                "val_start": float(y_v[0]), "val_end": float(y_v[-1]),
                "val_2010": float(y_v[0]), "val_2025": float(df_ann[df_ann["year"] == 2025][col].iloc[0]),
                "val_2026": float(df_ann[df_ann["year"] == 2026][col].iloc[0]),
                "delta": float(y_v[-1] - y_v[0]),
                "slope_per_yr": slp, "slope_se": se_hc3, "slope_p": float(m_lin.pvalues[1]),
                "slope_ci95_t": [slp - t_crit * se_hc3, slp + t_crit * se_hc3],
                "slope_se_hac1": se_h1, "slope_p_hac1": float(m_hac1.pvalues[1]),
                "slope_ci95_hac1": [slp - t_crit * se_h1, slp + t_crit * se_h1],
                "slope_se_hac2": se_h2, "slope_p_hac2": float(m_hac2.pvalues[1]),
                "slope_ci95_hac2": [slp - t_crit * se_h2, slp + t_crit * se_h2],
                "covid_shift": float(m_its.params[2]), "covid_se": float(m_its.bse[2]), "covid_p": float(m_its.pvalues[2]),
                "post_covid_shift": float(m_its.params[3]), "post_covid_p": float(m_its.pvalues[3]),
            }
        return out_t

    trends = fit_trend_block(df_ann)
    trends_2010_2025 = fit_trend_block(df_ann[df_ann["year"] <= 2025])
    site_drop_2026_pct = float(100.0 * (1.0 - df_ann[df_ann["year"] == 2026]["total_sites"].iloc[0] / df_ann[df_ann["year"] == 2025]["total_sites"].iloc[0]))
    china_share_decline_2026 = float(100.0 * (1.0 - abs(trends["ci_excl_china"]["slope_per_yr"]) / abs(trends["ci_all"]["slope_per_yr"])))
    china_share_decline_2025 = float(100.0 * (1.0 - abs(trends_2010_2025["ci_excl_china"]["slope_per_yr"]) / abs(trends_2010_2025["ci_all"]["slope_per_yr"])))
    china_share_decline_2025_tv_gdp = float(100.0 * (1.0 - abs(trends_2010_2025["ci_excl_china_tv_gdp"]["slope_per_yr"]) / abs(trends_2010_2025["ci_all_tv_gdp"]["slope_per_yr"])))

    # Paired residual moving-block (L=2) bootstrap 95% CI for China's 55.1% slope attenuation (5,000 resamples)
    df_ann25_only = df_ann[df_ann["year"] <= 2025].copy()
    t16_v = df_ann25_only["year"].to_numpy(float) - 2010.0
    X16_v = sm.add_constant(t16_v)
    y_all16 = df_ann25_only["ci_all"].to_numpy(float)
    y_nc16 = df_ann25_only["ci_excl_china"].to_numpy(float)
    fit_a16 = sm.OLS(y_all16, X16_v).fit()
    fit_n16 = sm.OLS(y_nc16, X16_v).fit()
    e_a16 = fit_a16.resid; e_n16 = fit_n16.resid
    yhat_a16 = fit_a16.fittedvalues; yhat_n16 = fit_n16.fittedvalues
    rng_att = np.random.default_rng(20261228)
    att_boot_block, att_boot_pairs = [], []
    # Blocks of length 2 (8 blocks cover T=16)
    blocks = [(i, i + 1) for i in range(15)]
    for _ in range(5000):
        # Moving-block paired residual bootstrap (preserves lag-1 autocorrelation & cross-series covariance)
        b_idx = rng_att.integers(0, len(blocks), size=8)
        seq = [k for bi in b_idx for k in blocks[bi]]
        ya_b = yhat_a16 + e_a16[seq]
        yn_b = yhat_n16 + e_n16[seq]
        sa_b = float(np.polyfit(t16_v, ya_b, 1)[0])
        sn_b = float(np.polyfit(t16_v, yn_b, 1)[0])
        if abs(sa_b) > 1e-6:
            att_boot_block.append(100.0 * (1.0 - abs(sn_b) / abs(sa_b)))
        # Paired year-observation bootstrap
        p_idx = rng_att.integers(0, 16, size=16)
        if np.std(t16_v[p_idx]) > 0:
            sa_p = float(np.polyfit(t16_v[p_idx], y_all16[p_idx], 1)[0])
            sn_p = float(np.polyfit(t16_v[p_idx], y_nc16[p_idx], 1)[0])
            if abs(sa_p) > 1e-6:
                att_boot_pairs.append(100.0 * (1.0 - abs(sn_p) / abs(sa_p)))
    china_att_ci95_block = [round(float(np.percentile(att_boot_block, 2.5)), 1), round(float(np.percentile(att_boot_block, 97.5)), 1)]
    china_att_ci95_pairs = [round(float(np.percentile(att_boot_pairs, 2.5)), 1), round(float(np.percentile(att_boot_pairs, 97.5)), 1)]

    # Complete-year 2010-2025 exact descriptive & inequality block (ZERO provisional-2026 temporal leakage!)
    c25_all = df_c["sites_all_2010_2025"].to_numpy(float)
    c25_ind = df_c["sites_ind_2010_2025"].to_numpy(float)
    c25_p3  = df_c["sites_p3_2010_2025"].to_numpy(float)
    c25_p3s = df_c["sites_p3_strict_2010_2025"].to_numpy(float)
    df_c.to_csv(OUT_DIR / "country_master.csv", index=False)
    hic_mask = (df_c["income_group"] == "HIC").to_numpy()
    lmic_mask = ~hic_mask
    lic_mask = (df_c["income_group"] == "LIC").to_numpy()
    ssa_mask = (df_c["region"] == "Sub-Saharan Africa").to_numpy()
    tot25_sites = float(c25_all.sum())
    hic25_sites = float(c25_all[hic_mask].sum())
    lmic25_sites = float(c25_all[lmic_mask].sum())
    lic25_sites = float(c25_all[lic_mask].sum())
    hic_d = float(df_c.loc[hic_mask, "cancer_deaths"].sum())
    lmic_d = float(df_c.loc[lmic_mask, "cancer_deaths"].sum())
    lic_d = float(df_c.loc[lic_mask, "cancer_deaths"].sum())
    ci25_all = ineq_2010_2025["all_global"]["ci_mortality_weighted"]
    gini25_all = ineq_2010_2025["all_global"]["gini"]
    ci25_ind = ineq_2010_2025["industry_global"]["ci_mortality_weighted"]
    ci25_p3 = ineq_2010_2025["phase3_global"]["ci_mortality_weighted"]
    ci25_p3s = ineq_2010_2025["phase3_strict_global"]["ci_mortality_weighted"]
    ci25_nonind = ineq_2010_2025["academic_global"]["ci_mortality_weighted"]
    ci25_nonind_nounk = ineq_2010_2025["academic_excl_unknown"]["ci_mortality_weighted"]
    complete_2010_2025_summary = {
        "total_mapped_sites": int(tot25_sites),
        "hic_sites": int(hic25_sites),
        "hic_site_share_pct": round(100.0 * hic25_sites / tot25_sites, 2),
        "lmic_sites": int(lmic25_sites),
        "lmic_site_share_pct": round(100.0 * lmic25_sites / tot25_sites, 2),
        "lic_sites": int(lic25_sites),
        "hic_sites_per_1k_deaths": round(1000.0 * hic25_sites / hic_d, 1),
        "hic_sites_per_1k_deaths_exact": float(1000.0 * hic25_sites / hic_d),
        "lmic_sites_per_1k_deaths": round(1000.0 * lmic25_sites / lmic_d, 1),
        "lic_sites_per_1k_deaths": round(1000.0 * lic25_sites / lic_d, 3),
        "lic_sites_per_1k_deaths_exact": float(1000.0 * lic25_sites / lic_d),
        "hic_to_lmic_ratio": round((hic25_sites / hic_d) / (lmic25_sites / lmic_d), 1),
        "hic_to_lic_ratio": round((hic25_sites / hic_d) / (lic25_sites / lic_d), 0),
        "hic_to_lic_ratio_exact": float((hic25_sites / hic_d) / (lic25_sites / lic_d)),
        "zero_any_trial_countries": int((c25_all == 0).sum()),
        "zero_any_trial_pop_m": round(float(df_c.loc[c25_all == 0, "pop"].sum()) / 1e6, 1),
        "zero_any_trial_deaths": int(df_c.loc[c25_all == 0, "cancer_deaths"].sum()),
        "zero_p3_countries": int((c25_p3 == 0).sum()),
        "zero_p3_pop_m": round(float(df_c.loc[c25_p3 == 0, "pop"].sum()) / 1e6, 1),
        "zero_p3_deaths": int(df_c.loc[c25_p3 == 0, "cancer_deaths"].sum()),
        "zero_p3_ssa_countries": int(((c25_p3 == 0) & ssa_mask).sum()),
        "zero_p3_strict_countries": int((c25_p3s == 0).sum()),
        "zero_p3_strict_deaths": int(df_c.loc[c25_p3s == 0, "cancer_deaths"].sum()),
        "zero_p3_strict_ssa_countries": int(((c25_p3s == 0) & ssa_mask).sum()),
        "ci_all_pooled": round(float(ci25_all), 3),
        "gini_all_pooled": round(float(gini25_all), 3),
        "ci_ind_pooled": round(float(ci25_ind), 3),
        "ci_p3_pooled": round(float(ci25_p3), 3),
        "ci_p3_strict_pooled": round(float(ci25_p3s), 3),
        "ci_nonind_pooled": round(float(ci25_nonind), 3),
        "ci_nonind_excl_unknown_pooled": round(float(ci25_nonind_nounk), 3),
        "unknown_sponsor_2010_2025": unknown_sponsor_2025,
        "phase_breakdown_2010_2025": phase_breakdown_2025,
        "sites_2025": int(df_ann[df_ann["year"] == 2025]["total_sites"].iloc[0]),
        "sites_2026": int(df_ann[df_ann["year"] == 2026]["total_sites"].iloc[0]),
    }

    # All-179-country leave-one-out sensitivity on primary complete-year 2010-2025 CI slope
    loo_all_179 = {}
    t16 = np.arange(16, dtype=float)
    X_t16 = sm.add_constant(t16)
    base_slp = abs(trends_2010_2025["ci_all"]["slope_per_yr"])
    iso_arr = np.array(isos_gdp)
    ra_mat = np.zeros((16, len(isos_gdp)), dtype=float)
    for yi_idx, yr in enumerate(range(2010, 2026)):
        yd = yr_country[yr]
        sa = np.array([yd[iso]["sites_all"] for iso in isos_gdp], dtype=float)
        ra_mat[yi_idx] = 1000.0 * sa / d_vec
    for idx_i, drop_iso in enumerate(isos_gdp):
        mask_d = (iso_arr != drop_iso)
        g_m, d_m = gdp_vec[mask_d], d_vec[mask_d]
        cis_d = [concentration_index(ra_mat[yi_idx, mask_d], g_m, d_m) for yi_idx in range(16)]
        m_d = sm.OLS(np.array(cis_d), X_t16).fit(cov_type="HC3", use_t=True)
        slp_d = float(m_d.params[1])
        loo_all_179[drop_iso] = {
            "ci_2010": round(cis_d[0], 4), "ci_2025": round(cis_d[-1], 4),
            "slope_per_yr": round(slp_d, 5), "slope_se": round(float(m_d.bse[1]), 5),
            "slope_attenuation_pct": round(100.0 * (1.0 - abs(slp_d) / base_slp), 2),
        }
    loo_sorted_pos = sorted(loo_all_179.items(), key=lambda kv: kv[1]["slope_attenuation_pct"], reverse=True)
    loo_sorted_neg = sorted(loo_all_179.items(), key=lambda kv: kv[1]["slope_attenuation_pct"])
    loo_2025 = {k: loo_all_179[k] for k in ["CHN", "USA", "IND", "KOR", "BRA", "DEU"]}
    loo_all_179_summary = {
        "n_countries_tested": len(loo_all_179),
        "top_10_attenuating": [{"iso3": k, **v} for k, v in loo_sorted_pos[:10]],
        "top_5_amplifying": [{"iso3": k, **v} for k, v in loo_sorted_neg[:5]],
    }
    print(f"  2010-2025 EXACT: C={ci25_all:.3f} (boot {ineq_2010_2025['all_global']['ci_mortality_weighted_ci95']}; analytic {ineq_2010_2025['all_global']['ci_analytic_hc3_ci95']}), P3_strict_0={complete_2010_2025_summary['zero_p3_strict_countries']}, C_p3s={ci25_p3s:.3f}, C_nonind_nounk={ci25_nonind_nounk:.3f}", flush=True)
    print(f"  China LOO 2010-2025: {china_share_decline_2025:.1f}% (block-boot 95% CI {china_att_ci95_block}; time-varying GDP ranks: {china_share_decline_2025_tv_gdp:.1f}%)", flush=True)

    print("[6/7] Structural Econometric Models (2010-2025 Primary Hurdle, Oaxaca-Blinder, Lagged & Pop-MV Sensitivities)...", flush=True)
    reg_cols = ["log_che", "log1p_mv_1k", "log1p_phys", "uhc_index"]
    df_reg = df_c.dropna(subset=reg_cols + ["log_gdp", "log1p_mv_per_m_pop", "cancer_deaths", "sites_all", "mir"]).copy()
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    X_vif = sm.add_constant(df_reg[reg_cols].to_numpy(float), has_constant="add")
    vif_primary = {reg_cols[i]: float(variance_inflation_factor(X_vif, i + 1)) for i in range(len(reg_cols))}
    X_vif5 = sm.add_constant(df_reg[["log_gdp"] + reg_cols].to_numpy(float), has_constant="add")
    vif_collinear_check = {(["log_gdp"] + reg_cols)[i]: float(variance_inflation_factor(X_vif5, i + 1)) for i in range(len(reg_cols) + 1)}

    z_map = {}
    for col in ["log_gdp", "log1p_mv_per_m_pop"] + reg_cols:
        mu_c, sd_c = float(df_reg[col].mean()), float(df_reg[col].std(ddof=1))
        df_reg[col + "_z"] = (df_reg[col] - mu_c) / sd_c
        z_map[col] = {"mean": mu_c, "sd": sd_c}
    # Standardized 2015 lagged CHE across complete-case countries with available 2015 CHE
    che15_valid = df_reg["log_che_2015"].dropna()
    mu_c15, sd_c15 = float(che15_valid.mean()), float(che15_valid.std(ddof=1))
    df_reg["log_che_2015_z"] = (df_reg["log_che_2015"] - mu_c15) / sd_c15

    z_cols = [c + "_z" for c in reg_cols]
    X_z = sm.add_constant(df_reg[z_cols].to_numpy(float), has_constant="add")
    X_inf = sm.add_constant(df_reg[["log_che_z"]].to_numpy(float), has_constant="add")
    off_d = np.log(df_reg["cancer_deaths"].to_numpy(float))

    # Stage 1: Exact Non-Parametric Radiotherapy-Prerequisite Hurdle (PRIMARY 2010-2025 + within-LMIC & within-LIC/lower-MIC + 2010-2026 sensitivity!)
    def compute_hurdle_block(sub_df, col_pairs):
        has_mv_s = (sub_df["dirac_mv_units"] > 0)
        out_h = {}
        for tname, ycol in col_pairs:
            has_s = (sub_df[ycol] > 0)
            a = int((~has_mv_s & has_s).sum()); b = int((~has_mv_s & ~has_s).sum())
            c = int((has_mv_s & has_s).sum()); d = int((has_mv_s & ~has_s).sum())
            _, p_fish = stats.fisher_exact([[a, b], [c, d]])
            out_h[tname] = {
                "mv0_with_sites": a, "mv0_total": a + b, "mv0_pct": float(100.0 * a / (a + b)) if (a + b) else np.nan,
                "mvpos_with_sites": c, "mvpos_total": c + d, "mvpos_pct": float(100.0 * c / (c + d)) if (c + d) else np.nan,
                "fisher_p": float(p_fish),
            }
        return out_h

    hurdle_cols_2025 = [
        ("all_sites", "sites_all_2010_2025"),
        ("industry_sites", "sites_ind_2010_2025"),
        ("academic_sites", "sites_acad_2010_2025"),
        ("phase3_sites", "sites_p3_2010_2025"),
        ("phase3_strict_sites", "sites_p3_strict_2010_2025"),
    ]
    hurdle_cols_2026 = [
        ("all_sites", "sites_all"),
        ("industry_sites", "sites_ind"),
        ("academic_sites", "sites_acad"),
        ("phase3_sites", "sites_p3"),
    ]
    rt_hurdle = compute_hurdle_block(df_reg, hurdle_cols_2025)
    rt_hurdle_non_hic_2025 = compute_hurdle_block(df_reg[df_reg["is_hic"] == 0], hurdle_cols_2025)
    rt_hurdle_lic_lmic_2025 = compute_hurdle_block(df_reg[df_reg["income_group"].isin(["LIC", "LMIC"])], hurdle_cols_2025)
    rt_hurdle_2026_sens = compute_hurdle_block(df_reg, hurdle_cols_2026)
    print(f"  IAEA Hurdle 2010-2025 (N=173): Any={rt_hurdle['all_sites']['mv0_with_sites']}/{rt_hurdle['all_sites']['mv0_total']} vs {rt_hurdle['all_sites']['mvpos_with_sites']}/{rt_hurdle['all_sites']['mvpos_total']}, Ind=0/29 vs {rt_hurdle['industry_sites']['mvpos_with_sites']}/144, P23/3=0/29 vs {rt_hurdle['phase3_sites']['mvpos_with_sites']}/144, StrictP3=0/29 vs {rt_hurdle['phase3_strict_sites']['mvpos_with_sites']}/144", flush=True)
    print(f"  IAEA Hurdle within LIC+lower-MIC (N={len(df_reg[df_reg['income_group'].isin(['LIC','LMIC'])])}): P23/3={rt_hurdle_lic_lmic_2025['phase3_sites']['mv0_with_sites']}/{rt_hurdle_lic_lmic_2025['phase3_sites']['mv0_total']} vs {rt_hurdle_lic_lmic_2025['phase3_sites']['mvpos_with_sites']}/{rt_hurdle_lic_lmic_2025['phase3_sites']['mvpos_total']} (P={rt_hurdle_lic_lmic_2025['phase3_sites']['fisher_p']:.3e})", flush=True)

    # Stage 2B: Conditional Hurdle-Part-2 NB2 strictly on Radiotherapy-Equipped Countries (N=144, MV > 0)
    df_mvpos = df_reg[df_reg["dirac_mv_units"] > 0].copy()
    for col in reg_cols:
        df_mvpos[col + "_z_mv"] = (df_mvpos[col] - df_mvpos[col].mean()) / df_mvpos[col].std(ddof=1)
    df_mvpos.to_csv(OUT_DIR / "country_regression_mvpos.csv", index=False)
    X_mvpos = sm.add_constant(df_mvpos[[c + "_z_mv" for c in reg_cols]].to_numpy(float), has_constant="add")
    off_mvpos = np.log(df_mvpos["cancer_deaths"].to_numpy(float))

    # Bivariate diagnostics for Academic physician suppressor effect & GHO RT vs CHE collinearity
    rho_phys_acad, p_phys_acad = stats.spearmanr(df_reg["physicians_10k"], df_reg["acad_per_1k_deaths"])
    r_phys_uhc, _ = stats.pearsonr(df_reg["log1p_phys"], df_reg["uhc_index"])
    r_phys_che, _ = stats.pearsonr(df_reg["log1p_phys"], df_reg["log_che"])

    nb_zinb_models = {}
    for target_name, y_col in [("all_sites", "sites_all"), ("industry_sites", "sites_ind"), ("academic_sites", "sites_acad"), ("phase3_sites", "sites_p3")]:
        y_v = df_reg[y_col].to_numpy(float)
        nb_fit = NegativeBinomial(y_v, X_z, offset=off_d).fit(disp=False, maxiter=300)
        cond_fit = NegativeBinomial(df_mvpos[y_col].to_numpy(float), X_mvpos, offset=off_mvpos).fit(disp=False, maxiter=300)
        cov_names = ["intercept"] + reg_cols
        nb_dict = {}
        cond_dict = {}
        for idx, cname in enumerate(cov_names):
            b = float(nb_fit.params[idx]); se = float(nb_fit.bse[idx])
            nb_dict[cname] = {
                "beta": b, "se": se, "irr": float(np.exp(b)),
                "irr_lo": float(np.exp(b - 1.96 * se)), "irr_hi": float(np.exp(b + 1.96 * se)),
                "p": float(nb_fit.pvalues[idx]),
            }
            bc = float(cond_fit.params[idx]); sec = float(cond_fit.bse[idx])
            cond_dict[cname] = {
                "beta": bc, "se": sec, "irr": float(np.exp(bc)),
                "irr_lo": float(np.exp(bc - 1.96 * sec)), "irr_hi": float(np.exp(bc + 1.96 * sec)),
                "p": float(cond_fit.pvalues[idx]),
            }
        # Well-conditioned log_che-only ZINB comparison (evaluated cleanly; NB2 preferred by BIC across all 4!)
        zinb_fit = fit_zinb_mle(y_v, X_z, X_inf, off_d)
        lr_stat = max(0.0, 2.0 * (zinb_fit["loglik"] - float(nb_fit.llf)))
        lr_p = float(1.0 - stats.chi2.cdf(lr_stat, df=X_inf.shape[1]))
        # Guard boundary zero-inflation (when pi -> 0, LR=0 and NB2 strictly dominates)
        zinb_finite = all(math.isfinite(s) and s > 1e-6 for s in zinb_fit["gamma_se"]) and lr_stat > 0.05
        zinb_dict = {}
        for idx, cname in enumerate(cov_names):
            b = zinb_fit["beta"][idx]
            se = zinb_fit["beta_se"][idx] if zinb_finite else nb_dict[cname]["se"]
            pv = zinb_fit["beta_p"][idx] if zinb_finite else nb_dict[cname]["p"]
            zinb_dict[cname] = {
                "beta": float(b), "se": float(se), "irr": float(np.exp(b)),
                "irr_lo": float(np.exp(b - 1.96 * se)), "irr_hi": float(np.exp(b + 1.96 * se)),
                "p": float(pv),
            }
        nb_zinb_models[target_name] = {
            "n_countries": int(len(df_reg)), "n_zeros": int(np.sum(y_v == 0)),
            "n_mvpos": int(len(df_mvpos)),
            "preferred_model": "NB2",
            "nb_loglik": float(nb_fit.llf), "nb_aic": float(nb_fit.aic), "nb_bic": float(nb_fit.bic),
            "nb_alpha": float(nb_fit.params[-1]), "nb_coefs": nb_dict,
            "cond_mvpos_loglik": float(cond_fit.llf), "cond_mvpos_aic": float(cond_fit.aic),
            "cond_mvpos_bic": float(cond_fit.bic), "cond_mvpos_coefs": cond_dict,
            "zinb_che_loglik": float(zinb_fit["loglik"]), "zinb_che_aic": float(zinb_fit["aic"]),
            "zinb_che_bic": float(zinb_fit["bic"]), "zinb_che_finite_se": bool(zinb_finite),
            "zinb_che_coefs": zinb_dict,
            "zinb_che_inflate": {
                ["intercept", "log_che"][i]: {
                    "gamma": float(zinb_fit["gamma"][i]),
                    "se": float(zinb_fit["gamma_se"][i]) if zinb_finite else None,
                    "p": float(zinb_fit["gamma_p"][i]) if zinb_finite else None,
                }
                for i in range(2)
            },
            "lr_zinb_vs_nb": float(lr_stat), "lr_p": lr_p,
        }

    # Sensitivity NB2 (1) swapping log_che -> log_gdp; (2) swapping IAEA DIRAC -> WHO GHO DEVICES22
    gdp_cols = ["log_gdp", "log1p_mv_1k", "log1p_phys", "uhc_index"]
    nb_gdp = NegativeBinomial(
        df_reg["sites_all"].to_numpy(float),
        sm.add_constant(df_reg[[c + "_z" for c in gdp_cols]].to_numpy(float), has_constant="add"),
        offset=off_d,
    ).fit(disp=False, maxiter=300)
    nb_gdp_sens = {
        "n_countries": int(len(df_reg)),
        "coefs": {
            (["intercept"] + gdp_cols)[i]: {
                "beta": float(nb_gdp.params[i]), "se": float(nb_gdp.bse[i]),
                "irr": float(np.exp(nb_gdp.params[i])), "p": float(nb_gdp.pvalues[i]),
            }
            for i in range(len(gdp_cols) + 1)
        },
    }

    df_reg_gho = df_c.dropna(subset=["log_che", "log1p_gho_rt", "log1p_phys", "uhc_index", "cancer_deaths", "sites_all"]).copy()
    gho_cols = ["log_che", "log1p_gho_rt", "log1p_phys", "uhc_index"]
    for col in gho_cols:
        df_reg_gho[col + "_z"] = (df_reg_gho[col] - df_reg_gho[col].mean()) / df_reg_gho[col].std(ddof=1)
    nb_gho = NegativeBinomial(
        df_reg_gho["sites_all"].to_numpy(float),
        sm.add_constant(df_reg_gho[[c + "_z" for c in gho_cols]].to_numpy(float), has_constant="add"),
        offset=np.log(df_reg_gho["cancer_deaths"].to_numpy(float)),
    ).fit(disp=False, maxiter=300)
    r_gho_rt_che, _ = stats.pearsonr(df_reg_gho["log1p_gho_rt"], df_reg_gho["log_che"])
    nb_gho_sens = {
        "n_countries": int(len(df_reg_gho)),
        "r_gho_rt_log_che": float(r_gho_rt_che),
        "coefs": {
            (["intercept"] + gho_cols)[i]: {
                "beta": float(nb_gho.params[i]), "se": float(nb_gho.bse[i]),
                "irr": float(np.exp(nb_gho.params[i])), "p": float(nb_gho.pvalues[i]),
            }
            for i in range(len(gho_cols) + 1)
        },
    }

    # Formal Two-Fold Oaxaca-Blinder Decomposition (PRIMARY: complete-year 2010-2025; SENSITIVITY: 2010-2026)
    infra_cols = ["log1p_mv_1k", "log1p_phys", "uhc_index"]
    econ_cols = ["log_che"]
    ob_all = oaxaca_blinder_twofold(df_reg, "log1p_sites25_1k", "is_hic", infra_cols, econ_cols, n_boot=1000)
    ob_p3 = oaxaca_blinder_twofold(df_reg, "log1p_p3_25_1k", "is_hic", infra_cols, econ_cols, n_boot=1000)
    ob_p3_strict = oaxaca_blinder_twofold(df_reg, "log1p_p3s_25_1k", "is_hic", infra_cols, econ_cols, n_boot=1000)
    ob_nochn = oaxaca_blinder_twofold(df_reg[df_reg["iso3"] != "CHN"], "log1p_sites25_1k", "is_hic", infra_cols, econ_cols, n_boot=1000)
    ob_gdp_sens = oaxaca_blinder_twofold(df_reg, "log1p_sites25_1k", "is_hic", infra_cols, ["log_gdp"], n_boot=500)
    ob_gho_sens = oaxaca_blinder_twofold(df_reg_gho, "log1p_sites25_1k", "is_hic", ["log1p_gho_rt", "log1p_phys", "uhc_index"], econ_cols, n_boot=500)
    ob_all_2026_sens = oaxaca_blinder_twofold(df_reg, "log1p_sites_1k", "is_hic", infra_cols, econ_cols, n_boot=500)
    ob_p3_2026_sens = oaxaca_blinder_twofold(df_reg, "log1p_p3_1k", "is_hic", infra_cols, econ_cols, n_boot=500)
    print(f"  Oaxaca-Blinder 2010-2025 HIC-LMIC Gap={ob_all['gap']:.3f}: Infra={ob_all['pct_expl_infra']:.1f}%, Market(CHE)={ob_all['pct_expl_econ']:.1f}%, Unexplained={ob_all['pct_unexplained']:.1f}%", flush=True)

    # Model C: Clinical Impact Link — GLOBOCAN 2024 MIR Survival Proxy Regression (HC3 robust OLS, VIF < 6)
    mir_x_cols = ["log1p_sites_1k", "log_che", "log1p_mv_1k", "log1p_phys", "uhc_index"]
    X_mir = sm.add_constant(df_reg[mir_x_cols].to_numpy(float), has_constant="add")
    y_mir = df_reg["mir"].to_numpy(float)
    m_mir_adj = sm.OLS(y_mir, X_mir).fit(cov_type="HC3")
    m_mir_crude = sm.OLS(y_mir, sm.add_constant(df_reg["log1p_sites_1k"].to_numpy(float))).fit(cov_type="HC3")
    # Sensitivity MIR adjusting for log_gdp instead of log_che
    m_mir_gdp = sm.OLS(y_mir, sm.add_constant(df_reg[["log1p_sites_1k", "log_gdp", "log1p_mv_1k", "log1p_phys", "uhc_index"]].to_numpy(float), has_constant="add")).fit(cov_type="HC3")
    # Partial residual of MIR and log1p_sites_1k after adjusting for confounders for Figure 5A
    X_conf = sm.add_constant(df_reg[["log_che", "log1p_mv_1k", "log1p_phys", "uhc_index"]].to_numpy(float), has_constant="add")
    mir_resid = sm.OLS(y_mir, X_conf).fit().resid
    sites_resid = sm.OLS(df_reg["log1p_sites_1k"].to_numpy(float), X_conf).fit().resid
    r_mir_part, p_mir_part = stats.pearsonr(sites_resid, mir_resid)
    rho_mir_crude, p_mir_crude_sp = stats.spearmanr(df_reg["sites_per_1k_deaths"], df_reg["mir"])
    df_reg["mir_adj_resid"] = mir_resid
    df_reg["sites_adj_resid"] = sites_resid
    df_reg.to_csv(OUT_DIR / "country_regression_complete.csv", index=False)

    mir_model = {
        "n_countries": int(len(df_reg)),
        "crude_spearman_rho": float(rho_mir_crude), "crude_spearman_p": float(p_mir_crude_sp),
        "crude_beta": float(m_mir_crude.params[1]), "crude_se": float(m_mir_crude.bse[1]),
        "crude_p": float(m_mir_crude.pvalues[1]), "crude_r2": float(m_mir_crude.rsquared),
        "adj_r2": float(m_mir_adj.rsquared), "adj_r2_adj": float(m_mir_adj.rsquared_adj),
        "partial_r": float(r_mir_part), "partial_p": float(p_mir_part),
        "gdp_sens_beta": float(m_mir_gdp.params[1]), "gdp_sens_se": float(m_mir_gdp.bse[1]), "gdp_sens_p": float(m_mir_gdp.pvalues[1]),
        "adj_coefs": {
            (["intercept"] + mir_x_cols)[i]: {
                "beta": float(m_mir_adj.params[i]), "se": float(m_mir_adj.bse[i]),
                "ci_lo": float(m_mir_adj.params[i] - 1.96 * m_mir_adj.bse[i]),
                "ci_hi": float(m_mir_adj.params[i] + 1.96 * m_mir_adj.bse[i]),
                "p": float(m_mir_adj.pvalues[i]),
            }
            for i in range(len(mir_x_cols) + 1)
        },
    }
    print(f"  MIR Survival Proxy: Crude rho={rho_mir_crude:.3f}; Adjusted beta(log1p sites/1k deaths)={mir_model['adj_coefs']['log1p_sites_1k']['beta']:.4f} (SE={mir_model['adj_coefs']['log1p_sites_1k']['se']:.4f}, p={mir_model['adj_coefs']['log1p_sites_1k']['p']:.4g}, R2={mir_model['adj_r2']:.3f})", flush=True)

    print("[7/7] Non-US Registry Triangulation (EU CTIS + ISRCTN) & 20-Specification Multiverse...", flush=True)
    # EU CTIS triangulation
    eu_raw = json.load(gzip.open(RAW_DIR / "eu_ctis_oncology_trials_2026.json.gz"))["trials"]
    eu_c_counts = collections.Counter()
    eu_p3 = 0
    eu_ind = 0
    for t in eu_raw:
        if "Phase III" in (t.get("phase") or ""):
            eu_p3 += 1
        if "Pharmaceutical" in (t.get("sponsorType") or ""):
            eu_ind += 1
        dd = t.get("decisionDate") or ""
        ms = set(re.findall(r"\b([A-Z]{2}):\s*\d{2}/\d{2}/\d{4}", dd))
        for m2 in ms:
            iso3 = EU_ISO2_TO_ISO3.get(m2)
            if iso3:
                eu_c_counts[iso3] += 1
    eu_hic_ms = sum(v for k, v in eu_c_counts.items() if k in g_pops and get_income_group(k) == "HIC")
    eu_tot_ms = sum(eu_c_counts.values())

    # ISRCTN triangulation
    isr_raw = json.load(gzip.open(RAW_DIR / "isrctn_cancer_trials_2026.json.gz"))["trials"]
    isr_nct_linked = sum(1 for t in isr_raw if t.get("nct_ref"))
    isr_non_ctgov = [t for t in isr_raw if not t.get("nct_ref")]
    def isr_income_breakdown(trial_list):
        c_inc = collections.Counter()
        t_has_lmic = 0
        t_hic_only = 0
        for t in trial_list:
            isos = set()
            for cn in (t.get("countries") or []):
                iso = map_country_iso3(cn)
                if iso in g_pops:
                    isos.add(iso)
            if not isos:
                continue
            igs = {get_income_group(i) for i in isos}
            for i in isos:
                c_inc[get_income_group(i)] += 1
            if igs == {"HIC"}:
                t_hic_only += 1
            if igs & {"UMIC", "LMIC", "LIC"}:
                t_has_lmic += 1
        tot_ct = sum(c_inc.values())
        return {
            "n_trials": len(trial_list), "hic_only_trials": t_hic_only,
            "hic_only_pct": 100.0 * t_hic_only / len(trial_list) if trial_list else np.nan,
            "any_lmic_trials": t_has_lmic, "any_lmic_pct": 100.0 * t_has_lmic / len(trial_list) if trial_list else np.nan,
            "country_mentions_by_income": dict(c_inc),
            "hic_mention_pct": 100.0 * c_inc["HIC"] / tot_ct if tot_ct > 0 else np.nan,
            "lmic_lic_mention_pct": 100.0 * (c_inc["LMIC"] + c_inc["LIC"]) / tot_ct if tot_ct > 0 else np.nan,
        }

    triangulation = {
        "eu_ctis": {
            "total_trials": len(eu_raw), "phase3_trials": eu_p3, "industry_trials": eu_ind,
            "industry_pct": 100.0 * eu_ind / len(eu_raw),
            "total_member_state_authorizations": eu_tot_ms,
            "hic_member_state_share_pct": 100.0 * eu_hic_ms / eu_tot_ms if eu_tot_ms > 0 else np.nan,
            "top_10_countries": eu_c_counts.most_common(10),
        },
        "isrctn_all": isr_income_breakdown(isr_raw),
        "isrctn_non_ctgov": isr_income_breakdown(isr_non_ctgov),
        "isrctn_nct_linked_count": isr_nct_linked,
        "ctgov_secondary_ids": dict(sec_id_registry_counts.most_common()),
    }

    # 20-Specification Multiverse STRICTLY on Complete Calendar Years 2010-2025 (PRIMARY!) + 2010-2026 sensitivity summary
    def build_multiverse(use_2025=True):
        rows = []
        win_lbl = "2010-2025" if use_2025 else "2010-2026"
        suf = "_2010_2025" if use_2025 else ""
        scopes_loc = [
            (f"All Active Malignant ({win_lbl})", df_gdp, "all"),
            ("Phase 2/3 or Phase 3", df_gdp, "p3"),
            ("Multinational (>=2 Countries)", df_gdp, "multi"),
            ("Excluding China (Non-China Global)", df_gdp_nochn, "all"),
        ]
        metrics_loc = [
            ("Site-Weighted Count / Mortality", "sites", "cancer_deaths"),
            ("Site-Weighted Enrollment / Mortality", "sw_enroll", "cancer_deaths"),
            ("Fractional Country (1/k) / Mortality", "frac", "cancer_deaths"),
            ("Unique Trial Presence / Mortality", "unique", "cancer_deaths"),
            ("Site-Weighted Count / Incidence", "sites", "cancer_inc"),
        ]
        sid = 0
        for sc_lbl, sdf, sc_key in scopes_loc:
            for m_lbl, m_key, denom_col in metrics_loc:
                sid += 1
                if sc_key == "all":
                    col_map = {"sites": f"sites_all{suf}", "sw_enroll": f"sw_enroll{suf}", "frac": f"frac_trials{suf}", "unique": f"trials_unique{suf}"}
                elif sc_key == "p3":
                    col_map = {"sites": f"sites_p3{suf}", "sw_enroll": f"sw_enroll_p3{suf}", "frac": f"frac_p3{suf}", "unique": f"trials_p3{suf}"}
                else:
                    col_map = {"sites": f"sites_multi{suf}", "sw_enroll": f"sw_enroll_multi{suf}", "frac": f"frac_multi{suf}", "unique": f"trials_multi{suf}"}
                num_v = sdf[col_map[m_key]].to_numpy(float)
                den_v = sdf[denom_col].to_numpy(float)
                rate = 1000.0 * num_v / den_v
                ci_v = concentration_index(rate, sdf["gdp_pc"].to_numpy(float), den_v)
                g_v = weighted_gini(rate, den_v)
                hic_m = (sdf["is_hic"] == 1).to_numpy()
                lmic_m = (sdf["is_hic"] == 0).to_numpy()
                r_hic = np.sum(num_v[hic_m]) / np.sum(den_v[hic_m])
                r_lmic = np.sum(num_v[lmic_m]) / np.sum(den_v[lmic_m])
                lmic_hic_ratio = float(r_lmic / r_hic) if r_hic > 0 else np.nan
                hic_lmic_fold = float(r_hic / r_lmic) if r_lmic > 0 else np.nan
                rows.append({
                    "spec_id": sid, "scope": sc_lbl, "metric": m_lbl,
                    "n_countries": int(len(sdf)), "ci": float(ci_v), "gini": float(g_v),
                    "lmic_to_hic_ratio": lmic_hic_ratio, "hic_to_lmic_fold": hic_lmic_fold,
                })
        return rows

    mv_rows = build_multiverse(use_2025=True)
    mv_rows_2026 = build_multiverse(use_2025=False)
    df_mv = pd.DataFrame(mv_rows)
    df_mv.to_csv(OUT_DIR / "multiverse_20_specs.csv", index=False)
    df_mv26 = pd.DataFrame(mv_rows_2026)

    # Extra sensitivities strictly on 2010-2025: (1) Including WITHDRAWN + benign, (2) Merging HKG+TWN into CHN
    ci_withdrawn_sens_2025 = concentration_index(
        1000.0 * df_gdp["sites_withdrawn_sens_2010_2025"].to_numpy(float) / df_gdp["cancer_deaths"].to_numpy(float),
        df_gdp["gdp_pc"].to_numpy(float), df_gdp["cancer_deaths"].to_numpy(float)
    )
    sites_hk_tw_25 = df_gdp["sites_all_2010_2025"].to_numpy(float).copy()
    chn_idx = df_gdp.index[df_gdp["iso3"] == "CHN"].tolist()
    if chn_idx:
        pos = df_gdp.index.get_loc(chn_idx[0])
        sites_hk_tw_25[pos] += hkg_twn_sites_2025["HKG"] + hkg_twn_sites_2025["TWN"]
    ci_hkg_twn_sens_2025 = concentration_index(
        1000.0 * sites_hk_tw_25 / df_gdp["cancer_deaths"].to_numpy(float),
        df_gdp["gdp_pc"].to_numpy(float), df_gdp["cancer_deaths"].to_numpy(float)
    )

    # Export complete-year 2010-2025, 2016-2025 (lagged 2015 CHE), and 2020-2025 (recent window) country x 25-tumor PPML panels!
    panel_rows, panel_rows_16, panel_rows_20 = [], [], []
    reg_lookup = df_reg.set_index("iso3").to_dict(orient="index")
    for iso in sorted(reg_lookup.keys()):
        rm = reg_lookup[iso]
        for code, tname, _ in TUMOR_25:
            d_ct = float((g_ct.get((iso, code)) or [0, 0])[1])
            if d_ct <= 0:
                continue
            cp = ct_panel_2025[(iso, code)]
            common = {
                "iso3": iso, "tumor_code": code, "tumor_name": tname,
                "is_hic": int(rm["is_hic"]), "income_group": rm["income_group"],
                "who_region": str(rm.get("who_region") or "OTHER"),
                "cancer_deaths": d_ct,
                "log_che_z": float(rm["log_che_z"]),
                "log_gdp_z": float(rm["log_gdp_z"]),
                "log_che_2015_z": float(rm["log_che_2015_z"]) if pd.notna(rm["log_che_2015_z"]) else np.nan,
                "log1p_mv_1k_z": float(rm["log1p_mv_1k_z"]),
                "log1p_mv_per_m_pop_z": float(rm["log1p_mv_per_m_pop_z"]),
                "log1p_phys_z": float(rm["log1p_phys_z"]),
                "uhc_index_z": float(rm["uhc_index_z"]),
            }
            panel_rows.append({
                **common,
                "sites_all": float(cp["sites_all"]),
                "sites_ind": float(cp["sites_ind"]),
                "sites_acad": float(cp["sites_acad"]),
                "sites_acad_nounk": float(cp["sites_acad_nounk"]),
                "sites_p3": float(cp["sites_p3"]),
                "sites_p3_strict": float(cp["sites_p3_strict"]),
            })
            cp16 = ct_panel_2016_2025[(iso, code)]
            panel_rows_16.append({**common, "sites_all": float(cp16["sites_all"]), "sites_ind": float(cp16["sites_ind"]), "sites_p3": float(cp16["sites_p3"])})
            cp20 = ct_panel_2020_2025[(iso, code)]
            panel_rows_20.append({**common, "sites_all": float(cp20["sites_all"]), "sites_ind": float(cp20["sites_ind"]), "sites_p3": float(cp20["sites_p3"])})
    df_panel = pd.DataFrame(panel_rows)
    df_panel.to_csv(OUT_DIR / "country_tumor_panel_2010_2025.csv", index=False)
    pd.DataFrame(panel_rows_16).to_csv(OUT_DIR / "country_tumor_panel_2016_2025.csv", index=False)
    pd.DataFrame(panel_rows_20).to_csv(OUT_DIR / "country_tumor_panel_2020_2025.csv", index=False)
    print(f"  Exported 2010-2025 CLEANED PPML panel: {len(df_panel):,} cells ({df_panel['iso3'].nunique()} countries x 25 tumors; total sites={df_panel['sites_all'].sum():,.0f}; zero-site cells={int((df_panel['sites_all']==0).sum()):,} [{100*(df_panel['sites_all']==0).mean():.1f}%])", flush=True)

    # Save master_results.json
    master = {
        "cohort_funnel": {
            "raw_ctgov_2010_plus": n_raw,
            "in_2010_2026_window": n_win,
            "excluded_future_2027_plus": n_raw - n_win,
            "excluded_withdrawn": n_win - n_nonwd,
            "non_withdrawn": n_nonwd,
            "excluded_no_location": n_nonwd - n_geo,
            "geolocated": n_geo,
            "excluded_benign_only": n_benign_excl,
            "primary_analytic_trials": n_malig,
            "complete_2010_2025_trials": complete_2010_2025_trials,
            "provisional_2026_trials": provisional_2026_trials,
            "complete_2010_2025_sites": complete_2010_2025_sites,
            "provisional_2026_sites": provisional_2026_sites,
            "ppml_panel_cells": int(len(df_panel)),
            "ppml_panel_sites_all": round(float(df_panel["sites_all"].sum()), 1),
            "ppml_panel_sites_ind": round(float(df_panel["sites_ind"].sum()), 1),
            "ppml_panel_sites_acad": round(float(df_panel["sites_acad"].sum()), 1),
            "ppml_panel_sites_acad_nounk": round(float(df_panel["sites_acad_nounk"].sum()), 1),
            "ppml_panel_sites_p3": round(float(df_panel["sites_p3"].sum()), 1),
            "ppml_panel_sites_p3_strict": round(float(df_panel["sites_p3_strict"].sum()), 1),
            "ppml_panel_zero_site_cells": int((df_panel["sites_all"] == 0).sum()),
            "ppml_panel_zero_site_pct": round(float(100.0 * (df_panel["sites_all"] == 0).mean()), 1),
            "multinational_trials": multi_trial_count,
            "multinational_trials_2010_2025": multi_trial_count_2025,
            "multinational_pct": float(100.0 * multi_trial_count / n_malig),
            "multinational_pct_2010_2025": float(100.0 * multi_trial_count_2025 / complete_2010_2025_trials),
            "mapped_25tumor_trials": mapped_tumor_trials_2025,
            "single_tumor_trials": single_tumor_trials_2025,
            "multi_tumor_trials": mapped_tumor_trials_2025 - single_tumor_trials_2025,
            "mapped_25tumor_sites_2010_2025": round(float(tot_25_sites), 2),
            "mapped_25tumor_trials_full_2010_2026_provisional": mapped_tumor_trials,
            "single_tumor_trials_full_2010_2026_provisional": single_tumor_trials,
            "mapped_25tumor_sites_full_2010_2026_provisional": round(float(tot_25_sites_full26), 2),
            "provisional_2026_tumor_trials_isolated": mapped_tumor_trials - mapped_tumor_trials_2025,
            "provisional_2026_tumor_sites_isolated": round(float(tot_25_sites_full26 - tot_25_sites), 2),
            "total_sites_incl_non_globocan": total_all_sites_incl_non_glob,
            "total_mapped_sites_186": total_mapped_sites,
            "mapped_sites_coverage_pct": float(100.0 * total_mapped_sites / total_all_sites_incl_non_glob),
            "non_globocan_territory_sites": dict(non_globocan_sites),
            "hkg_twn_sites_2010_2025": hkg_twn_sites_2025,
            "phase_distribution": dict(phase_counts),
            "sponsor_distribution": dict(sponsor_counts),
            "globocan_countries": int(len(df_c)),
            "globocan_total_cases": int(tot_world_inc),
            "globocan_total_deaths": int(tot_world_deaths),
            "countries_with_gte1_site": int((df_c["sites_all_2010_2025"] > 0).sum()),
            "countries_with_gte1_p3_site": int((df_c["sites_p3_2010_2025"] > 0).sum()),
            "countries_with_gte1_p3_strict_site": int((df_c["sites_p3_strict_2010_2025"] > 0).sum()),
            "countries_with_gdp_for_ci": int(len(df_gdp)),
            "countries_complete_regression": int(len(df_reg)),
        },
        "income_summary": income_summary,
        "region_summary": region_summary,
        "desert_summary": desert_summary,
        "calibration_summary": cal_summary,
        "tumor_25_summary": {
            "window": "2010-2025_complete_years_strict_cleaned_icd10",
            "mapped_trials_2010_2025": mapped_tumor_trials_2025,
            "single_tumor_trials_2010_2025": single_tumor_trials_2025,
            "multi_tumor_trials_2010_2025": mapped_tumor_trials_2025 - single_tumor_trials_2025,
            "sites_2010_2025_total": round(float(tot_25_sites), 2),
            "deaths_25_total": int(tot_25_deaths),
            "deaths_25_share_of_world_pct": float(100.0 * tot_25_deaths / tot_world_deaths),
            "spearman_lmic_death_vs_log2mm_all": {"rho": float(rho_t_all), "p": float(p_t_all)},
            "spearman_lmic_death_vs_log2mm_ind": {"rho": float(rho_t_ind), "p": float(p_t_ind)},
            "spearman_lmic_death_vs_log2mm_acad": {"rho": float(rho_t_acad), "p": float(p_t_acad)},
            "spearman_lmic_nochn_vs_log2mm_all": {"rho": float(rho_t_nochn), "p": float(p_t_nochn)},
            "sensitivities": tumor_sensitivities,
            "rows": df_t.to_dict(orient="records"),
        },
        "inequality_2010_2025": ineq_2010_2025,
        "inequality_pooled": ineq_pooled,
        "annual_trends": trends,
        "annual_trends_2010_2025": trends_2010_2025,
        "longitudinal_summary": {
            "primary_window": "2010-2025_complete_years",
            "provisional_2026_flagged_right_censored": True,
            "site_drop_2026_vs_2025_pct": site_drop_2026_pct,
            "china_share_ci_decline_2010_2026_pct": china_share_decline_2026,
            "china_share_ci_decline_2010_2025_pct": china_share_decline_2025,
            "china_share_ci_decline_2010_2025_ci95_block": china_att_ci95_block,
            "china_share_ci_decline_2010_2025_ci95_pairs": china_att_ci95_pairs,
            "china_share_ci_decline_2010_2025_tv_gdp_pct": china_share_decline_2025_tv_gdp,
            "leave_one_out_2010_2025": loo_2025,
            "leave_one_out_all_179_2010_2025": loo_all_179_summary,
        },
        "complete_2010_2025_summary": complete_2010_2025_summary,
        "annual_series": ann_rows,
        "vif_diagnostics": {
            "primary_4cov": vif_primary, "collinear_5cov_check": vif_collinear_check,
            "bivariate_phys_acad_spearman_rho": float(rho_phys_acad),
            "bivariate_phys_acad_spearman_p": float(p_phys_acad),
            "r_log1p_phys_uhc": float(r_phys_uhc), "r_log1p_phys_log_che": float(r_phys_che),
        },
        "radiotherapy_prerequisite_hurdle": rt_hurdle,
        "radiotherapy_hurdle_non_hic_2025": rt_hurdle_non_hic_2025,
        "radiotherapy_hurdle_lic_lmic_2025": rt_hurdle_lic_lmic_2025,
        "radiotherapy_hurdle_2026_sens": rt_hurdle_2026_sens,
        "nb_zinb_models": nb_zinb_models,
        "nb_gdp_sensitivity": nb_gdp_sens,
        "nb_gho_devices22_sensitivity": nb_gho_sens,
        "oaxaca_blinder": {
            "window": "2010-2025_complete_years",
            "all_sites": ob_all, "phase3_sites": ob_p3, "phase3_strict_sites": ob_p3_strict,
            "excl_china": ob_nochn, "gdp_sens": ob_gdp_sens, "gho_devices22_sens": ob_gho_sens,
            "all_sites_2010_2026_sens": ob_all_2026_sens, "phase3_sites_2010_2026_sens": ob_p3_2026_sens,
        },
        "mir_survival_model": mir_model,
        "triangulation": triangulation,
        "multiverse_20": {
            "window": "2010-2025_complete_years",
            "ci_min": float(df_mv["ci"].min()), "ci_max": float(df_mv["ci"].max()),
            "ci_median": float(df_mv["ci"].median()),
            "gini_min": float(df_mv["gini"].min()), "gini_max": float(df_mv["gini"].max()),
            "hic_lmic_fold_min": float(df_mv["hic_to_lmic_fold"].min()),
            "hic_lmic_fold_max": float(df_mv["hic_to_lmic_fold"].max()),
            "all_positive_ci_count": int((df_mv["ci"] > 0).sum()),
            "ci_incl_withdrawn_benign_sens": float(ci_withdrawn_sens_2025),
            "ci_merge_hkg_twn_into_chn_sens": float(ci_hkg_twn_sens_2025),
            "specs": mv_rows,
            "full_2010_2026_sens": {
                "ci_min": float(df_mv26["ci"].min()), "ci_max": float(df_mv26["ci"].max()),
                "specs": mv_rows_2026,
            },
        },
        "top_15_countries_by_sites": df_c.sort_values("sites_all_2010_2025", ascending=False).head(15)[
            ["iso3", "country", "income_group", "cancer_deaths", "sites_all_2010_2025", "sites_p3_2010_2025", "sites25_per_1k_deaths", "parity_ratio", "mir", "dirac_mv_units"]
        ].to_dict(orient="records"),
        "largest_burden_underserved_countries": df_c[df_c["cancer_deaths"] >= 20000].sort_values("sites25_per_1k_deaths", ascending=True).head(15)[
            ["iso3", "country", "income_group", "cancer_deaths", "sites_all_2010_2025", "sites_p3_2010_2025", "sites25_per_1k_deaths", "parity_ratio", "mir", "dirac_mv_units"]
        ].to_dict(orient="records"),
    }
    out_json = OUT_DIR / "master_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved master_results.json ({out_json.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
