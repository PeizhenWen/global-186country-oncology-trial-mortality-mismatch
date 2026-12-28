#!/usr/bin/env python3
"""
Global Oncology Trial Footprint Study — Part 1B Real Public Data Acquisition:
1. Official IARC GLOBOCAN 2024 v3 complete 185-country x 41-cancer Incidence + Mortality + Population + ASR + 95% UIs
2. Official IAEA DIRAC 2026 global radiotherapy centers & megavoltage machine census
3. Official World Bank Open Data API v2 (Income Group, GDP/capita, Health Expenditure/capita, OOP%, Population)
4. Official WHO GHO OData API (Physician density, Radiotherapy units, UHC index, Cancer Registry & Action Plan)
5. Independent Non-US Clinical Trial Registries:
   - Official EU CTIS Public API (all cancer clinical trials)
   - Official ISRCTN Open XML API (cancer clinical trials)
"""
import gzip
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_data"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def fetch_bytes(url, method="GET", data=None, headers=None, retries=4, timeout=45):
    hdrs = headers or {"User-Agent": "Mozilla/5.0 (Academic Health Policy Research)", "Accept": "application/json, */*"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))


def download_globocan_2024():
    print("[1/5] Downloading official IARC GLOBOCAN 2024 v3 (185 countries x all cancer sites inc+mort)...", flush=True)
    base = "https://canapi.iarc.who.int/api/globocan/v3/2024"
    pops = json.loads(fetch_bytes(f"{base}/meta/populations/all/").decode("utf-8"))
    (RAW_DIR / "globocan_2024_meta_populations.json").write_text(json.dumps(pops, indent=2), encoding="utf-8")

    cancers = json.loads(fetch_bytes(f"{base}/meta/cancers/all/").decode("utf-8"))
    (RAW_DIR / "globocan_2024_meta_cancers.json").write_text(json.dumps(cancers, indent=2), encoding="utf-8")

    # Single complete endpoint for all countries x all cancers (type 0 = incidence, type 1 = mortality, sex 0 = both)
    raw_all = fetch_bytes(f"{base}/data/rate/0_1/0/all/all/?group_CRC=1&include_nmsc=1&include_nmsc_other=1", timeout=60)
    data_all = json.loads(raw_all.decode("utf-8"))
    out_gz = RAW_DIR / "globocan_2024_all_countries_all_cancers_inc_mort.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as gz:
        json.dump(data_all, gz)
    print(f"  [SAVED] GLOBOCAN 2024: {len(pops)} pop entries, {len(cancers)} cancers, {len(data_all.get('dataset',[])):,} country-cancer rows", flush=True)


def download_iaea_dirac_2026():
    print("[2/5] Downloading official IAEA DIRAC 2026 global radiotherapy infrastructure census...", flush=True)
    raw = fetch_bytes("https://dirac.iaea.org/api/DataGridWebApi/GetCountriesAndRegions")
    data = json.loads(raw.decode("utf-8"))
    out_p = RAW_DIR / "iaea_dirac_2026_countries_radiotherapy.json"
    out_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  [SAVED] {out_p.name}: {len(data.get('data', []))} DIRAC country/region rows", flush=True)


def download_worldbank_macro():
    print("[3/5] Downloading World Bank v2 country classifications & macro/health indicators...", flush=True)
    countries_raw = json.loads(fetch_bytes("https://api.worldbank.org/v2/country?format=json&per_page=400").decode("utf-8"))
    countries = countries_raw[1] if isinstance(countries_raw, list) and len(countries_raw) > 1 else []

    indicators = {
        "gdp_pc_usd": "NY.GDP.PCAP.CD",
        "gdp_ppp_pc": "NY.GDP.PCAP.PP.CD",
        "che_pc_usd": "SH.XPD.CHEX.PC.CD",
        "oop_pct": "SH.XPD.OOPC.CH.ZS",
        "pop_total": "SP.POP.TOTL",
        "life_exp": "SP.DYN.LE00.IN",
    }
    ind_data = {}
    for key, code in indicators.items():
        url = f"https://api.worldbank.org/v2/country/all/indicator/{code}?date=2018:2025&format=json&per_page=3000"
        d = json.loads(fetch_bytes(url).decode("utf-8"))
        rows = d[1] if isinstance(d, list) and len(d) > 1 and d[1] else []
        # Keep most recent non-null value per ISO3 country
        latest = {}
        for r in rows:
            iso3 = r.get("countryiso3code") or ""
            val = r.get("value")
            yr = int(r.get("date") or 0)
            if iso3 and val is not None:
                if iso3 not in latest or yr > latest[iso3]["year"]:
                    latest[iso3] = {"value": float(val), "year": yr}
        ind_data[key] = latest
        print(f"  WB {code} ({key}): {len(latest)} economies", flush=True)
        time.sleep(0.15)

    out_p = RAW_DIR / "worldbank_2026_countries_macro.json"
    out_p.write_text(json.dumps({
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "countries": countries,
        "indicators": ind_data,
    }, indent=2), encoding="utf-8")
    print(f"  [SAVED] {out_p.name}", flush=True)


def download_who_gho():
    print("[4/5] Downloading WHO GHO OData health workforce, radiotherapy, UHC, and cancer registry indicators...", flush=True)
    gho_codes = {
        "physicians_per_10k": "HWF_0001",
        "radiotherapy_per_m": "DEVICES22",
        "uhc_index": "UHC_INDEX_REPORTED",
        "cancer_registry_national": "NCD_CCS_CancerRegNational",
        "cancer_action_plan": "NCD_CCS_CancerPlan",
    }
    out = {"fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "indicators": {}}
    for key, code in gho_codes.items():
        url = f"https://ghoapi.azureedge.net/api/{code}"
        d = json.loads(fetch_bytes(url, timeout=45).decode("utf-8"))
        vals = d.get("value") or []
        latest = {}
        for r in vals:
            if r.get("SpatialDimType") != "COUNTRY":
                continue
            iso3 = r.get("SpatialDim") or ""
            yr = int(r.get("TimeDim") or 0)
            val = r.get("NumericValue") if r.get("NumericValue") is not None else r.get("Value")
            if iso3 and val is not None:
                if iso3 not in latest or yr > latest[iso3]["year"]:
                    latest[iso3] = {"value": val, "year": yr}
        out["indicators"][key] = latest
        print(f"  WHO GHO {code} ({key}): {len(latest)} countries", flush=True)
        time.sleep(0.15)
    out_p = RAW_DIR / "who_gho_2026_workforce_uhc_cancer_capacity.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  [SAVED] {out_p.name}", flush=True)


def download_non_us_registries():
    print("[5/5] Downloading independent non-US trial registries (EU CTIS + ISRCTN) for triangulation...", flush=True)
    # A. EU CTIS public API (all cancer trials, page size 100)
    eu_trials = []
    page = 1
    total_eu = None
    while True:
        payload = json.dumps({"pagination": {"page": page, "size": 100}, "searchCriteria": {"containAll": "cancer"}}).encode()
        hdrs = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json", "Accept": "application/json"}
        res = json.loads(fetch_bytes("https://euclinicaltrials.eu/ctis-public-api/search", method="POST", data=payload, headers=hdrs).decode("utf-8"))
        pg = res.get("pagination") or {}
        if total_eu is None:
            total_eu = pg.get("totalRecords", 0)
            print(f"  EU CTIS totalRecords: {total_eu:,}", flush=True)
        rows = res.get("data") or []
        for r in rows:
            eu_trials.append({
                "ctNumber": r.get("ctNumber"),
                "status": r.get("ctStatus"),
                "title": (r.get("ctTitle") or "")[:180],
                "sponsor": r.get("sponsor"),
                "sponsorType": r.get("sponsorType"),
                "decisionDate": r.get("decisionDate"),
                "startDate": r.get("startDateEU"),
                "phase": r.get("trialPhase"),
                "countries": r.get("memberStatesConcerned") or r.get("countries") or [],
                "conditions": r.get("conditions"),
                "totalNumberEnrolled": r.get("totalNumberEnrolled"),
            })
        if not pg.get("nextPage") or not rows or page >= 40:
            break
        page += 1
        time.sleep(0.15)
    out_eu = RAW_DIR / "eu_ctis_oncology_trials_2026.json.gz"
    with gzip.open(out_eu, "wt", encoding="utf-8") as gz:
        json.dump({"fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "total_reported": total_eu, "downloaded": len(eu_trials), "trials": eu_trials}, gz)
    print(f"  [SAVED] {out_eu.name}: {len(eu_trials):,}/{total_eu:,} EU CTIS trials", flush=True)

    # B. ISRCTN Open XML API (100% complete curated conditionCategory:"Cancer", single clean request)
    url = "https://www.isrctn.com/api/query/format/default?q=" + urllib.parse.quote('conditionCategory:"Cancer"') + "&limit=4500"
    xml_b = fetch_bytes(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/xml, */*"}, timeout=120)
    root = ET.fromstring(xml_b)
    total_isr = int(root.attrib.get("totalCount", "0"))
    print(f"  ISRCTN conditionCategory:Cancer totalCount: {total_isr:,}", flush=True)
    ft_list = root.findall(".//{*}fullTrial")
    isr_trials = []
    seen_ids = set()
    for ft in ft_list:
        tid = (ft.findtext(".//{*}isrctn") or "").strip()
        if not tid or tid in seen_ids:
            continue
        seen_ids.add(tid)
        sdate = ft.findtext(".//{*}overallStartDate") or ""
        phase = ft.findtext(".//{*}phase") or ""
        st_type = ft.findtext(".//{*}primaryStudyDesign") or ""
        enr = ft.findtext(".//{*}targetEnrolment") or ""
        countries = [c.text.strip() for c in ft.findall(".//{*}country") if c.text and c.text.strip()]
        nct_ref = ft.findtext(".//{*}clinicalTrialsGovNumber") or ""
        conds = [c.text.strip() for c in ft.findall(".//{*}condition") if c.text and c.text.strip()]
        isr_trials.append({
            "isrctn": tid, "sdate": sdate[:10], "phase": phase.strip(),
            "design": st_type.strip(), "enr": enr.strip(),
            "countries": sorted(set(countries)), "nct_ref": nct_ref.strip(),
            "conds": conds[:4],
        })
    out_isr = RAW_DIR / "isrctn_cancer_trials_2026.json.gz"
    with gzip.open(out_isr, "wt", encoding="utf-8") as gz:
        json.dump({"fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "query": 'conditionCategory:"Cancer"', "total_reported": total_isr, "downloaded": len(isr_trials), "trials": isr_trials}, gz)
    print(f"  [SAVED] {out_isr.name}: {len(isr_trials):,}/{total_isr:,} unique ISRCTN cancer trials", flush=True)


def main():
    download_globocan_2024()
    download_iaea_dirac_2026()
    download_worldbank_macro()
    download_who_gho()
    download_non_us_registries()
    print("[DONE] Part 1B macro/burden/DIRAC/registry acquisition complete.", flush=True)


if __name__ == "__main__":
    main()
