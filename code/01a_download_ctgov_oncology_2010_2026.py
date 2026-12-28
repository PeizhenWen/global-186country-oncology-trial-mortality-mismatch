#!/usr/bin/env python3
"""
Global Oncology Trial Footprint Study — Part 1A Real Public Data Acquisition:
1. Complete unsampled ClinicalTrials.gov API v2 census of ALL interventional oncology trials
   started >= 2010-01-01 (~77,309 trials, zero subsampling, zero cap truncation).
2. External Geographic Accrual Calibration cohort: Phase III multinational oncology trials
   with posted country/region baseline participant accrual tables in resultsSection.
"""
import gzip
import json
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw_data"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def get_json(url, retries=5, timeout=45):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Academic Health Policy Research)", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = 2.0 * (attempt + 1)
            print(f"  [RETRY {attempt+1}] {e} — sleeping {wait:.0f}s", flush=True)
            time.sleep(wait)


def download_ctgov_all_oncology():
    print("[1/2] Downloading 100% unsampled ClinicalTrials.gov v2 interventional oncology trials (2010-2026)...", flush=True)
    base_url = "https://clinicaltrials.gov/api/v2/studies"
    fields = ",".join([
        "NCTId", "StudyType", "StartDate", "PrimaryCompletionDate", "Phase",
        "OverallStatus", "LeadSponsorClass", "LeadSponsorName",
        "EnrollmentCount", "EnrollmentType", "Condition", "InterventionType",
        "LocationCountry", "LocationFacility", "HasResults", "SecondaryIdInfo",
    ])
    params_base = {
        "query.cond": "Neoplasms",
        "filter.advanced": "AREA[StudyType]INTERVENTIONAL AND AREA[StartDate]RANGE[2010-01-01,MAX]",
        "pageSize": "1000",
        "countTotal": "true",
        "fields": fields,
    }

    records = []
    next_tok = None
    total_reported = None
    page = 0
    t0 = time.time()

    while True:
        params = dict(params_base)
        if next_tok:
            params["pageToken"] = next_tok
            params.pop("countTotal", None)
        url = base_url + "?" + urllib.parse.urlencode(params)
        data = get_json(url)
        if total_reported is None:
            total_reported = data.get("totalCount")
            print(f"  API totalCount reported: {total_reported:,}", flush=True)
        studies = data.get("studies") or []
        for st in studies:
            ps = st.get("protocolSection") or {}
            idm = ps.get("identificationModule") or {}
            sm = ps.get("statusModule") or {}
            dm = ps.get("designModule") or {}
            spm = ps.get("sponsorCollaboratorsModule") or {}
            cm = ps.get("conditionsModule") or {}
            arm = ps.get("armsInterventionsModule") or {}
            clm = ps.get("contactsLocationsModule") or {}

            nct = idm.get("nctId", "")
            sdate = (sm.get("startDateStruct") or {}).get("date", "")
            pcdate = (sm.get("primaryCompletionDateStruct") or {}).get("date", "")
            status = sm.get("overallStatus", "")
            phases = dm.get("phases") or []
            enr_info = dm.get("enrollmentInfo") or {}
            enr_n = enr_info.get("count")
            enr_type = enr_info.get("type", "")
            ls = spm.get("leadSponsor") or {}
            sp_cls = ls.get("class", "")
            conds = cm.get("conditions") or []
            itypes = sorted({(x.get("type") or "") for x in (arm.get("interventions") or []) if x.get("type")})
            sec_ids = [(x.get("id") or "") for x in (idm.get("secondaryIdInfos") or []) if x.get("id")]

            # Exact site count per country!
            c_sites = Counter()
            for loc in (clm.get("locations") or []):
                co = (loc.get("country") or "").strip()
                if co:
                    c_sites[co] += 1

            records.append({
                "nct": nct,
                "sdate": sdate,
                "pcdate": pcdate,
                "status": status,
                "phases": phases,
                "enr": enr_n,
                "enr_type": enr_type,
                "sp_cls": sp_cls,
                "conds": conds,
                "itypes": itypes,
                "c_sites": dict(c_sites),
                "has_res": bool(st.get("hasResults")),
                "sec_ids": sec_ids[:8],
            })
        page += 1
        if page % 10 == 0 or not data.get("nextPageToken"):
            print(f"  Page {page:3d}: {len(records):,}/{total_reported or 0:,} ({time.time()-t0:.1f}s)", flush=True)
        next_tok = data.get("nextPageToken")
        if not next_tok or not studies:
            break
        time.sleep(0.18)

    out_p = RAW_DIR / "ctgov_oncology_interventional_2010_2026.json.gz"
    payload = {
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "query": params_base["query.cond"],
        "filter_advanced": params_base["filter.advanced"],
        "api_total_count": total_reported,
        "downloaded_count": len(records),
        "records": records,
    }
    with gzip.open(out_p, "wt", encoding="utf-8") as gz:
        json.dump(payload, gz)
    print(f"  [SAVED] {out_p.name} ({out_p.stat().st_size / 1e6:.2f} MB; {len(records):,} trials)", flush=True)
    return records


def download_geographic_accrual_calibration(records):
    """Fetch posted country-level baseline participant counts from Phase III multinational trials with HasResults=True."""
    print("[2/2] Fetching Phase III multinational resultsSection country-accrual calibration cohort...", flush=True)
    # Identify completed multinational (>=5 countries) Phase III trials with posted results
    cands = [
        r for r in records
        if r["has_res"] and "PHASE3" in r["phases"] and len(r["c_sites"]) >= 5 and (r["enr"] or 0) >= 200
    ]
    # Sort deterministically by NCT ID and inspect up to 120 to collect >= 40 clean country-level accrual tables
    cands.sort(key=lambda x: x["nct"])
    # Spread across years 2012-2023 deterministically (every k-th candidate)
    step = max(1, len(cands) // 130)
    sample = cands[::step][:130]
    print(f"  Eligible multinational Phase III w/ results: {len(cands):,}; auditing {len(sample)} for country-level baseline tables...", flush=True)

    calibrated = []
    for idx, r in enumerate(sample, 1):
        nct = r["nct"]
        url = f"https://clinicaltrials.gov/api/v2/studies/{nct}?fields=NCTId,BaselineCharacteristicsModule"
        try:
            d = get_json(url, retries=3, timeout=20)
        except Exception:
            continue
        bm = (d.get("resultsSection") or {}).get("baselineCharacteristicsModule") or {}
        measures = bm.get("measures") or []
        country_counts = {}
        for ms in measures:
            title = (ms.get("title") or "").lower()
            if "region of enrollment" in title or "country" in title or "geographic" in title:
                # Look for per-country classes/categories
                for cls in (ms.get("classes") or []):
                    ctit = (cls.get("title") or "").strip()
                    cats = cls.get("categories") or []
                    # Case A: class title is a country and single category has Total group measurement
                    if ctit and len(cats) == 1:
                        mvs = cats[0].get("measurements") or []
                        # Take last group if Total, or sum across arms
                        tot_v = None
                        for mv in mvs:
                            if str(mv.get("groupId","")).endswith("999") or len(mvs) == 1:
                                try:
                                    tot_v = float(mv.get("value"))
                                except Exception:
                                    pass
                        if tot_v is None:
                            vals = []
                            for mv in mvs:
                                try:
                                    vals.append(float(mv.get("value")))
                                except Exception:
                                    pass
                            # Avoid double-counting Total group if present
                            groups = bm.get("groups") or []
                            tot_gid = next((g["id"] for g in groups if "total" in (g.get("title") or "").lower()), None)
                            if tot_gid:
                                for mv in mvs:
                                    if mv.get("groupId") == tot_gid:
                                        try:
                                            tot_v = float(mv.get("value"))
                                        except Exception:
                                            pass
                            elif vals:
                                tot_v = sum(vals)
                        if tot_v is not None and tot_v > 0:
                            country_counts[ctit] = tot_v
                    else:
                        # Case B: categories are countries
                        groups = bm.get("groups") or []
                        tot_gid = next((g["id"] for g in groups if "total" in (g.get("title") or "").lower()), None)
                        for cat in cats:
                            cname = (cat.get("title") or "").strip()
                            if not cname:
                                continue
                            mvs = cat.get("measurements") or []
                            tot_v = None
                            if tot_gid:
                                for mv in mvs:
                                    if mv.get("groupId") == tot_gid:
                                        try:
                                            tot_v = float(mv.get("value"))
                                        except Exception:
                                            pass
                            else:
                                vals = []
                                for mv in mvs:
                                    try:
                                        vals.append(float(mv.get("value")))
                                    except Exception:
                                        pass
                                if vals:
                                    tot_v = sum(vals)
                            if tot_v is not None and tot_v > 0:
                                country_counts[cname] = tot_v
                if len(country_counts) >= 4:
                    break
        if len(country_counts) >= 4:
            calibrated.append({
                "nct": nct,
                "enr_total": r["enr"],
                "c_sites": r["c_sites"],
                "posted_country_accrual": country_counts,
            })
        if idx % 30 == 0:
            print(f"  Checked {idx}/{len(sample)} -> {len(calibrated)} trials with posted country accrual tables", flush=True)
        time.sleep(0.12)

    out_cal = RAW_DIR / "ctgov_phase3_country_accrual_calibration.json"
    out_cal.write_text(json.dumps({
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eligible_pool": len(cands),
        "audited_count": len(sample),
        "trials_with_posted_country_tables": len(calibrated),
        "trials": calibrated,
    }, indent=2), encoding="utf-8")
    print(f"  [SAVED] {out_cal.name} ({len(calibrated)} trials with exact posted country accrual tables)", flush=True)


def main():
    recs = download_ctgov_all_oncology()
    download_geographic_accrual_calibration(recs)
    print("[DONE] Part 1A CT.gov acquisition complete.", flush=True)


if __name__ == "__main__":
    main()
