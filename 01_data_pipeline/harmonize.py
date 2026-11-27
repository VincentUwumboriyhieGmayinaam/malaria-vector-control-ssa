"""Harmonize DHS/MIS recode files (PR, IR, HR, KR) across sub-Saharan African
surveys into two analysis files:
  children_u5  : one row per de facto child under 5 (PR), with household ITN
                 data (HR), mother's characteristics (IR) and fever/treatment (KR)
  women_15_49  : one row per interviewed woman (IR), with her own net use and
                 household characteristics (PR/HR)
Each survey is written to out/<type>/<survey_key>.parquet; combine.py pools them.
"""
from paths import ROOT, ML, RAW  # noqa: E402
import csv
import os
import sys
import traceback

import numpy as np
import pandas as pd

import dhsread as d

SRC = RAW
OUT = f"{ROOT}/out"

META = {}
for r in csv.DictReader(open(f"{ROOT}/file_survey.csv")):
    META.setdefault(r["survey_key"], {}).setdefault("files", {})[r["type"]] = r["file"]
    META[r["survey_key"]].update({k: r[k] for k in ("survey_id", "survey_year", "survey_type", "country", "year_label", "cc")})

HH_VARS = ["hv000", "hv001", "hv002", "hv005", "hv006", "hv007", "hv008", "hv009", "hv012", "hv013",
           "hv014", "hv021", "hv022", "hv023", "hv024", "hv025", "hv040", "hv042", "hv201", "hv205",
           "hv206", "hv213", "hv214", "hv215", "hv219", "hv220", "hv226", "hv227", "hv253", "hv270", "hv271"]
PR_VARS = HH_VARS + ["hvidx", "hv103", "hv104", "hv105", "hc1", "hc27", "hc53", "hc56", "hc57", "hc60", "hc61",
                     "hml12", "hml16", "hml18", "hml32", "hml35", "ha53", "ha54", "ha56", "ha57"]
IR_VARS = ["v000", "v001", "v002", "v003", "v005", "v006", "v007", "v008", "v012", "v013", "v021", "v022",
           "v023", "v024", "v025", "v106", "v130", "v131", "v155", "v190", "v201", "v213", "v214", "v218",
           "v453", "v456", "v457", "v481", "v501", "m14_1", "m49a_1", "ml1_1", "b3_01", "b19_01", "ml101", "v461"]
KR_VARS = ["v001", "v002", "v003", "b16", "b4", "b8", "hw1", "h22", "h32z", "ml13e", "ml0", "h47"]
LABELLED = ["hv024", "hv201", "hv205", "hv226", "hv213", "hv214", "hv215", "v024", "v130", "v131"]



def safe_merge(left, right, left_on, right_on):
    """Left join that never duplicates rows: drops right rows with missing/duplicate keys."""
    right = right.dropna(subset=right_on).drop_duplicates(right_on)
    n = len(left)
    out = left.merge(right, left_on=left_on, right_on=right_on, how="left")
    assert len(out) == n, "merge changed row count"
    return out

def path(fname):
    for ext in (".zip", ".ZIP"):
        p = os.path.join(SRC, fname + ext)
        if os.path.exists(p):
            return p
    return None


def num(s, missing=()):
    s = pd.to_numeric(s, errors="coerce")
    if missing:
        s = s.where(~s.isin(missing))
    return s


def yesno(s, yes, no):
    return pd.Series(np.where(s.isin(yes), 1.0, np.where(s.isin(no), 0.0, np.nan)), index=s.index)


def add_labels(df, labels, cols):
    for v in cols:
        if v in df:
            df[v + "_label"] = d.lab(df[v], labels, v)
    return df


def fix_year(y):
    y = num(y)
    return y.where(y >= 100, y + 1900)


def improved_water(code):
    imp = [10, 11, 12, 13, 14, 15, 20, 21, 30, 31, 41, 51, 61, 62, 71, 72, 73]
    unimp = [32, 40, 42, 43, 96]
    return yesno(code, imp, unimp)


def improved_toilet(code):
    imp = [10, 11, 12, 13, 15, 20, 21, 22, 41]
    unimp = [14, 23, 30, 31, 42, 43, 96]
    return yesno(code, imp, unimp)


def clean_fuel(code):
    return yesno(code, [1, 2, 3, 4], [5, 6, 7, 8, 9, 10, 11, 12, 96])


def household_itn(hr_path):
    if not hr_path:
        return None
    df, _, found = d.read_zip(hr_path, ["hv001", "hv002", "hml1"], prefix_match=("hml10_",))
    itn_cols = [c for c in found if c.startswith("hml10_")]
    out = df[["hv001", "hv002"]].copy()
    out["hh_n_nets"] = num(df["hml1"], (98, 99)) if "hml1" in df else np.nan
    out["hh_n_itn"] = (df[itn_cols] == 1).sum(axis=1).astype(float) if itn_cols else np.nan
    return out


def survey_cols(df, key, m):
    df.insert(0, "survey_key", key)
    df.insert(1, "survey_id", m["survey_id"])
    df.insert(2, "country", m["country"])
    df.insert(3, "country_code", m["cc"])
    df.insert(4, "survey_type", m["survey_type"])
    df.insert(5, "survey_year", int(m["survey_year"]))
    df.insert(6, "survey_year_label", m["year_label"])
    return df


def household_block(pr):
    h = pd.DataFrame(index=pr.index)
    h["cluster"] = pr["hv001"]
    h["household"] = pr["hv002"]
    h["weight"] = pr["hv005"] / 1e6
    h["psu"] = pr["hv021"] if "hv021" in pr else pr["hv001"]
    if "hv022" in pr and pr["hv022"].notna().any():
        h["strata"] = pr["hv022"]
    elif "hv023" in pr:
        h["strata"] = pr["hv023"]
    else:
        h["strata"] = np.nan
    h["interview_month"] = pr.get("hv006")
    h["interview_year"] = fix_year(pr["hv007"]) if "hv007" in pr else np.nan
    h["interview_cmc"] = pr.get("hv008")
    h["region"] = pr.get("hv024_label")
    h["urban"] = yesno(pr["hv025"], [1], [2]) if "hv025" in pr else np.nan
    h["altitude_m"] = num(pr["hv040"], (9999,)) if "hv040" in pr else np.nan
    h["hh_head_male"] = yesno(pr["hv219"], [1], [2]) if "hv219" in pr else np.nan
    h["hh_head_age"] = num(pr["hv220"], (97, 98, 99)) if "hv220" in pr else np.nan
    h["hh_members"] = pr.get("hv009")
    h["hh_members_defacto"] = pr.get("hv013")
    h["hh_children_u5"] = pr.get("hv014")
    h["water_source"] = pr.get("hv201_label")
    h["improved_water"] = improved_water(pr["hv201"]) if "hv201" in pr else np.nan
    h["toilet_type"] = pr.get("hv205_label")
    h["improved_toilet"] = improved_toilet(pr["hv205"]) if "hv205" in pr else np.nan
    h["cooking_fuel"] = pr.get("hv226_label")
    h["clean_fuel"] = clean_fuel(pr["hv226"]) if "hv226" in pr else np.nan
    h["electricity"] = yesno(pr["hv206"], [1], [0]) if "hv206" in pr else np.nan
    h["floor_material"] = pr.get("hv213_label")
    h["wall_material"] = pr.get("hv214_label")
    h["roof_material"] = pr.get("hv215_label")
    h["wealth_quintile"] = pr.get("hv270")
    h["wealth_score"] = pr.get("hv271")
    h["hh_has_any_net"] = yesno(pr["hv227"], [1], [0]) if "hv227" in pr else np.nan
    h["hh_irs_12m"] = yesno(pr["hv253"], [1], [0]) if "hv253" in pr else np.nan
    return h


def mother_block(ir):
    m = pd.DataFrame({"v001": ir["v001"], "v002": ir["v002"], "v003": ir["v003"]})
    m["mother_age"] = ir.get("v012")
    m["mother_education"] = ir.get("v106")
    m["mother_literacy"] = num(ir["v155"], (3, 4, 9)) if "v155" in ir else np.nan
    m["mother_religion"] = ir.get("v130_label")
    m["mother_ethnicity"] = ir.get("v131_label")
    m["mother_parity"] = ir.get("v201")
    m["mother_living_children"] = ir.get("v218")
    m["mother_marital_status"] = ir.get("v501")
    m["mother_pregnant_now"] = yesno(ir["v213"], [1], [0]) if "v213" in ir else np.nan
    m["mother_health_insurance"] = yesno(ir["v481"], [1], [0]) if "v481" in ir else np.nan
    m["mother_anc_visits"] = num(ir["m14_1"], (98, 99)) if "m14_1" in ir else np.nan
    m["mother_iptp_any"] = yesno(ir["m49a_1"], [1], [0]) if "m49a_1" in ir else np.nan
    return m


def process(key):
    m = META[key]
    f = m["files"]
    pr_p = path(f["PR"]) if "PR" in f else None
    ir_p = path(f["IR"]) if "IR" in f else None
    hr_p = path(f["HR"]) if "HR" in f else None
    kr_p = path(f["KR"]) if "KR" in f else None
    status = {"survey_key": key, "survey_id": m["survey_id"],
              "PR": bool(pr_p), "IR": bool(ir_p), "HR": bool(hr_p), "KR": bool(kr_p),
              "children": 0, "women": 0, "note": ""}
    hh_itn = household_itn(hr_p)

    ir = None
    if ir_p:
        ir, irl, _ = d.read_zip(ir_p, IR_VARS)
        if ir["v001"].isna().mean() > 0.01 or ir["v003"].isna().mean() > 0.01:
            raise ValueError("IR id variables failed to parse")
        ir = add_labels(ir, irl, ["v024", "v130", "v131"])

    pr = None
    if pr_p:
        pr, prl, _ = d.read_zip(pr_p, PR_VARS)
        if pr["hv001"].isna().mean() > 0.01 or ("hvidx" in pr and pr["hvidx"].isna().mean() > 0.01):
            raise ValueError("PR id variables failed to parse")
        pr = add_labels(pr, prl, ["hv024", "hv201", "hv205", "hv226", "hv213", "hv214", "hv215"])

    # ---------------- children under 5 ----------------
    if pr is not None:
        age = pr["hv105"] if "hv105" in pr else pd.Series(np.nan, index=pr.index)
        kids = pr[(pr.get("hv103", 1) == 1) & (age < 5)].copy()
        c = household_block(kids)
        c.insert(2, "line", kids["hvidx"])
        c["child_sex_male"] = yesno(kids["hv104"], [1], [2]) if "hv104" in kids else np.nan
        c["child_age_years"] = kids["hv105"]
        c["child_age_months"] = num(kids["hc1"], (98, 99)) if "hc1" in kids else np.nan
        c["selected_for_testing"] = yesno(kids["hv042"], [1], [0]) if "hv042" in kids else np.nan
        c["rdt_result_code"] = kids.get("hml35")
        c["malaria_rdt_pos"] = yesno(kids["hml35"], [1], [0]) if "hml35" in kids else np.nan
        c["microscopy_result_code"] = kids.get("hml32")
        c["malaria_micro_pos"] = yesno(kids["hml32"], [1], [0]) if "hml32" in kids else np.nan
        c["hb_adjusted_gdl"] = num(kids["hc56"]).where(lambda x: x < 900) / 10 if "hc56" in kids else np.nan
        c["anemia_level"] = num(kids["hc57"], (9,)) if "hc57" in kids else np.nan
        c["anemia_any"] = yesno(kids["hc57"], [1, 2, 3], [4]) if "hc57" in kids else np.nan
        c["slept_under_net_code"] = kids.get("hml12")
        c["slept_under_any_net"] = yesno(kids["hml12"], [1, 2, 3], [0]) if "hml12" in kids else np.nan
        c["slept_under_itn"] = yesno(kids["hml12"], [1, 2], [0, 3]) if "hml12" in kids else np.nan
        c["mother_line"] = num(kids["hc60"], (0, 98, 99)) if "hc60" in kids else np.nan
        c["mother_education_pr"] = num(kids["hc61"], (8, 9)) if "hc61" in kids else np.nan
        if hh_itn is not None:
            c = safe_merge(c, hh_itn, ["cluster", "household"], ["hv001", "hv002"]).drop(columns=["hv001", "hv002"])
        else:
            c["hh_n_nets"] = np.nan
            c["hh_n_itn"] = np.nan
        c["hh_has_itn"] = np.where(c["hh_n_itn"].notna(), (c["hh_n_itn"] > 0).astype(float), np.nan)
        denom = c["hh_members_defacto"].astype(float)
        c["hh_itn_access"] = np.where(c["hh_n_itn"].notna() & (denom > 0),
                                      np.minimum(2 * c["hh_n_itn"] / denom, 1), np.nan)
        if ir is not None:
            mb = mother_block(ir)
            c = safe_merge(c, mb, ["cluster", "household", "mother_line"], ["v001", "v002", "v003"]).drop(columns=["v001", "v002", "v003"])
        if kr_p:
            kr, _, _ = d.read_zip(kr_p, KR_VARS)
            if "b16" in kr:
                kr = kr[kr["b16"].notna() & (kr["b16"] > 0)].drop_duplicates(["v001", "v002", "b16"])
                k = pd.DataFrame({"v001": kr["v001"], "v002": kr["v002"], "b16": kr["b16"]})
                k["fever_2wks"] = yesno(kr["h22"], [1], [0]) if "h22" in kr else np.nan
                k["fever_care_sought"] = yesno(kr["h32z"], [1], [0]) if "h32z" in kr else np.nan
                k["fever_took_act"] = yesno(kr["ml13e"], [1], [0]) if "ml13e" in kr else np.nan
                c = safe_merge(c, k, ["cluster", "household", "line"], ["v001", "v002", "b16"]).drop(columns=["v001", "v002", "b16"])
        for col in ("fever_2wks", "fever_care_sought", "fever_took_act"):
            if col not in c:
                c[col] = np.nan
        for col in ("mother_age", "mother_education", "mother_literacy", "mother_religion", "mother_ethnicity",
                    "mother_parity", "mother_living_children", "mother_marital_status", "mother_pregnant_now",
                    "mother_health_insurance", "mother_anc_visits", "mother_iptp_any"):
            if col not in c:
                c[col] = np.nan
        c = survey_cols(c, key, m)
        os.makedirs(f"{OUT}/children", exist_ok=True)
        c.to_parquet(f"{OUT}/children/{key}.parquet", index=False)
        status["children"] = len(c)
    else:
        status["note"] += "no PR file; "

    # ---------------- women 15-49 ----------------
    if ir is not None:
        w = pd.DataFrame(index=ir.index)
        w["cluster"] = ir["v001"]
        w["household"] = ir["v002"]
        w["line"] = ir["v003"]
        w["weight"] = ir["v005"] / 1e6
        w["psu"] = ir["v021"] if "v021" in ir else ir["v001"]
        w["strata"] = ir["v022"] if "v022" in ir and ir["v022"].notna().any() else ir.get("v023")
        w["interview_month"] = ir.get("v006")
        w["interview_year"] = fix_year(ir["v007"]) if "v007" in ir else np.nan
        w["interview_cmc"] = ir.get("v008")
        w["region"] = ir.get("v024_label")
        w["urban"] = yesno(ir["v025"], [1], [2]) if "v025" in ir else np.nan
        w["age"] = ir.get("v012")
        w["age_group"] = ir.get("v013")
        w["education"] = ir.get("v106")
        w["literacy"] = num(ir["v155"], (3, 4, 9)) if "v155" in ir else np.nan
        w["religion"] = ir.get("v130_label")
        w["ethnicity"] = ir.get("v131_label")
        w["parity"] = ir.get("v201")
        w["living_children"] = ir.get("v218")
        w["marital_status"] = ir.get("v501")
        w["wealth_quintile"] = ir.get("v190")
        w["pregnant_now"] = yesno(ir["v213"], [1], [0]) if "v213" in ir else np.nan
        w["months_pregnant"] = num(ir["v214"], (98, 99)) if "v214" in ir else np.nan
        w["hb_adjusted_gdl"] = num(ir["v456"]).where(lambda x: x < 900) / 10 if "v456" in ir else np.nan
        w["anemia_level"] = num(ir["v457"], (9,)) if "v457" in ir else np.nan
        w["anemia_any"] = yesno(ir["v457"], [1, 2, 3], [4]) if "v457" in ir else np.nan
        w["health_insurance"] = yesno(ir["v481"], [1], [0]) if "v481" in ir else np.nan
        mo = (ir["v008"] - ir["b3_01"]) if "b3_01" in ir and "v008" in ir else pd.Series(np.nan, index=ir.index)
        if "b19_01" in ir:
            mo = ir["b19_01"].where(ir["b19_01"].notna(), mo)
        w["months_since_last_birth"] = mo
        w["birth_last_2yrs"] = np.where(mo.notna(), (mo < 24).astype(float), 0.0)
        w["anc_visits_last_birth"] = num(ir["m14_1"], (98, 99)) if "m14_1" in ir else np.nan
        w["anc4plus"] = np.where(w["anc_visits_last_birth"].notna(), (w["anc_visits_last_birth"] >= 4).astype(float), np.nan)
        w["iptp_any"] = yesno(ir["m49a_1"], [1], [0]) if "m49a_1" in ir else np.nan
        doses = num(ir["ml1_1"], (98, 99)) if "ml1_1" in ir else pd.Series(np.nan, index=ir.index)
        doses = pd.Series(np.where(w["iptp_any"] == 0, 0, doses), index=ir.index)
        w["iptp_doses"] = doses
        for k_ in (1, 2, 3):
            w[f"iptp{k_}plus"] = np.where(doses.notna(), (doses >= k_).astype(float), np.nan)
        w["ml101_net_type_code"] = ir.get("ml101")
        if pr is not None:
            hp = pr.copy()
            hb = household_block(hp)
            keep = ["water_source", "improved_water", "toilet_type", "improved_toilet", "cooking_fuel", "clean_fuel",
                    "electricity", "floor_material", "wall_material", "roof_material", "wealth_score", "hh_head_male",
                    "hh_head_age", "hh_members", "hh_members_defacto", "hh_children_u5", "hh_has_any_net", "hh_irs_12m",
                    "altitude_m"]
            hb = hb[keep]
            hb["v001"] = hp["hv001"]
            hb["v002"] = hp["hv002"]
            hb["v003"] = hp["hvidx"]
            hb["slept_under_net_code"] = hp.get("hml12")
            hb["slept_under_any_net"] = yesno(hp["hml12"], [1, 2, 3], [0]) if "hml12" in hp else np.nan
            hb["slept_under_itn"] = yesno(hp["hml12"], [1, 2], [0, 3]) if "hml12" in hp else np.nan
            hb["malaria_rdt_pos"] = np.nan
            hb = hb.drop(columns=["malaria_rdt_pos"])
            w = w.join(pd.DataFrame({"v001": ir["v001"], "v002": ir["v002"], "v003": ir["v003"]}))
            w = safe_merge(w, hb, ["v001", "v002", "v003"], ["v001", "v002", "v003"]).drop(columns=["v001", "v002", "v003"])
            if hh_itn is not None:
                w = safe_merge(w, hh_itn, ["cluster", "household"], ["hv001", "hv002"]).drop(columns=["hv001", "hv002"])
                w["hh_has_itn"] = np.where(w["hh_n_itn"].notna(), (w["hh_n_itn"] > 0).astype(float), np.nan)
        w = survey_cols(w, key, m)
        os.makedirs(f"{OUT}/women", exist_ok=True)
        w.to_parquet(f"{OUT}/women/{key}.parquet", index=False)
        status["women"] = len(w)
    else:
        status["note"] += "no IR file; "
    return status


def safe(k):
    try:
        return process(k)
    except Exception as e:
        traceback.print_exc()
        return {"survey_key": k, "note": "ERROR " + repr(e)[:300]}


if __name__ == "__main__":
    import multiprocessing as mp
    keys = sys.argv[1:] or sorted(META)
    with mp.Pool(2, maxtasksperchild=1) as pool:
        rows = []
        for st in pool.imap_unordered(safe, keys):
            rows.append(st)
            print(st, flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).sort_values("survey_key").to_csv(f"{OUT}/status.csv", index=False)
