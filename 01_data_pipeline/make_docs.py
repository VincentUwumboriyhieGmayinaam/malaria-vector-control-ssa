"""Build the codebook workbook, survey inventory and README for the project folder."""
from paths import ROOT, ML, RAW  # noqa: E402
import os
import pandas as pd
import pyarrow.parquet as pq
from codebook_defs import COMMON, CHILD, WOMAN, HOUSEHOLD, SPATIAL, COVAR

FINAL = f"{ROOT}/final"
DOCS = f"{FINAL}/Documentation"
os.makedirs(DOCS, exist_ok=True)
ALL = {**COMMON, **HOUSEHOLD, **CHILD, **WOMAN, **SPATIAL, **COVAR}
ALL.update({
    "weight_pooled": COMMON["weight_pooled"], "psu_pooled": COMMON["psu_pooled"], "strata_pooled": COMMON["strata_pooled"],
    "wealth_quintile": HOUSEHOLD["wealth_quintile"],
})


def book(path, n_rows):
    names = pq.read_schema(path).names
    df = pd.read_parquet(path)
    rows = []
    for c in names:
        d = ALL.get(c, ("", "", ""))
        s = df[c]
        rows.append({"variable": c, "description": d[0], "dhs_source": d[1], "coding": d[2],
                     "type": str(s.dtype), "n_nonmissing": int(s.notna().sum()),
                     "pct_nonmissing": round(100 * s.notna().mean(), 1),
                     "n_surveys_with_data": int(df.loc[s.notna(), "survey_key"].nunique()) if "survey_key" in df else None})
    return pd.DataFrame(rows), df


cb_c, ch = book(f"{FINAL}/Survey_data/children_under5_harmonized.parquet", 0)
cb_w, wo = book(f"{FINAL}/Survey_data/women_15_49_harmonized.parquet", 0)
cb_s, sp = book(f"{FINAL}/Spatial_data/cluster_coordinates_and_indicators.parquet", 0)

st = pd.read_csv(f"{ROOT}/out/status.csv")
gps = sp.groupby("survey_key").agg(gps_clusters=("cluster", "size"),
                                    gps_with_coords=("latitude", lambda x: int(x.notna().sum()))).reset_index()
inv = st.merge(gps, on="survey_key", how="left")
meta = ch.groupby("survey_key")[["country", "survey_type", "survey_year"]].first().reset_index()
inv = meta.merge(inv, on="survey_key", how="right")
inv = inv.rename(columns={"PR": "has_PR_household_members", "IR": "has_IR_women", "HR": "has_HR_households",
                          "KR": "has_KR_children", "children": "n_children_u5", "women": "n_women"})
missing = pd.read_csv(f"{ROOT}/missing_now.csv") if os.path.exists(f"{ROOT}/missing_now.csv") else pd.DataFrame()

with pd.ExcelWriter(f"{DOCS}/Codebook_and_survey_inventory.xlsx") as xw:
    pd.DataFrame({"item": [
        "children_under5_harmonized", "women_15_49_harmonized", "cluster_coordinates_and_indicators", "survey_inventory", "missing_files"],
        "description": [
            "One row per de facto child under 5 (PR file) with malaria test results, net use, household, ITN, mother (IR) and fever (KR) variables",
            "One row per woman 15-49 (IR file) with ANC, IPTp, pregnancy, anaemia, household and own net use",
            "One row per DHS cluster with displaced GPS coordinates and cluster-level intervention coverage and malaria prevalence",
            "Which recode files each survey contributed and row counts",
            "Survey files not available on disk at build time"]}).to_excel(xw, "README", index=False)
    cb_c.to_excel(xw, "children_codebook", index=False)
    cb_w.to_excel(xw, "women_codebook", index=False)
    cb_s.to_excel(xw, "spatial_codebook", index=False)
    inv.to_excel(xw, "survey_inventory", index=False)
    if len(missing):
        missing.to_excel(xw, "missing_files", index=False)
print(ch.shape, wo.shape, sp.shape, inv.shape, len(missing))
