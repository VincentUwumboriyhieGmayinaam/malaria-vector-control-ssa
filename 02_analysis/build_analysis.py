"""Analysis-ready file for Paper 1: children 6-59 months tested by malaria RDT.

Outcome  : malaria_rdt_pos
Exposures: ITN use (child), household ITN ownership/access, IRS (where asked)
Covariates: child, household, maternal, context, environmental (transmission intensity = MAP PfPR 2000 / lag5)
Excluded by design: anaemia/Hb and fever (downstream of infection), survey-year PfPR (contains the outcome),
IPTp (Paper 2).
"""
from paths import ROOT, ML, RAW  # noqa: E402
import numpy as np
import pandas as pd

SRC = f"{ROOT}/final/Survey_data/children_under5_harmonized.parquet"
OUT = f"{ML}/analysis_children_6_59m.parquet"

ID = ["survey_key", "country", "country_code", "survey_type", "survey_year", "cluster", "household", "line",
      "weight", "weight_pooled", "psu_pooled", "strata_pooled"]
OUTCOME = "malaria_rdt_pos"
EXPOSURES = ["slept_under_itn", "slept_under_any_net", "hh_has_itn", "hh_itn_access", "hh_n_itn", "hh_irs_12m"]
CHILD = ["child_age_months", "child_sex_male"]
HOUSEHOLD = ["wealth_quintile", "urban", "hh_members", "hh_children_u5", "hh_head_male", "hh_head_age",
             "improved_water", "improved_toilet", "electricity", "clean_fuel", "floor_material", "wall_material",
             "roof_material"]
MATERNAL = ["mother_age", "mother_education", "mother_parity", "mother_marital_status"]
CONTEXT = ["interview_month", "altitude_m"]
ENV = ["pfpr_2_10_2000", "pfpr_2_10_lag5", "pf_incidence_2000", "rainfall_mm", "rainfall_mm_lag5", "temp_mean_c",
       "temp_diurnal_range_c", "lst_c", "evi", "aridity_index", "wet_days", "travel_time_city_min", "nightlights",
       "pop_density", "human_footprint", "irrigation"]
SENSITIVITY = ["pfpr_2_10"]  # survey-year PfPR: sensitivity analyses only


def improved_material(s, kind):
    """Finished (improved) floor/wall/roof from free-text DHS labels."""
    s = s.astype("string").str.lower()
    pats = {
        "floor": r"cement|ceramic|tile|parquet|polish|vinyl|asphalt|carpet|terrazzo|marble|wood plank|concrete",
        "wall": r"cement|brick|block|stone with|concrete|wood plank|shingle|baked|covered adobe",
        "roof": r"metal|zinc|iron|tile|cement|concrete|shingle|calamine|asbestos|slate|wood plank",
    }
    rudimentary = r"earth|sand|dung|mud|thatch|palm|grass|straw|natural|no roof|no wall|cane|bamboo|uncovered adobe|cardboard|plastic|reused"
    out = pd.Series(np.nan, index=s.index)
    out[s.str.contains(pats[kind], na=False)] = 1.0
    out[s.str.contains(rudimentary, na=False) & out.isna()] = 0.0
    return out


def main():
    cols = ID + [OUTCOME] + EXPOSURES + CHILD + HOUSEHOLD + MATERNAL + CONTEXT + ENV + SENSITIVITY
    d = pd.read_parquet(SRC, columns=cols)
    d = d[d["child_age_months"].between(6, 59) & d[OUTCOME].notna()].copy()
    for c in ["wealth_quintile", "mother_marital_status", "mother_parity"]:
        d[c] = pd.to_numeric(d[c].astype("string"), errors="coerce")
    d.loc[d["mother_marital_status"] > 5, "mother_marital_status"] = np.nan
    d["married_or_union"] = d["mother_marital_status"].isin([1, 2]).astype(float).where(d["mother_marital_status"].notna())
    d = d.drop(columns=["mother_marital_status"])
    sp = pd.read_parquet(f"{ROOT}/final/Spatial_data/cluster_coordinates_and_indicators.parquet",
                         columns=["survey_key", "cluster", "alt_dem_m", "latitude", "longitude"])
    sp["cluster"] = sp["cluster"].astype(float)
    d["cluster"] = d["cluster"].astype(float)
    n = len(d)
    d = d.merge(sp.drop_duplicates(["survey_key", "cluster"]), on=["survey_key", "cluster"], how="left")
    assert len(d) == n
    for k in ("floor", "wall", "roof"):
        d[f"improved_{k}"] = improved_material(d[f"{k}_material"], k)
    d = d.drop(columns=["floor_material", "wall_material", "roof_material"])
    d["evi"] = d["evi"].where(d["evi"] > 1.5, d["evi"] * 10000) / 10000  # harmonise GC versions to 0-1
    d["improved_housing"] = d[["improved_floor", "improved_wall", "improved_roof"]].mean(axis=1)
    d["irs_asked"] = d.groupby("survey_key")["hh_irs_12m"].transform(lambda x: x.notna().mean() > 0.5).astype(int)
    d["altitude_m"] = pd.to_numeric(d["altitude_m"], errors="coerce").astype(float)
    d["altitude_m"] = d["altitude_m"].where(d["altitude_m"].between(-100, 6000))
    d["altitude_m"] = d["altitude_m"].fillna(d["alt_dem_m"])
    d["period"] = pd.cut(d["survey_year"], [0, 2010, 2015, 2019, 2100], labels=["2006-10", "2011-15", "2016-19", "2020-24"])
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]) and c not in ("weight", "weight_pooled"):
            d[c] = d[c].astype("float32")
    d.to_parquet(OUT, index=False)
    print(d.shape, d["survey_key"].nunique(), "surveys", d["country"].nunique(), "countries")
    miss = d.isna().mean().sort_values(ascending=False)
    print(miss[miss > 0.02].round(3).to_string())


if __name__ == "__main__":
    main()
