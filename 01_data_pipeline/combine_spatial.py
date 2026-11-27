"""Pool per-survey files, write final survey (non-spatial) and spatial datasets."""
from paths import ROOT, ML, RAW  # noqa: E402
import glob
import os

import numpy as np
import pandas as pd
import geopandas as gpd

OUT = f"{ROOT}/out"
FINAL = f"{ROOT}/final"
os.makedirs(f"{FINAL}/Survey_data", exist_ok=True)
os.makedirs(f"{FINAL}/Spatial_data", exist_ok=True)



children = pd.read_parquet(f"{FINAL}/Survey_data/children_under5_harmonized.parquet", columns=["survey_key","cluster","weight","child_age_months","slept_under_itn","slept_under_any_net","hh_has_itn","hh_itn_access","hh_irs_12m","wealth_quintile","improved_water","improved_toilet","malaria_rdt_pos","malaria_micro_pos","anemia_any"])
women = pd.read_parquet(f"{FINAL}/Survey_data/women_15_49_harmonized.parquet", columns=["survey_key","cluster","weight","pregnant_now","birth_last_2yrs","slept_under_itn","iptp1plus","iptp3plus","anc4plus"])
for d_ in (children, women):
    for c_ in d_.columns:
        if c_ not in ("survey_key",):
            d_[c_] = d_[c_].astype("float64")

cl = pd.read_parquet(f"{OUT}/spatial/clusters.parquet")


def wmean(g, col, w="weight"):
    x = g[[col, w]].dropna()
    return np.average(x[col], weights=x[w]) if len(x) and x[w].sum() > 0 else np.nan


k = children.copy()
k = k[(k["child_age_months"].isna()) | (k["child_age_months"].between(6, 59))]
kk = children
agg_c = kk.groupby(["survey_key", "cluster"]).apply(lambda g: pd.Series({
    "n_children_u5": len(g),
    "itn_use_u5": wmean(g, "slept_under_itn"),
    "any_net_use_u5": wmean(g, "slept_under_any_net"),
    "hh_itn_ownership": wmean(g, "hh_has_itn"),
    "hh_itn_access": wmean(g, "hh_itn_access"),
    "irs_coverage": wmean(g, "hh_irs_12m"),
    "mean_wealth_quintile": wmean(g, "wealth_quintile"),
    "improved_water": wmean(g, "improved_water"),
    "improved_toilet": wmean(g, "improved_toilet"),
}), include_groups=False).reset_index()
t = children[children["child_age_months"].between(6, 59)]
agg_t = t.groupby(["survey_key", "cluster"]).apply(lambda g: pd.Series({
    "n_rdt_tested": int(g["malaria_rdt_pos"].notna().sum()),
    "malaria_rdt_prev": wmean(g, "malaria_rdt_pos"),
    "n_micro_tested": int(g["malaria_micro_pos"].notna().sum()),
    "malaria_micro_prev": wmean(g, "malaria_micro_pos"),
    "n_hb_tested": int(g["anemia_any"].notna().sum()),
    "anemia_prev_6_59m": wmean(g, "anemia_any"),
}), include_groups=False).reset_index()
pw = women[women["pregnant_now"] == 1]
agg_p = pw.groupby(["survey_key", "cluster"]).apply(lambda g: pd.Series({
    "n_pregnant": len(g), "itn_use_pregnant": wmean(g, "slept_under_itn")}), include_groups=False).reset_index()
lb = women[women["birth_last_2yrs"] == 1]
agg_i = lb.groupby(["survey_key", "cluster"]).apply(lambda g: pd.Series({
    "n_recent_births": len(g), "iptp1_cov": wmean(g, "iptp1plus"), "iptp3_cov": wmean(g, "iptp3plus"),
    "anc4_cov": wmean(g, "anc4plus")}), include_groups=False).reset_index()

ind = agg_c
for a in (agg_t, agg_p, agg_i):
    ind = ind.merge(a, on=["survey_key", "cluster"], how="outer")
ind["cluster"] = ind["cluster"].astype(float)
cl["cluster"] = cl["cluster"].astype(float)
sp = cl.merge(ind, on=["survey_key", "cluster"], how="left")
sp.to_csv(f"{FINAL}/Spatial_data/cluster_coordinates_and_indicators.csv", index=False)
sp.to_parquet(f"{FINAL}/Spatial_data/cluster_coordinates_and_indicators.parquet", index=False)
g = gpd.GeoDataFrame(sp, geometry=gpd.points_from_xy(sp["longitude"], sp["latitude"]), crs="EPSG:4326")
g = g[sp["latitude"].notna()]
g.to_file(f"{FINAL}/Spatial_data/cluster_coordinates_and_indicators.gpkg", layer="clusters", driver="GPKG")
cl.to_csv(f"{FINAL}/Spatial_data/cluster_coordinates_all.csv", index=False)

print("children", children.shape, "women", women.shape, "clusters", sp.shape)
