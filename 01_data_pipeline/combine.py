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


def pool(kind):
    fs = sorted(glob.glob(f"{OUT}/{kind}/*.parquet"))
    dfs = [pd.read_parquet(f) for f in fs]
    cols = []
    for d in dfs:
        cols += [c for c in d.columns if c not in cols]
    df = pd.concat([d.reindex(columns=cols) for d in dfs], ignore_index=True)
    return df


def shrink(df):
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string")
        elif pd.api.types.is_float_dtype(df[c]):
            s = df[c]
            if (s.dropna() % 1 == 0).all():
                mx = s.abs().max()
                df[c] = s.astype("Int32" if (pd.notna(mx) and mx > 32000) else "Int16")
            else:
                df[c] = s.astype("float32")
    return df


def write_all(df, base, label):
    df.to_parquet(base + ".parquet", index=False)
    df.to_csv(base + ".csv.gz", index=False, compression="gzip")
    st = df.copy()
    for c in st.columns:
        if str(st[c].dtype) in ("Int16", "Int32"):
            st[c] = st[c].astype("float64")
        elif str(st[c].dtype) == "string":
            st[c] = st[c].astype(object).where(st[c].notna(), "").astype(str).str.slice(0, 244)
    st.to_stata(base + ".dta", write_index=False, version=118, data_label=label[:80])


children = pool("children")
women = pool("women")

# pooled-analysis weight: rescale each survey's weights to sum to its sample size
for df in (children, women):
    df["weight_pooled"] = df["weight"] * df.groupby("survey_key")["weight"].transform(lambda w: len(w) / w.sum())
    df["psu_pooled"] = df["survey_key"] + "_" + df["psu"].astype("Int64").astype(str)
    df["strata_pooled"] = df["survey_key"] + "_" + df["strata"].astype("Int64").astype(str)

children = shrink(children)
women = shrink(women)
write_all(children, f"{FINAL}/Survey_data/children_under5_harmonized", "DHS/MIS SSA children under 5 - harmonized")
write_all(women, f"{FINAL}/Survey_data/women_15_49_harmonized", "DHS/MIS SSA women 15-49 - harmonized")

# ---------------- spatial ----------------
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
