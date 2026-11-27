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
            st[c] = st[c].str.slice(0, 244).astype("category")
    return
    st.to_stata(base + ".dta", write_index=False, version=118, data_label=label[:80])


import sys
kind = sys.argv[1]
df = pool(kind)
df["weight_pooled"] = df["weight"] * df.groupby("survey_key")["weight"].transform(lambda w: len(w) / w.sum())
df["psu_pooled"] = df["survey_key"] + "_" + df["psu"].astype("Int64").astype(str)
df["strata_pooled"] = df["survey_key"] + "_" + df["strata"].astype("Int64").astype(str)
df = shrink(df)
name = {"children": ("children_under5_harmonized", "DHS/MIS SSA children under 5 - harmonized"),
        "women": ("women_15_49_harmonized", "DHS/MIS SSA women 15-49 - harmonized")}[kind]
write_all(df, f"{FINAL}/Survey_data/{name[0]}", name[1])
print(kind, df.shape)
