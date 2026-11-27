"""Link DHS Geospatial Covariate (GC) files to clusters.

Each GC csv gives covariates at 2000, 2005, 2010, 2015, 2020. For each cluster we interpolate
linearly to the survey year (values outside 2000-2020 are clamped), and also keep:
  - *_2000      : baseline (pre ITN scale-up), recommended transmission-intensity confounder
  - *_lag5      : value 5 years before the survey year
Static covariates (elevation, travel time, nightlights, ...) are copied as they are.
"""
from paths import ROOT, ML, RAW  # noqa: E402
import glob
import io
import os
import re
import zipfile

import numpy as np
import pandas as pd

SRC = RAW
OUT = f"{ROOT}/out/spatial"
YEARS = np.array([2000, 2005, 2010, 2015, 2020])

TIMEVAR = {  # GC stem -> our name
    "Malaria_Prevalence": "pfpr_2_10",
    "Malaria_Incidence": "pf_incidence",
    "ITN_Coverage": "map_itn_coverage",
    "Rainfall": "rainfall_mm",
    "Precipitation": "precipitation_mm",
    "Annual_Precipitation": "precipitation_mm",
    "Mean_Temperature": "temp_mean_c",
    "Maximum_Temperature": "temp_max_c",
    "Minimum_Temperature": "temp_min_c",
    "Diurnal_Temperature_Range": "temp_diurnal_range_c",
    "Land_Surface_Temperature": "lst_c",
    "Day_Land_Surface_Temp": "lst_day_c",
    "Night_Land_Surface_Temp": "lst_night_c",
    "Enhanced_Vegetation_Index": "evi",
    "Aridity": "aridity_index",
    "PET": "pet_mm",
    "Wet_Days": "wet_days",
    "Frost_Days": "frost_days",
    "UN_Population_Density": "pop_density",
    "All_Population_Count": "pop_count",
    "U5_Population": "u5_pop_count",
}
STATIC = {
    "Elevation": "elevation_m",
    "Travel_Times": "travel_time_city_min",
    "Nightlights_Composite": "nightlights",
    "Global_Human_Footprint": "human_footprint",
    "Irrigation": "irrigation",
    "Drought_Episodes": "drought_episodes",
    "Growing_Season_Length": "growing_season_len",
    "Livestock_Cattle": "livestock_cattle",
}
LAG_BASE = {"pfpr_2_10", "pf_incidence", "map_itn_coverage", "rainfall_mm", "temp_mean_c", "evi"}


def interp(row_vals, year):
    """row_vals is a 5-slot array for 2000..2020 (NaN where a year is absent)."""
    v = np.asarray(row_vals, dtype=float)
    ok = ~np.isnan(v)
    if ok.sum() == 0:
        return np.nan
    if ok.sum() == 1:
        return float(v[ok][0])
    return float(np.interp(np.clip(year, YEARS[ok].min(), YEARS[ok].max()), YEARS[ok], v[ok]))


def read_gc(path):
    z = zipfile.ZipFile(path)
    n = [x for x in z.namelist() if x.lower().endswith(".csv")]
    if not n:
        return None
    d = pd.read_csv(io.BytesIO(z.read(n[0])), low_memory=False)
    num = d.select_dtypes("number").columns
    d[num] = d[num].mask(d[num] <= -9000)
    return d


def main():
    cl = pd.read_parquet(f"{OUT}/clusters.parquet")
    cl["dhsid"] = cl["dhsid"].astype(str).str.strip()

    files = sorted(set(glob.glob(f"{SRC}/??GC*FL.ZIP") + glob.glob(f"{SRC}/??GC*FL.zip")))
    rows, log = [], []
    for p in files:
        name = os.path.basename(p)[:8].upper()
        try:
            d = read_gc(p)
        except Exception as e:
            log.append((name, "ERROR " + repr(e)[:80], 0))
            continue
        if d is None:
            log.append((name, "no csv", 0))
            continue
        out = pd.DataFrame({"gc_file": name, "dhsid": d["DHSID"].astype(str).str.strip()})
        for stem, new in TIMEVAR.items():
            cols = [f"{stem}_{y}" for y in YEARS]
            if not any(c in d for c in cols) or f"__{new}" in out:
                continue
            mat = np.column_stack([pd.to_numeric(d[c], errors="coerce").to_numpy(float) if c in d else np.full(len(d), np.nan) for c in cols])
            out[f"__{new}"] = list(mat)
        for stem, new in STATIC.items():
            if stem in d:
                out[new] = pd.to_numeric(d[stem], errors="coerce")
            else:  # some older files carry a year suffix on static layers: take the latest
                yc = sorted(c for c in d.columns if re.fullmatch(stem + r"_\d{4}", c))
                if yc:
                    out[new] = pd.to_numeric(d[yc[-1]], errors="coerce")
        rows.append(out)
        log.append((name, "ok", len(d)))
    gc = pd.concat(rows, ignore_index=True)

    # attach to clusters by DHS survey number + cluster; fall back to country + year for unmatched files
    gc = gc.drop_duplicates("dhsid")
    m = cl.merge(gc, on="dhsid", how="left")
    assert len(m) == len(cl)
    year = m["survey_year"].astype(float)
    for new in TIMEVAR.values():
        c = f"__{new}"
        if c not in m:
            continue
        arr = m[c]
        m[new] = [interp(v, y) if isinstance(v, np.ndarray) else np.nan for v, y in zip(arr, year)]
        if new in LAG_BASE:
            m[f"{new}_2000"] = [v[0] if isinstance(v, np.ndarray) else np.nan for v in arr]
            m[f"{new}_lag5"] = [interp(v, y - 5) if isinstance(v, np.ndarray) else np.nan for v, y in zip(arr, year)]
        m = m.drop(columns=c)
    # Precipitation duplicates rainfall in most files; keep both but flag
    keep = [c for c in m.columns if c not in cl.columns or c in ("survey_key", "cluster")]
    res = m[["survey_key", "cluster"] + [c for c in keep if c not in ("survey_key", "cluster")]]
    res.to_parquet(f"{OUT}/cluster_covariates.parquet", index=False)
    pd.DataFrame(log, columns=["gc_file", "status", "n_clusters"]).to_csv(f"{OUT}/gc_file_log.csv", index=False)
    print("files", len(files), "clusters", len(res), "with pfpr", int(res["pfpr_2_10"].notna().sum()),
          "surveys covered", res.loc[res["pfpr_2_10"].notna(), "survey_key"].nunique())


if __name__ == "__main__":
    main()
