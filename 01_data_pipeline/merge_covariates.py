import pandas as pd, numpy as np
F="final"
cov=pd.read_parquet("out/spatial/cluster_covariates.parquet")
cov=cov.drop(columns=[c for c in ("dhsid",) if c in cov])
cov["cluster"]=cov["cluster"].astype(float)
# keep one row per survey_key+cluster
cov=cov.drop_duplicates(["survey_key","cluster"])
covcols=[c for c in cov.columns if c not in ("survey_key","cluster")]
for c in covcols:
    if c!="gc_file": cov[c]=cov[c].astype("float32")
# spatial
sp=pd.read_parquet(f"{F}/Spatial_data/cluster_coordinates_and_indicators.parquet")
sp["cluster"]=sp["cluster"].astype(float)
sp2=sp.drop(columns=[c for c in covcols if c in sp]).merge(cov,on=["survey_key","cluster"],how="left")
assert len(sp2)==len(sp)
sp2.to_parquet(f"{F}/Spatial_data/cluster_coordinates_and_indicators.parquet",index=False)
sp2.to_csv(f"{F}/Spatial_data/cluster_coordinates_and_indicators.csv",index=False)
import geopandas as gpd
g=gpd.GeoDataFrame(sp2,geometry=gpd.points_from_xy(sp2.longitude,sp2.latitude),crs="EPSG:4326")
g[sp2.latitude.notna()].to_file(f"{F}/Spatial_data/cluster_coordinates_and_indicators.gpkg",layer="clusters",driver="GPKG")
cov.to_csv(f"{F}/Spatial_data/cluster_environmental_covariates.csv",index=False)
# survey files
for name in ("children_under5_harmonized","women_15_49_harmonized"):
    d=pd.read_parquet(f"{F}/Survey_data/{name}.parquet")
    d["cluster"]=d["cluster"].astype(float)
    n=len(d)
    d=d.drop(columns=[c for c in covcols if c in d]).merge(cov,on=["survey_key","cluster"],how="left")
    assert len(d)==n
    d.to_parquet(f"{F}/Survey_data/{name}.parquet",index=False)
    print(name, d.shape, "with pfpr", round(d.pfpr_2_10_2000.notna().mean()*100,1))
print("spatial",sp2.shape)
