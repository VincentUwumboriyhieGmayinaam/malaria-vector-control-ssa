"""SHAP interpretation of the full LightGBM model (main feature set)."""
from paths import ROOT, ML, RAW  # noqa: E402
import json
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

BASE = ML
meta = json.load(open(f"{BASE}/models/lgbm_full_main.json"))
feats = meta["features"]
booster = lgb.Booster(model_file=f"{BASE}/models/lgbm_full_main.txt")
d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet")
s = d.sample(25000, random_state=2026)
X = s[feats].copy()
for c in ("country", "survey_type"):
    X[c] = pd.Categorical(X[c], categories=sorted(d[c].dropna().unique()))
expl = shap.TreeExplainer(booster)
sv = expl.shap_values(X)
sv = sv[1] if isinstance(sv, list) else sv

LABELS = {"slept_under_itn": "Child slept under ITN", "hh_has_itn": "Household owns ITN", "hh_itn_access": "Household ITN access",
          "hh_irs_12m": "IRS in last 12 months", "child_age_months": "Child age (months)", "child_sex_male": "Male child",
          "wealth_quintile": "Wealth quintile", "urban": "Urban residence", "hh_members": "Household size",
          "hh_children_u5": "Children <5 in household", "hh_head_male": "Male household head", "hh_head_age": "Household head age",
          "improved_water": "Improved water", "improved_toilet": "Improved sanitation", "electricity": "Electricity",
          "clean_fuel": "Clean cooking fuel", "improved_floor": "Finished floor", "improved_wall": "Finished walls",
          "improved_roof": "Finished roof", "mother_age": "Mother's age", "mother_education": "Mother's education",
          "mother_parity": "Mother's parity", "interview_month": "Interview month", "altitude_m": "Altitude",
          "survey_year": "Survey year", "pfpr_2_10_2000": "PfPR 2-10 in 2000 (baseline transmission)",
          "pfpr_2_10_lag5": "PfPR 2-10 five years before survey", "pf_incidence_2000": "Pf incidence 2000",
          "rainfall_mm": "Annual rainfall", "rainfall_mm_lag5": "Rainfall 5 yrs before", "temp_mean_c": "Mean temperature",
          "temp_diurnal_range_c": "Diurnal temperature range", "lst_c": "Land surface temperature", "evi": "Vegetation index (EVI)",
          "aridity_index": "Aridity index", "wet_days": "Wet days", "travel_time_city_min": "Travel time to city",
          "nightlights": "Night-time lights", "pop_density": "Population density", "human_footprint": "Human footprint",
          "irrigation": "Irrigation", "country": "Country", "survey_type": "Survey type (DHS/MIS)"}
imp = pd.DataFrame({"feature": feats, "label": [LABELS.get(f, f) for f in feats],
                    "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
imp["rank"] = range(1, len(imp) + 1)
imp.to_csv(f"{BASE}/results/shap_importance.csv", index=False)

Xn = X.copy()
for c in ("country", "survey_type"):
    Xn[c] = Xn[c].cat.codes
Xn = Xn.astype(float)
Xn.columns = [LABELS.get(f, f) for f in feats]
plt.figure()
shap.summary_plot(sv, Xn, max_display=20, show=False, plot_size=(9, 8))
plt.title("Drivers of malaria RDT positivity, children 6-59 months (SHAP)", fontsize=11)
plt.tight_layout(); plt.savefig(f"{BASE}/results/fig_shap_summary.png", dpi=200); plt.close()

# interaction: ITN use x baseline transmission
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for i, (f, ttl) in enumerate([("slept_under_itn", "Child slept under ITN"), ("pfpr_2_10_2000", "Baseline transmission (PfPR 2000)")]):
    j = feats.index(f)
    sc = ax[i].scatter(X[f], sv[:, j], c=X["pfpr_2_10_2000"] if f != "pfpr_2_10_2000" else X["slept_under_itn"],
                       s=3, alpha=0.4, cmap="viridis")
    ax[i].set_xlabel(ttl); ax[i].set_ylabel("SHAP value (log-odds)"); ax[i].axhline(0, color="grey", lw=0.6)
    plt.colorbar(sc, ax=ax[i], label="PfPR 2000" if f != "pfpr_2_10_2000" else "ITN use")
plt.tight_layout(); plt.savefig(f"{BASE}/results/fig_shap_itn_transmission.png", dpi=200); plt.close()
print(imp.head(20).to_string(index=False))
