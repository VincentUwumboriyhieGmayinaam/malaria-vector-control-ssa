"""Appendix tables, model-evaluation curves and a survey-weighted multivariable logistic regression."""
from paths import ROOT, ML, RAW  # noqa: E402
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, norm
from sklearn.metrics import roc_curve, roc_auc_score

BASE = ML
d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet")
d["evi"] = d["evi"].where(d["evi"] > 1.5, d["evi"] * 10000) / 10000
d["grp"] = d["survey_key"] + "_" + d["cluster"].astype(int).astype(str)
d["w"] = d["weight_pooled"] / d["weight_pooled"].mean()
Y = "malaria_rdt_pos"


def wprop(g, v):
    s = g[g[v].notna()]
    if len(s) == 0:
        return np.nan, np.nan, np.nan
    p = np.average(s[v], weights=s["w"])
    inf = s["w"] * (s[v] - p) / s["w"].sum()
    se = np.sqrt((inf.groupby(s["grp"]).sum() ** 2).sum())
    return 100 * p, 100 * max(p - 1.96 * se, 0), 100 * min(p + 1.96 * se, 1)


# ---------- Appendix: one row per survey ----------
rows = []
for k, g in d.groupby("survey_key"):
    p, lo, hi = wprop(g, Y)
    r = dict(country=g["country"].iat[0], year=int(g["survey_year"].iat[0]), type=g["survey_type"].iat[0], survey_key=k,
             n=len(g), clusters=g["grp"].nunique(), rdt=p, rdt_lo=lo, rdt_hi=hi)
    for v, nm in [("hh_has_itn", "own"), ("slept_under_itn", "use"), ("hh_irs_12m", "irs")]:
        r[nm] = wprop(g, v)[0]
    r["access"] = 100 * np.average(g["hh_itn_access"].dropna(), weights=g.loc[g["hh_itn_access"].notna(), "w"]) if g["hh_itn_access"].notna().any() else np.nan
    r["pfpr2000"] = 100 * np.average(g["pfpr_2_10_2000"].dropna(), weights=g.loc[g["pfpr_2_10_2000"].notna(), "w"]) if g["pfpr_2_10_2000"].notna().any() else np.nan
    rows.append(r)
surv = pd.DataFrame(rows).sort_values(["country", "year"])
surv.to_csv(f"{BASE}/results/appendix_by_survey.csv", index=False)

# ---------- ROC + calibration from out-of-fold predictions ----------
oof = pd.read_parquet(f"{BASE}/results/oof_predictions.parquet", columns=["main__lightgbm", "main__logistic", "main__lightgbm_loco"])
y = d[Y].to_numpy(int); w = d["w"].to_numpy()
curves, calib = {}, []
for col, lab in [("main__lightgbm", "LightGBM, cluster-grouped CV"), ("main__logistic", "Logistic regression, cluster-grouped CV"),
                 ("main__lightgbm_loco", "LightGBM, leave-one-country-out")]:
    p = oof[col].to_numpy()
    fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
    idx = np.linspace(0, len(fpr) - 1, 400).astype(int)
    curves[lab] = (fpr[idx], tpr[idx], roc_auc_score(y, p, sample_weight=w))
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    for b in np.unique(q):
        m = q == b
        calib.append(dict(model=lab, bin=int(b), pred=100 * np.average(p[m], weights=w[m]), obs=100 * np.average(y[m], weights=w[m])))
calib = pd.DataFrame(calib)

# ---------- Multivariable survey-weighted logistic regression ----------
m = d.copy()
for c in ["improved_water","improved_toilet","improved_floor","urban","child_sex_male","slept_under_itn","hh_has_itn","wealth_quintile","mother_education","interview_month"]:
    m[c] = m[c].astype("float")
m["age_band"] = pd.cut(m["child_age_months"], [5, 11, 23, 35, 47, 59], labels=["6–11", "12–23", "24–35", "36–47", "48–59"])
m["wealth"] = m["wealth_quintile"].map({1: "Poorest", 2: "Poorer", 3: "Middle", 4: "Richer", 5: "Richest"})
m["medu"] = m["mother_education"].map({0: "None", 1: "Primary", 2: "Secondary", 3: "Higher"}).fillna("Mother not in household")
m["irs_cat"] = m["hh_irs_12m"].astype("float").map({1.0: "Yes", 0.0: "No"}).fillna("Not asked")
m["water"] = m["improved_water"].map({1: "Improved", 0: "Unimproved"})
m["toilet"] = m["improved_toilet"].map({1: "Improved", 0: "Unimproved"})
m["floor"] = m["improved_floor"].map({1: "Finished", 0: "Rudimentary"})
m["res"] = m["urban"].map({1: "Urban", 0: "Rural"})
m["sex"] = m["child_sex_male"].map({1: "Male", 0: "Female"})
m["itn"] = m["slept_under_itn"].map({1: "Yes", 0: "No"})
m["hhitn"] = m["hh_has_itn"].map({1: "Yes", 0: "No"})
m["pfpr10"] = m["pfpr_2_10_2000"] * 10          # per 10 percentage points
m["rain100"] = m["rainfall_mm"] / 100           # per 100 mm
m["alt100"] = m["altitude_m"] / 100             # per 100 m
m["temp"] = m["temp_mean_c"]
m["travel60"] = m["travel_time_city_min"] / 60  # per hour
m["evi01"] = m["evi"] * 10                       # per 0.1 EVI
m["month"] = m["interview_month"].map(lambda x: str(int(x)) if pd.notna(x) else np.nan)
m["year_c"] = m["survey_year"] - 2015
CAT = {"itn": ("No", "Child slept under ITN"), "hhitn": ("No", "Household owns ≥1 ITN"), "irs_cat": ("No", "Dwelling sprayed (IRS), last 12 m"),
       "sex": ("Female", "Child sex"), "age_band": ("6–11", "Child age (months)"), "wealth": ("Poorest", "Wealth quintile"),
       "res": ("Rural", "Residence"), "medu": ("None", "Mother's education"), "water": ("Unimproved", "Drinking water"),
       "toilet": ("Unimproved", "Sanitation"), "floor": ("Rudimentary", "Floor material")}
CONT = {"pfpr10": "PfPR₂₋₁₀ in 2000 (per 10 percentage points)", "rain100": "Annual rainfall (per 100 mm)",
        "temp": "Mean temperature (per 1 °C)", "evi01": "Vegetation index (per 0.1)", "alt100": "Altitude (per 100 m)",
        "travel60": "Travel time to urban centre (per hour)", "year_c": "Survey year (per year)"}
need = list(CAT) + list(CONT) + [Y, "w", "grp", "country", "month"]
cc = m[need].dropna()
del m, oof
import gc; gc.collect()
parts, names = [], []
for v, (ref, _) in CAT.items():
    lv = [x for x in pd.Series(cc[v]).astype(str).unique() if x != ref]
    order = {"age_band": ["12–23", "24–35", "36–47", "48–59"], "wealth": ["Poorer", "Middle", "Richer", "Richest"],
             "medu": ["Primary", "Secondary", "Higher", "Mother not in household"], "irs_cat": ["Yes", "Not asked"]}.get(v, sorted(lv))
    for l in order:
        parts.append((cc[v].astype(str) == l).astype(float).rename(f"{v}={l}")); names.append((v, l))
for v in CONT:
    parts.append(cc[v].astype(float).rename(v)); names.append((v, None))
fe = pd.get_dummies(cc["country"], prefix="ctry", drop_first=True, dtype=float)
mo = pd.get_dummies(cc["month"], prefix="mon", drop_first=True, dtype=float)
X = pd.concat(parts + [fe, mo], axis=1)
X = sm.add_constant(X)
yy = cc[Y].to_numpy(float); ww = cc["w"].to_numpy(float); Xa = X.to_numpy(float)


def fit_sandwich(Xa, yy, ww, groups):
    beta = np.zeros(Xa.shape[1])
    for _ in range(30):
        eta = Xa @ beta
        p = 1 / (1 + np.exp(-eta))
        g = Xa.T @ (ww * (yy - p))
        H = (Xa * (ww * p * (1 - p))[:, None]).T @ Xa
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = 1 / (1 + np.exp(-(Xa @ beta)))
    class R: pass
    res = R(); res.params = beta
    bread = np.linalg.inv((Xa * (ww * p * (1 - p))[:, None]).T @ Xa)
    sc = np.zeros((groups.max() + 1, Xa.shape[1]))
    np.add.at(sc, groups, Xa * (ww * (yy - p))[:, None])
    G = sc.shape[0]
    V = bread @ (sc.T @ sc) @ bread * G / (G - 1)
    return res.params, V


b, V = fit_sandwich(Xa, yy, ww, pd.factorize(cc["grp"])[0])
se = np.sqrt(np.diag(V))
cols = list(X.columns)
reg = []
for (v, l) in names:
    c = f"{v}={l}" if l is not None else v
    i = cols.index(c)
    z = b[i] / se[i]
    reg.append(dict(var=v, level=l, aor=np.exp(b[i]), lo=np.exp(b[i] - 1.96 * se[i]), hi=np.exp(b[i] + 1.96 * se[i]),
                    p=2 * norm.sf(abs(z))))
reg = pd.DataFrame(reg)
# crude ORs for the same terms (each variable alone + country FE + month)
crude = []
for v in list(CAT) + list(CONT):
    sub = [p for p, (vv, _) in zip(parts, names) if vv == v]
    Xc = sm.add_constant(pd.concat(sub + [fe, mo], axis=1))
    bc, Vc = fit_sandwich(Xc.to_numpy(float), yy, ww, pd.factorize(cc["grp"])[0])
    for j, s in enumerate(sub):
        crude.append(dict(var=v, level=s.name.split("=", 1)[1] if "=" in s.name else None,
                          cor=np.exp(bc[1 + j]), clo=np.exp(bc[1 + j] - 1.96 * np.sqrt(Vc[1 + j, 1 + j])),
                          chi=np.exp(bc[1 + j] + 1.96 * np.sqrt(Vc[1 + j, 1 + j]))))
reg = reg.merge(pd.DataFrame(crude), on=["var", "level"], how="left")
reg_meta = dict(n=len(cc), clusters=cc["grp"].nunique(), countries=cc["country"].nunique(), labels={k: v[1] for k, v in CAT.items()},
                refs={k: v[0] for k, v in CAT.items()}, cont=CONT)
pd.to_pickle(dict(surv=surv, curves=curves, calib=calib, reg=reg, reg_meta=reg_meta), f"{BASE}/results/extra.pkl")
print(surv.round(1).head(10).to_string(index=False))
print(reg.round(3).to_string(index=False)); print(reg_meta["n"], reg_meta["clusters"])
print(calib.round(1).to_string(index=False))
