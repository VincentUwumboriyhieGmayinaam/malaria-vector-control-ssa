"""Descriptive statistics for Paper 1 (children 6-59 months tested by RDT).
All percentages/means weighted by weight_pooled; p-values from survey-weighted logistic regression
of RDT positivity on each variable with cluster-robust (PSU) standard errors (Wald test)."""
from paths import ROOT, ML, RAW  # noqa: E402
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = ML
d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet")
d["grp"] = d["survey_key"] + "_" + d["cluster"].astype(int).astype(str)
d["w"] = d["weight_pooled"] / d["weight_pooled"].mean()
d["evi"] = d["evi"].where(d["evi"] > 1.5, d["evi"] * 10000) / 10000  # GC versions differ: 0-1 vs x10,000 -> 0-1
Y = "malaria_rdt_pos"
out = {}


def wmean(x, w):
    m = x.notna()
    return np.average(x[m], weights=w[m]) if m.any() else np.nan


def wsd(x, w):
    m = x.notna()
    mu = np.average(x[m], weights=w[m])
    return np.sqrt(np.average((x[m] - mu) ** 2, weights=w[m]))


def pval(var, categorical):
    s = d[[Y, var, "w", "grp"]].dropna()
    if categorical:
        X = pd.get_dummies(s[var].astype(str), drop_first=True, dtype=float)
    else:
        X = s[[var]].astype(float)
        X = (X - X.mean()) / X.std()
    X = sm.add_constant(X)
    try:
        from scipy.stats import chi2
        y = s[Y].to_numpy(float); w = s["w"].to_numpy(float); Xa = X.to_numpy(float)
        m = sm.GLM(y, Xa, family=sm.families.Binomial(), var_weights=w).fit()
        p = m.predict(Xa)
        bread = np.linalg.inv((Xa * (w * p * (1 - p))[:, None]).T @ Xa)
        sc = pd.DataFrame(Xa * (w * (y - p))[:, None]).groupby(pd.factorize(s["grp"])[0]).sum().to_numpy()
        G = sc.shape[0]
        V = bread @ (sc.T @ sc) @ bread * G / (G - 1)
        b = m.params[1:]
        W = float(b @ np.linalg.inv(V[1:, 1:]) @ b)
        return float(chi2.sf(W, len(b)))
    except Exception as e:
        return np.nan


def fmt_p(p):
    if p is None or np.isnan(p):
        return ""
    return "< .001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def cat_rows(var, labels, title):
    rows = []
    s = d[d[var].notna()]
    tot_w = s["w"].sum()
    pos, neg = s[s[Y] == 1], s[s[Y] == 0]
    for code, lab in labels.items():
        g = s[s[var] == code]
        if len(g) == 0:
            continue
        rows.append(dict(variable=title, level=lab, n=len(g), pct=100 * g["w"].sum() / tot_w,
                         pct_pos=100 * pos.loc[pos[var] == code, "w"].sum() / pos["w"].sum(),
                         pct_neg=100 * neg.loc[neg[var] == code, "w"].sum() / neg["w"].sum(),
                         prev=100 * wmean(g[Y], g["w"])))
    miss = d[var].isna().sum()
    return rows, fmt_p(pval(var, True)), miss


def cont_row(var, title, scale=1.0):
    s = d[d[var].notna()]
    pos, neg = s[s[Y] == 1], s[s[Y] == 0]
    return dict(variable=title, n=len(s), mean=wmean(s[var], s["w"]) * scale, sd=wsd(s[var], s["w"]) * scale,
                median=float(np.nanmedian(s[var])) * scale,
                q1=float(np.nanpercentile(s[var], 25)) * scale, q3=float(np.nanpercentile(s[var], 75)) * scale,
                mean_pos=wmean(pos[var], pos["w"]) * scale, sd_pos=wsd(pos[var], pos["w"]) * scale,
                mean_neg=wmean(neg[var], neg["w"]) * scale, sd_neg=wsd(neg[var], neg["w"]) * scale,
                p=fmt_p(pval(var, False)), missing=int(d[var].isna().sum()))


# ---------- Table 1: by country ----------
t1 = []
for c, g in d.groupby("country"):
    yrs = sorted(g["survey_year"].unique())
    ci = g.groupby("grp").agg(y=(Y, "sum"), w=("w", "sum"))
    p = wmean(g[Y], g["w"])
    # cluster-robust SE of weighted proportion
    inf = g["w"] * (g[Y] - p) / g["w"].sum()
    se = np.sqrt((inf.groupby(g["grp"]).sum() ** 2).sum())
    t1.append(dict(country=c, n_surveys=g["survey_key"].nunique(),
                   years=", ".join(str(y) for y in yrs), types="/".join(sorted(g["survey_type"].unique())),
                   n=len(g), n_clusters=g["grp"].nunique(), prev=100 * p, lo=100 * max(p - 1.96 * se, 0), hi=100 * (p + 1.96 * se)))
t1 = pd.DataFrame(t1).sort_values("prev", ascending=False)
p_all = wmean(d[Y], d["w"])
inf = d["w"] * (d[Y] - p_all) / d["w"].sum()
se_all = np.sqrt((inf.groupby(d["grp"]).sum() ** 2).sum())
out["overall"] = dict(n=len(d), surveys=d["survey_key"].nunique(), countries=d["country"].nunique(),
                      clusters=d["grp"].nunique(), prev=100 * p_all, lo=100 * (p_all - 1.96 * se_all), hi=100 * (p_all + 1.96 * se_all),
                      year_min=int(d["survey_year"].min()), year_max=int(d["survey_year"].max()),
                      n_mis=int((d["survey_type"] == "MIS").sum()), n_dhs=int((d["survey_type"] == "DHS").sum()))
t1.to_csv(f"{BASE}/results/desc_t1_country.csv", index=False)

# ---------- prevalence by period, age, PfPR decile (figures) ----------
def prev_by(col):
    r = []
    for k, g in d.groupby(col, observed=True):
        p = wmean(g[Y], g["w"])
        inf = g["w"] * (g[Y] - p) / g["w"].sum()
        se = np.sqrt((inf.groupby(g["grp"]).sum() ** 2).sum())
        r.append(dict(level=str(k), n=len(g), prev=100 * p, lo=100 * (p - 1.96 * se), hi=100 * (p + 1.96 * se)))
    return pd.DataFrame(r)

d["age_band"] = pd.cut(d["child_age_months"], [5, 11, 23, 35, 47, 59], labels=["6-11", "12-23", "24-35", "36-47", "48-59"])
d["pfpr_dec"] = pd.qcut(d["pfpr_2_10_2000"], 10, labels=False) + 1
fig_age = prev_by("age_band")
fig_period = prev_by("period")
dec = []
for k, g in d.dropna(subset=["pfpr_dec"]).groupby("pfpr_dec"):
    dec.append(dict(decile=int(k), pfpr_mid=100 * float(g["pfpr_2_10_2000"].median()), prev=100 * wmean(g[Y], g["w"]), n=len(g)))
fig_dec = pd.DataFrame(dec)

# ---------- interventions coverage ----------
EXP = [("hh_has_itn", "Household owns ≥1 ITN"), ("hh_itn_access", "Household ITN access (mean %)"),
       ("slept_under_itn", "Child slept under ITN"), ("slept_under_any_net", "Child slept under any net"),
       ("hh_irs_12m", "Dwelling sprayed (IRS), last 12 m")]
def cov(g):
    return {lab: 100 * wmean(g[v], g["w"]) for v, lab in EXP}
cov_rows = [dict(group="Overall", level="All", **cov(d))]
for col, name in [("period", "Period"), ("urban", "Residence"), ("wealth_quintile", "Wealth quintile")]:
    for k, g in d.groupby(col, observed=True):
        lab = {"urban": {0: "Rural", 1: "Urban"}}.get(col, {}).get(k, k)
        if col == "wealth_quintile":
            lab = {1: "Poorest", 2: "Poorer", 3: "Middle", 4: "Richer", 5: "Richest"}[int(k)]
        cov_rows.append(dict(group=name, level=str(lab), **cov(g)))
t3 = pd.DataFrame(cov_rows)
t3_n = {lab: int(d[v].notna().sum()) for v, lab in EXP}
# ITN use among children in ITN-owning households
use_given_own = 100 * wmean(d.loc[d.hh_has_itn == 1, "slept_under_itn"], d.loc[d.hh_has_itn == 1, "w"])
# coverage by period for figure
fig_cov = t3[t3.group == "Period"]

# intervention rows by RDT status (for Table 4 top block)
t4 = []
ptab = {}
for v, lab in [("slept_under_itn", "Child slept under ITN"), ("hh_has_itn", "Household owns ≥1 ITN"), ("hh_irs_12m", "Dwelling sprayed (IRS), last 12 m")]:
    r, p, miss = cat_rows(v, {1: "Yes", 0: "No"}, lab)
    for x in r: x["block"] = "Interventions"
    t4 += r; ptab[lab] = (p, miss)
CATS = [
    ("child_sex_male", {1: "Male", 0: "Female"}, "Child sex", "Child"),
    ("age_band", {"6-11": "6–11", "12-23": "12–23", "24-35": "24–35", "36-47": "36–47", "48-59": "48–59"}, "Child age (months)", "Child"),
    ("wealth_quintile", {1: "Poorest", 2: "Poorer", 3: "Middle", 4: "Richer", 5: "Richest"}, "Wealth quintile", "Household"),
    ("urban", {0: "Rural", 1: "Urban"}, "Residence", "Household"),
    ("hh_head_male", {1: "Male", 0: "Female"}, "Household head sex", "Household"),
    ("improved_water", {1: "Improved", 0: "Unimproved"}, "Drinking water source", "Household"),
    ("improved_toilet", {1: "Improved", 0: "Unimproved"}, "Sanitation", "Household"),
    ("electricity", {1: "Yes", 0: "No"}, "Electricity", "Household"),
    ("clean_fuel", {1: "Clean", 0: "Solid/other"}, "Cooking fuel", "Household"),
    ("improved_floor", {1: "Finished", 0: "Rudimentary"}, "Floor material", "Household"),
    ("improved_wall", {1: "Finished", 0: "Rudimentary"}, "Wall material", "Household"),
    ("improved_roof", {1: "Finished", 0: "Rudimentary"}, "Roof material", "Household"),
    ("mother_education", {0: "None", 1: "Primary", 2: "Secondary", 3: "Higher"}, "Mother's education", "Maternal"),
    ("survey_type", {"MIS": "MIS", "DHS": "DHS"}, "Survey type", "Survey"),
    ("period", {"2006-10": "2006–2010", "2011-15": "2011–2015", "2016-19": "2016–2019", "2020-24": "2020–2024"}, "Survey period", "Survey"),
]
for v, labs, title, block in CATS:
    r, p, miss = cat_rows(v, labs, title)
    for x in r: x["block"] = block
    t4 += r; ptab[title] = (p, miss)
t4 = pd.DataFrame(t4)
CONT = [("hh_members", "Household size (persons)", "Household", 1), ("hh_children_u5", "Children <5 in household", "Household", 1),
        ("hh_head_age", "Household head age (years)", "Household", 1), ("mother_age", "Mother's age (years)", "Maternal", 1),
        ("mother_parity", "Mother's parity (live births)", "Maternal", 1)]
t4c = pd.DataFrame([dict(block=b, **cont_row(v, t, s)) for v, t, b, s in CONT])
ENV = [("pfpr_2_10_2000", "PfPR₂₋₁₀ in 2000 (%)", 100), ("pfpr_2_10_lag5", "PfPR₂₋₁₀ 5 years before survey (%)", 100),
       ("pfpr_2_10", "PfPR₂₋₁₀ survey year (%)ᵃ", 100), ("pf_incidence_2000", "Pf incidence 2000 (cases/1,000/year)", 1000),
       ("rainfall_mm", "Annual rainfall (mm)", 1), ("temp_mean_c", "Mean temperature (°C)", 1),
       ("temp_diurnal_range_c", "Diurnal temperature range (°C)", 1), ("lst_c", "Land surface temperature (°C)", 1),
       ("evi", "Enhanced vegetation index", 1), ("aridity_index", "Aridity index", 1), ("wet_days", "Wet days per year", 1),
       ("altitude_m", "Altitude (m)", 1), ("travel_time_city_min", "Travel time to urban centre (min)", 1),
       ("nightlights", "Night-time lights (radiance)", 1), ("pop_density", "Population density (per km²)", 1),
       ("human_footprint", "Human footprint index", 1)]
t5 = pd.DataFrame([cont_row(v, t, s) for v, t, s in ENV])
# ITN x transmission tertile
d["tert"] = pd.qcut(d["pfpr_2_10_2000"], 3, labels=["Low", "Medium", "High"])
itx = []
for (t, a), g in d.dropna(subset=["tert", "slept_under_itn"]).groupby(["tert", "slept_under_itn"], observed=True):
    p = wmean(g[Y], g["w"]); inf = g["w"] * (g[Y] - p) / g["w"].sum()
    se = np.sqrt((inf.groupby(g["grp"]).sum() ** 2).sum())
    itx.append(dict(tertile=str(t), itn="Slept under ITN" if a == 1 else "No ITN", prev=100 * p, lo=100 * (p - 1.96 * se), hi=100 * (p + 1.96 * se), n=len(g)))
tert_rng = d.groupby("tert", observed=True)["pfpr_2_10_2000"].agg(["min", "max"]).mul(100).round(0)
pd.to_pickle(dict(out=out, t1=t1, fig_age=fig_age, fig_period=fig_period, fig_dec=fig_dec, t3=t3, t3_n=t3_n,
                  use_given_own=use_given_own, t4=t4, ptab=ptab, t4c=t4c, t5=t5, itx=pd.DataFrame(itx), tert_rng=tert_rng),
              f"{BASE}/results/desc.pkl")
print(json.dumps(out, indent=1, default=float))
print(t1.round(1).to_string(index=False))
print(fig_age.round(1).to_string(index=False)); print(fig_period.round(1).to_string(index=False)); print(fig_dec.round(1).to_string(index=False))
print(t3.round(1).to_string(index=False)); print(t3_n, round(use_given_own, 1))
print(t4.round(1).to_string(index=False)); print(ptab)
print(t4c.round(2).to_string(index=False)); print(t5.round(2).to_string(index=False))
print(pd.DataFrame(itx).round(1).to_string(index=False)); print(tert_rng)
