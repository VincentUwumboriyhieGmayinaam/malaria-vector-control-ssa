"""Aim 2: effect of each intervention on malaria RDT positivity (children 6-59 months).

Estimator: cross-fitted augmented inverse-probability weighting (AIPW / double machine learning),
LightGBM nuisance models, 5 folds grouped by cluster, propensity trimmed to [0.02, 0.98].
Estimand : survey-weighted average treatment effect as a risk difference (percentage points),
           plus risk ratio; SEs are cluster-robust (influence-function scores summed by cluster).
Heterogeneity: subgroup averages of the doubly robust scores (DR-learner) by transmission
               (PfPR 2000 tertile), age, wealth, residence, period and country.

Treatments and adjustment sets (no adjustment for the treatment's own downstream variables):
  slept_under_itn  : child + household + maternal + context + environment + country/year + IRS
  hh_has_itn       : same, without child ITN use
  hh_irs_12m       : surveys that asked about IRS; adjusts for household ITN ownership
"""
from paths import ROOT, ML, RAW  # noqa: E402
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

BASE = ML
SEED = 2026
CONF = ["child_age_months", "child_sex_male", "wealth_quintile", "urban", "hh_members", "hh_children_u5",
        "hh_head_male", "hh_head_age", "improved_water", "improved_toilet", "electricity", "clean_fuel",
        "improved_floor", "improved_wall", "improved_roof", "mother_age", "mother_education", "mother_parity",
        "interview_month", "altitude_m", "survey_year",
        "pfpr_2_10_2000", "pfpr_2_10_lag5", "pf_incidence_2000", "rainfall_mm", "rainfall_mm_lag5", "temp_mean_c",
        "temp_diurnal_range_c", "lst_c", "evi", "aridity_index", "wet_days", "travel_time_city_min", "nightlights",
        "pop_density", "human_footprint", "irrigation", "country", "survey_type"]
CATS = ["country", "survey_type"]
P = dict(learning_rate=0.05, n_estimators=400, num_leaves=63, min_child_samples=300, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.8, n_jobs=2, random_state=SEED, verbose=-1)


def X_of(d, cols):
    X = d[cols].copy()
    for c in CATS:
        if c in X:
            X[c] = X[c].astype("category")
    return X


def aipw(d, treat, extra_conf=(), label=None):
    d = d[d[treat].notna()].copy()
    conf = CONF + list(extra_conf)
    A = d[treat].astype(int).to_numpy()
    Y = d["malaria_rdt_pos"].astype(int).to_numpy()
    w = d["weight_pooled"].astype(float).to_numpy()
    w = w / w.mean()
    X = X_of(d, conf)
    XA = X.copy()
    XA["__A"] = A
    m1 = np.zeros(len(d)); m0 = np.zeros(len(d)); e = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=5).split(d, Y, d["grp"]):
        ps = lgb.LGBMClassifier(objective="binary", **P).fit(X.iloc[tr], A[tr], sample_weight=w[tr])
        e[te] = ps.predict_proba(X.iloc[te])[:, 1]
        om = lgb.LGBMClassifier(objective="binary", **P).fit(XA.iloc[tr], Y[tr], sample_weight=w[tr])
        X1 = XA.iloc[te].copy(); X1["__A"] = 1
        X0 = XA.iloc[te].copy(); X0["__A"] = 0
        m1[te] = om.predict_proba(X1)[:, 1]
        m0[te] = om.predict_proba(X0)[:, 1]
    et = np.clip(e, 0.02, 0.98)
    psi1 = m1 + A * (Y - m1) / et
    psi0 = m0 + (1 - A) * (Y - m0) / (1 - et)
    d["psi1"], d["psi0"], d["psi"] = psi1, psi0, psi1 - psi0
    d["e"], d["w_"] = e, w

    def est(sub):
        ww = sub["w_"].to_numpy()
        mu1 = np.average(sub["psi1"], weights=ww); mu0 = np.average(sub["psi0"], weights=ww)
        rd = mu1 - mu0
        # cluster-robust SE of weighted means (influence functions summed within cluster)
        def se(col, mu):
            inf = ww * (sub[col].to_numpy() - mu) / ww.sum()
            g = pd.Series(inf).groupby(sub["grp"].to_numpy()).sum()
            return np.sqrt((len(g) / (len(g) - 1)) * (g ** 2).sum())
        inf_rd = ww * (sub["psi"].to_numpy() - rd) / ww.sum()
        g = pd.Series(inf_rd).groupby(sub["grp"].to_numpy()).sum()
        se_rd = np.sqrt((len(g) / (len(g) - 1)) * (g ** 2).sum())
        # log RR via delta method
        inf_lrr = (ww * (sub["psi1"].to_numpy() - mu1) / ww.sum()) / mu1 - (ww * (sub["psi0"].to_numpy() - mu0) / ww.sum()) / mu0
        g2 = pd.Series(inf_lrr).groupby(sub["grp"].to_numpy()).sum()
        se_lrr = np.sqrt((len(g2) / (len(g2) - 1)) * (g2 ** 2).sum())
        rr = mu1 / mu0
        return dict(n=len(sub), n_clusters=sub["grp"].nunique(), treated_pct=round(100 * np.average(sub[treat], weights=ww), 1),
                    risk_treated=round(100 * mu1, 2), risk_untreated=round(100 * mu0, 2),
                    rd_pp=round(100 * rd, 2), rd_lo=round(100 * (rd - 1.96 * se_rd), 2), rd_hi=round(100 * (rd + 1.96 * se_rd), 2),
                    rr=round(rr, 3), rr_lo=round(rr * np.exp(-1.96 * se_lrr), 3), rr_hi=round(rr * np.exp(1.96 * se_lrr), 3),
                    protective_efficacy_pct=round(100 * (1 - rr), 1))

    out = [dict(treatment=label or treat, subgroup="overall", level="all", **est(d))]
    d["pfpr2000_tertile"] = pd.qcut(d["pfpr_2_10_2000"], 3, labels=["low", "medium", "high"])
    d["age_group"] = pd.cut(d["child_age_months"], [5, 23, 59], labels=["6-23 m", "24-59 m"])
    d["residence"] = d["urban"].map({1: "urban", 0: "rural"})
    for sg in ["pfpr2000_tertile", "age_group", "wealth_quintile", "residence", "period", "country"]:
        for lev, sub in d.groupby(sg, observed=True):
            if len(sub) > 2000 and sub[treat].nunique() == 2:
                out.append(dict(treatment=label or treat, subgroup=sg, level=str(lev), **est(sub)))
    # overlap diagnostics
    diag = dict(treatment=label or treat, ps_min=float(e.min()), ps_max=float(e.max()),
                pct_trimmed=float(((e < 0.02) | (e > 0.98)).mean() * 100),
                naive_rd_pp=round(100 * (np.average(Y[A == 1], weights=w[A == 1]) - np.average(Y[A == 0], weights=w[A == 0])), 2))
    return out, diag


def main():
    import sys
    which = sys.argv[1]
    d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet")
    d["grp"] = d["survey_key"] + "_" + d["cluster"].astype(int).astype(str)
    spec = {"itn_use": ("slept_under_itn", ["hh_irs_12m"], "Child slept under ITN", None),
            "itn_own": ("hh_has_itn", ["hh_irs_12m"], "Household owns >=1 ITN", None),
            "irs": ("hh_irs_12m", ["hh_has_itn"], "Dwelling sprayed (IRS) in last 12 m", "irs_asked")}[which]
    treat, extra, label, restrict = spec
    if restrict:
        d = d[d[restrict] == 1]
    if which == "irs":
        # positivity: keep survey-regions where IRS was actually deployed (>=10% of children's dwellings sprayed)
        reg = pd.read_parquet(f"{ROOT}/final/Survey_data/children_under5_harmonized.parquet",
                              columns=["survey_key", "cluster", "region"]).drop_duplicates(["survey_key", "cluster"])
        reg["cluster"] = reg["cluster"].astype(float)
        d = d.merge(reg, on=["survey_key", "cluster"], how="left")
        d["sr"] = d["survey_key"] + "|" + d["region"].astype(str)
        cov = d.groupby("sr")["hh_irs_12m"].apply(lambda x: (x * d.loc[x.index, "weight_pooled"]).sum() / d.loc[x.index, "weight_pooled"].sum())
        keep = cov[cov >= 0.10].index
        print("IRS regions kept", len(keep), "of", cov.size, flush=True)
        d = d[d["sr"].isin(keep)].copy()
    r, dg = aipw(d, treat, extra, label)
    pd.DataFrame(r).to_csv(f"{BASE}/results/causal_{which}.csv", index=False)
    pd.DataFrame([dg]).to_csv(f"{BASE}/results/causal_{which}_overlap.csv", index=False)
    print(label, r[0], dg, flush=True)


if __name__ == "__main__":
    main()
