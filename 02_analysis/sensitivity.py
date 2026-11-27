"""Priority sensitivity analyses for Paper 1 (reviewer-anticipated queries).

All use the same cross-fitted AIPW estimator as causal_aipw.py (LightGBM nuisance models, 5 cluster-grouped folds,
propensity trimmed to [0.02, 0.98], survey weights, cluster-robust influence-function SEs). Overall estimates only.

Runs (python3 sensitivity.py <run> ... ; results/sens/<run>.csv):
  micro_*    outcome = microscopy-confirmed P. falciparum, in children with both tests;  micro_rdt_* = RDT in the same children
  noact_*    RDT outcome, excluding children who took an ACT for fever in the last 2 weeks (HRP2 persistence)
  nomap_*    adjustment set without any Malaria Atlas Project layer (PfPR 2000/lag5, Pf incidence 2000)
  negctl_*   negative-control outcomes nets should not affect: diarrhoea or cough in the last 2 weeks
  comm_*     community ITN coverage (leave-one-out share of other children in the cluster under an ITN) >=50% vs <50%,
             all children (adjusting for own ITN use), non-users only (mass effect) and users only
"""
from paths import ROOT, ML, RAW  # noqa: E402
import sys
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

BASE = ML; OUT = f"{BASE}/results/sens"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, BASE)
from causal_aipw import CONF, CATS, P, X_of  # noqa: E402

MAP = ["pfpr_2_10_2000", "pfpr_2_10_lag5", "pf_incidence_2000"]


def aipw(d, treat, outcome, conf, label):
    d = d[d[treat].notna() & d[outcome].notna()].copy()
    A = d[treat].astype(int).to_numpy(); Y = d[outcome].astype(int).to_numpy()
    w = d["weight_pooled"].astype(float).to_numpy(); w = w / w.mean()
    X = X_of(d, conf); XA = X.copy(); XA["__A"] = A
    m1 = np.zeros(len(d)); m0 = np.zeros(len(d)); e = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=5).split(d, Y, d["grp"]):
        e[te] = lgb.LGBMClassifier(objective="binary", **P).fit(X.iloc[tr], A[tr], sample_weight=w[tr]).predict_proba(X.iloc[te])[:, 1]
        om = lgb.LGBMClassifier(objective="binary", **P).fit(XA.iloc[tr], Y[tr], sample_weight=w[tr])
        X1 = XA.iloc[te].copy(); X1["__A"] = 1; X0 = XA.iloc[te].copy(); X0["__A"] = 0
        m1[te] = om.predict_proba(X1)[:, 1]; m0[te] = om.predict_proba(X0)[:, 1]
    et = np.clip(e, 0.02, 0.98)
    p1 = m1 + A * (Y - m1) / et; p0 = m0 + (1 - A) * (Y - m0) / (1 - et)
    mu1, mu0 = np.average(p1, weights=w), np.average(p0, weights=w); rd = mu1 - mu0
    g = d["grp"].to_numpy()

    def cse(inf):
        s = pd.Series(inf).groupby(g).sum(); return np.sqrt(len(s) / (len(s) - 1) * (s ** 2).sum())
    se_rd = cse(w * ((p1 - p0) - rd) / w.sum())
    se_l = cse((w * (p1 - mu1) / w.sum()) / mu1 - (w * (p0 - mu0) / w.sum()) / mu0)
    rr = mu1 / mu0
    naive = np.average(Y[A == 1], weights=w[A == 1]) - np.average(Y[A == 0], weights=w[A == 0])
    return dict(run=label, treatment=treat, outcome=outcome, n=len(d), n_clusters=int(pd.Series(g).nunique()),
                n_countries=int(d["country"].nunique()), treated_pct=100 * np.average(A, weights=w), outcome_pct=100 * np.average(Y, weights=w),
                risk_treated=100 * mu1, risk_untreated=100 * mu0, rd_pp=100 * rd, rd_lo=100 * (rd - 1.96 * se_rd), rd_hi=100 * (rd + 1.96 * se_rd),
                rr=rr, rr_lo=rr * np.exp(-1.96 * se_l), rr_hi=rr * np.exp(1.96 * se_l), naive_rd_pp=100 * naive,
                pct_trimmed=100 * float(((e < 0.02) | (e > 0.98)).mean()))


def load():
    d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet")
    h = pd.read_parquet(f"{ROOT}/final/Survey_data/children_under5_harmonized.parquet",
                        columns=["survey_key", "cluster", "household", "line", "malaria_micro_pos", "fever_took_act", "region"])
    for c in ["cluster", "household", "line"]:
        h[c] = pd.to_numeric(h[c], errors="coerce").astype(float); d[c] = d[c].astype(float)
    h = h.drop_duplicates(["survey_key", "cluster", "household", "line"])
    n0 = len(d); d = d.merge(h, on=["survey_key", "cluster", "household", "line"], how="left"); assert len(d) == n0
    nc = pd.read_parquet(f"{BASE}/negctl_outcomes.parquet")
    for c in ["cluster", "household", "line"]:
        nc[c] = nc[c].astype(float)
    nc = nc.drop_duplicates(["survey_key", "cluster", "household", "line"])
    d = d.merge(nc, on=["survey_key", "cluster", "household", "line"], how="left"); assert len(d) == n0
    d["grp"] = d["survey_key"] + "_" + d["cluster"].astype(int).astype(str)
    # leave-one-out community ITN coverage (children 6-59 m in the same cluster)
    u = d["slept_under_itn"]; s = u.groupby(d["grp"]).transform("sum"); k = u.notna().groupby(d["grp"]).transform("sum")
    d["comm_itn_cov"] = np.where((k - u.notna()) >= 4, (s - u.fillna(0)) / (k - u.notna()), np.nan)
    d["comm_itn_high"] = np.where(d["comm_itn_cov"].notna(), (d["comm_itn_cov"] >= 0.5).astype(float), np.nan)
    return d


def irs_subset(d):
    d = d[d["irs_asked"] == 1].copy()
    d["sr"] = d["survey_key"] + "|" + d["region"].astype(str)
    num = (d["hh_irs_12m"].fillna(0) * d["weight_pooled"]).groupby(d["sr"]).sum(); den = d["weight_pooled"].groupby(d["sr"]).sum()
    cov = (num / den.where(den > 0)).fillna(0)
    return d[d["sr"].isin(cov[cov >= 0.10].index)].copy()


SPEC = {"itn_use": ("slept_under_itn", ["hh_irs_12m"]), "itn_own": ("hh_has_itn", ["hh_irs_12m"]), "irs": ("hh_irs_12m", ["hh_has_itn"])}


def run(name, d):
    kind, _, ex = name.partition("_")
    if kind in ("micro", "noact", "nomap", "negctl"):
        if name.startswith("micro_rdt_"):
            ex = name[len("micro_rdt_"):]
        if kind == "negctl":
            oc, ex = ex.split("_", 1)
        treat, extra = SPEC[ex]
        dd = irs_subset(d) if ex == "irs" else d
        conf = CONF + extra; outcome = "malaria_rdt_pos"
        if kind == "micro":
            dd = dd[dd["malaria_micro_pos"].notna() & dd["malaria_rdt_pos"].notna()]
            outcome = "malaria_rdt_pos" if name.startswith("micro_rdt_") else "malaria_micro_pos"
        elif kind == "noact":
            dd = dd[~(pd.to_numeric(dd["fever_took_act"], errors="coerce").fillna(0) == 1)]
        elif kind == "nomap":
            conf = [c for c in conf if c not in MAP]
        elif kind == "negctl":
            outcome = {"diar": "diarrhoea_2wks", "cough": "cough_2wks"}[oc]
        return aipw(dd, treat, outcome, conf, name)
    if kind == "comm":
        conf = CONF + ["hh_irs_12m"]
        if ex == "all":
            return aipw(d, "comm_itn_high", "malaria_rdt_pos", conf + ["slept_under_itn"], name)
        dd = d[d["slept_under_itn"] == (0 if ex == "nonusers" else 1)]
        return aipw(dd, "comm_itn_high", "malaria_rdt_pos", conf, name)
    raise ValueError(name)


if __name__ == "__main__":
    d = load()
    print("loaded", len(d), "micro avail", int(d["malaria_micro_pos"].notna().sum()), "diar avail", int(d["diarrhoea_2wks"].notna().sum()),
          "comm avail", int(d["comm_itn_cov"].notna().sum()), flush=True)
    for name in sys.argv[1:]:
        if os.path.exists(f"{OUT}/{name}.csv"):
            continue
        r = run(name, d)
        pd.DataFrame([r]).to_csv(f"{OUT}/{name}.csv", index=False)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
