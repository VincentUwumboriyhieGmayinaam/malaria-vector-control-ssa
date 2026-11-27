"""Decision-curve analysis and recalibration on the held-out 2018–24 test set.

Decision curve: survey-weighted net benefit NB(t) = TP/N - FP/N * t/(1-t) for thresholds 0.05–0.60,
for selected models vs 'treat all' and 'treat none'.
Recalibration (model updating): logistic recalibration of intercept and slope, logit(p_new) = a + b*logit(p),
estimated honestly by leave-surveys-out cross-validation WITHIN the test set (5 folds grouped by survey):
the update for each survey is learnt from the other test surveys only. Reports calibration intercept/slope,
Brier score and expected calibration error (ECE, 10 weighted deciles) before and after updating.
Outputs: results/dca.csv, results/recal.csv, results/recal_deciles.csv
"""
from paths import ROOT, ML, RAW  # noqa: E402
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

BASE = ML; SD = f"{BASE}/results/suite_final"
pr = pd.read_parquet(f"{SD}/test_predictions.parquet")
meta = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet", columns=["survey_year", "survey_key"])
meta = meta[meta["survey_year"] > 2017].reset_index(drop=True)
assert len(meta) == len(pr)
y, w = pr["y"].to_numpy(), pr["w"].to_numpy(); w = w / w.mean(); sk = meta["survey_key"].to_numpy()
MODELS = ["stack", "catboost", "xgboost", "lightgbm", "rf", "mlp", "elasticnet", "logistic"]
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

# ---- decision curve ----
rows = []; N = w.sum(); prev = np.average(y, weights=w)
for t in np.round(np.arange(0.05, 0.605, 0.01), 2):
    odds = t / (1 - t)
    rows.append(dict(model="treat_all", t=t, nb=prev - (1 - prev) * odds))
    rows.append(dict(model="treat_none", t=t, nb=0.0))
    for m in MODELS:
        pos = pr[m].to_numpy() >= t
        tp = w[pos & (y == 1)].sum() / N; fp = w[pos & (y == 0)].sum() / N
        rows.append(dict(model=m, t=t, nb=tp - fp * odds))
dca = pd.DataFrame(rows); dca.to_csv(f"{BASE}/results/dca.csv", index=False)


def cal(p):
    m = LogisticRegression(C=1e6, max_iter=500).fit(lg(p)[:, None], y, sample_weight=w)
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    dd = pd.DataFrame(dict(p=p, y=y, w=w, q=q)).groupby("q").apply(lambda g: pd.Series(dict(
        pm=np.average(g.p, weights=g.w), om=np.average(g.y, weights=g.w), ws=g.w.sum())))
    ece = float(np.sum(dd.ws * np.abs(dd.pm - dd.om)) / dd.ws.sum())
    return float(m.intercept_[0]), float(m.coef_[0, 0]), float(np.average((p - y) ** 2, weights=w)), ece, dd


rec, dec = [], []
for m in MODELS:
    p = pr[m].to_numpy(); pn = np.zeros_like(p)
    for tr, te in GroupKFold(n_splits=5).split(p, y, sk):
        u = LogisticRegression(C=1e6, max_iter=500).fit(lg(p[tr])[:, None], y[tr], sample_weight=w[tr])
        pn[te] = u.predict_proba(lg(p[te])[:, None])[:, 1]
    for ver, pp in [("original", p), ("updated", pn)]:
        a, b, br, ece, dd = cal(pp)
        rec.append(dict(model=m, version=ver, cal_intercept=a, cal_slope=b, brier=br, ece=ece))
        dec.append(dd.assign(model=m, version=ver))
rc = pd.DataFrame(rec); rc.to_csv(f"{BASE}/results/recal.csv", index=False)
pd.concat(dec).reset_index().to_csv(f"{BASE}/results/recal_deciles.csv", index=False)
print(rc.round(3).to_string())
piv = dca[dca.t.isin([0.1, 0.2, 0.3, 0.4])].pivot(index="model", columns="t", values="nb").round(4); print(piv)
