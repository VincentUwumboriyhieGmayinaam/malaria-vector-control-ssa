"""Prediction without Malaria Atlas Project layers: tuned LightGBM and logistic regression, same CV and temporal designs."""
from paths import ROOT, ML, RAW  # noqa: E402
import numpy as np, pandas as pd, json, sys
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
sys.path.insert(0, ML)
import model_suite as ms
MAP = ["pfpr_2_10_2000", "pfpr_2_10_lag5", "pf_incidence_2000"]
ms.FEATS = [f for f in ms.FEATS if f not in MAP]
d = pd.read_parquet(f"{ms.BASE}/analysis_children_6_59m.parquet", columns=list(dict.fromkeys(ms.FEATS + ms.CAT + ["malaria_rdt_pos", "weight_pooled", "survey_key", "cluster", "survey_year"])))
g = d["survey_key"] + "_" + d["cluster"].astype(int).astype(str)
y = d["malaria_rdt_pos"].astype(int).to_numpy(); w = d["weight_pooled"].to_numpy(); w = w / w.mean()
X = d[ms.FEATS + ms.CAT].copy()
for c in ms.CAT: X[c] = X[c].astype("category")
trm = (d["survey_year"] <= 2017).to_numpy()
rows = []
for m in ["lightgbm", "logistic"]:
    prm = ms.params_for(m, tuned=True); cv = np.zeros(len(d))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        cv[te] = ms.build(m, prm, X.iloc[tr], y[tr], w[tr], X.iloc[te])[0]
    pt = ms.build(m, prm, X[trm], y[trm], w[trm], X[~trm])[0]
    rows.append(dict(model=m, features="without MAP layers", n_features=len(ms.FEATS) + len(ms.CAT),
                     cv_auc=roc_auc_score(y, cv, sample_weight=w), temporal_auc=roc_auc_score(y[~trm], pt, sample_weight=w[~trm])))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{ms.BASE}/results/sens/nomap_predict.csv", index=False)
