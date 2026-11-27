"""Overfitting diagnostics for the model suite.

1. Train–validation gap: every learner (default and tuned hyperparameters) is fitted on the training part of
   cluster-grouped fold 0 and evaluated on (a) its own training data and (b) the held-out clusters of fold 0.
   A large gap (train AUC >> validation AUC, train log-loss << validation log-loss) indicates overfitting.
2. Learning curve for the best tuned learner: train on 10–100% of the fold-0 training clusters.
3. Boosting curves: training vs validation log-loss by number of trees for tuned LightGBM and XGBoost.
Outputs: results/overfit/{gap,learning_curve,boost_curve}.csv
"""
from paths import ROOT, ML, RAW  # noqa: E402
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
BASE = ML; OUT = f"{BASE}/results/overfit"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, BASE)
from model_suite import FEATS, CAT, SEED, DEFAULTS, build  # noqa: E402

TUNED = {k: v["params"] for k, v in json.load(open(f"{BASE}/results/tuning/best_params.json")).items()}
d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet", columns=FEATS + CAT + ["malaria_rdt_pos", "weight_pooled", "survey_key", "cluster"])
g = (d["survey_key"] + "_" + d["cluster"].astype(int).astype(str)).to_numpy()
y = d["malaria_rdt_pos"].astype(int).to_numpy(); w = d["weight_pooled"].to_numpy(); w = w / w.mean()
X = d[FEATS + CAT].copy()
for c in CAT:
    X[c] = X[c].astype("category")
tr, va = next(GroupKFold(n_splits=5).split(X, y, g))
# score training fit on a fixed 60 000-child sample of the training rows (keeps prediction cheap, unbiased)
rs = np.random.default_rng(SEED); tr_s = rs.choice(tr, 60000, replace=False)
ll = lambda yy, pp, ww: log_loss(yy, np.clip(pp, 1e-6, 1 - 1e-6), sample_weight=ww)
which = sys.argv[1:] or ["gap", "lc", "boost"]

if "gap" in which:
    rows = []
    for name in ["logistic", "elasticnet", "rf", "xgboost", "lightgbm", "catboost", "mlp"]:
        for ver, prm in [("default", DEFAULTS[name]), ("tuned", TUNED[name])]:
            t = time.time()
            Xte = pd.concat([X.iloc[tr_s], X.iloc[va]])
            p, _ = build(name, prm, X.iloc[tr], y[tr], w[tr], Xte)
            pt, pv = p[:len(tr_s)], p[len(tr_s):]
            rows.append(dict(model=name, version=ver, train_auc=roc_auc_score(y[tr_s], pt, sample_weight=w[tr_s]),
                             val_auc=roc_auc_score(y[va], pv, sample_weight=w[va]), train_logloss=ll(y[tr_s], pt, w[tr_s]),
                             val_logloss=ll(y[va], pv, w[va]), secs=round(time.time() - t)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}/gap.csv", index=False)

if "lc" in which:
    best = sys.argv[sys.argv.index("--best") + 1] if "--best" in sys.argv else "lightgbm"
    rows = []
    ug = np.unique(g[tr]); rs2 = np.random.default_rng(SEED + 1); order = rs2.permutation(ug)
    for frac in [0.05, 0.1, 0.25, 0.5, 0.75, 1.0]:
        keep = np.isin(g[tr], order[:int(frac * len(ug))]); sub = tr[keep]
        ts = sub if len(sub) <= 60000 else rs.choice(sub, 60000, replace=False)
        p, _ = build(best, TUNED[best], X.iloc[sub], y[sub], w[sub], pd.concat([X.iloc[ts], X.iloc[va]]))
        pt, pv = p[:len(ts)], p[len(ts):]
        rows.append(dict(model=best, frac=frac, n_train=int(len(sub)), train_auc=roc_auc_score(y[ts], pt, sample_weight=w[ts]),
                         val_auc=roc_auc_score(y[va], pv, sample_weight=w[va]), train_logloss=ll(y[ts], pt, w[ts]), val_logloss=ll(y[va], pv, w[va])))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/learning_curve.csv", index=False)

if "boost" in which:
    import lightgbm as lgb
    import xgboost as xgb
    from model_suite import LGB_PARAMS
    rows = []
    prm = dict(LGB_PARAMS); prm.update(TUNED["lightgbm"]); n = prm["n_estimators"]; prm["n_estimators"] = int(n * 2)
    m = lgb.LGBMClassifier(**prm)
    m.fit(X.iloc[tr], y[tr], sample_weight=w[tr], categorical_feature=CAT, eval_set=[(X.iloc[tr_s], y[tr_s]), (X.iloc[va], y[va])],
          eval_sample_weight=[w[tr_s], w[va]], eval_names=["train", "valid"], eval_metric="binary_logloss")
    ev = m.evals_result_
    for i in range(len(ev["train"]["binary_logloss"])):
        rows.append(dict(model="lightgbm", iteration=i + 1, train=ev["train"]["binary_logloss"][i], valid=ev["valid"]["binary_logloss"][i], chosen=n))
    px = dict(n_estimators=700, tree_method="hist", enable_categorical=True, max_cat_to_onehot=1, n_jobs=2, random_state=SEED, eval_metric="logloss")
    px.update(TUNED["xgboost"]); n = px["n_estimators"]; px["n_estimators"] = int(n * 2)
    mx = xgb.XGBClassifier(**px)
    mx.fit(X.iloc[tr], y[tr], sample_weight=w[tr], eval_set=[(X.iloc[tr_s], y[tr_s]), (X.iloc[va], y[va])],
           sample_weight_eval_set=[w[tr_s], w[va]], verbose=False)
    ev = mx.evals_result()
    for i in range(len(ev["validation_0"]["logloss"])):
        rows.append(dict(model="xgboost", iteration=i + 1, train=ev["validation_0"]["logloss"][i], valid=ev["validation_1"]["logloss"][i], chosen=n))
    pd.DataFrame(rows).to_csv(f"{OUT}/boost_curve.csv", index=False)
    print("boost done", flush=True)
