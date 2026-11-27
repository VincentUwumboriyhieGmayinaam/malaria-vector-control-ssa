"""Paper 1 – comparison of seven supervised learners for malaria RDT positivity (children 6–59 months).

Learners (all survey-weighted with weight_pooled, same main feature set, same folds):
  1 logistic   – L2-penalised logistic regression: interpretable epidemiological reference (TRIPOD benchmark)
  2 elasticnet – elastic-net logistic regression: sparse linear model, handles correlated covariates
  3 rf         – random forest: bagged trees, robust non-linear baseline, little tuning needed
  4 xgboost    – XGBoost: regularised gradient boosting, widely used tabular benchmark
  5 lightgbm   – LightGBM: histogram/leaf-wise boosting, native categorical + missing handling, scales to 380k rows
  6 catboost   – CatBoost: ordered boosting with native categorical encoding (country), reduces target leakage
  7 mlp        – multilayer perceptron: non-tree flexible learner (different inductive bias)
  + stack      – super learner: logistic meta-learner on out-of-fold logits of learners 1–7 (built in suite_summary.py)

Designs:
  A. cluster-grouped 5-fold CV on all surveys (internal validation, out-of-fold predictions)
  B. temporal train/test split: train on surveys 2006–2017, test on surveys 2018–2024 (held-out test set)

Usage: python3 model_suite.py <learner>   -> results/suite/<learner>.npz
"""
from paths import ROOT, ML, RAW  # noqa: E402
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = ML
OUT = f"{BASE}/results/suite"
os.makedirs(OUT, exist_ok=True)
SEED = 2026
sys.path.insert(0, BASE)
from models_baseline import EXPOSURES, NUM, CAT, LGB_PARAMS  # identical feature set to the main analysis

FEATS = EXPOSURES + NUM


def linear_pre(scale=True):
    num = [("imp", SimpleImputer(strategy="median", add_indicator=True))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([("num", Pipeline(num), FEATS),
                              ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT)])


DEFAULTS = {
    "logistic": dict(C=1.0),
    "elasticnet": dict(C=0.1, l1_ratio=0.5),
    "rf": dict(n_estimators=300, min_samples_leaf=50, max_features="sqrt", max_samples=0.3, max_depth=None),
    "xgboost": dict(n_estimators=700, learning_rate=0.05, max_depth=7, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
    "lightgbm": {k: v for k, v in LGB_PARAMS.items() if k in ("learning_rate", "n_estimators", "num_leaves", "min_child_samples",
                                                               "subsample", "colsample_bytree", "reg_lambda")},
    "catboost": dict(iterations=800, learning_rate=0.08, depth=6, l2_leaf_reg=3),
    "mlp": dict(hidden="128-64", alpha=1e-3, batch_size=1024, learning_rate_init=1e-3),
}


def build(name, prm, Xtr, ytr, wtr, Xte, eval_set=None):
    """Fit learner `name` with hyperparameters `prm`; return (predicted probabilities for Xte, best iteration or None).
    eval_set=(X, y, w) switches on early stopping for the boosters (used only during tuning)."""
    prm = dict(prm)
    if name in ("logistic", "elasticnet", "mlp", "rf"):
        if name == "logistic":
            est = LogisticRegression(C=prm["C"], max_iter=2000, solver="lbfgs")
        elif name == "elasticnet":
            est = LogisticRegression(l1_ratio=prm["l1_ratio"], C=prm["C"], solver="saga", max_iter=300, tol=1e-3)
        elif name == "rf":
            from sklearn.ensemble import RandomForestClassifier
            est = RandomForestClassifier(n_estimators=prm.get("n_estimators", 300), min_samples_leaf=prm["min_samples_leaf"],
                                         max_features=prm["max_features"], max_samples=prm["max_samples"], max_depth=prm.get("max_depth"),
                                         n_jobs=2, random_state=SEED)
        else:
            from sklearn.neural_network import MLPClassifier
            hid = tuple(int(x) for x in str(prm["hidden"]).split("-"))
            est = MLPClassifier(hidden_layer_sizes=hid, alpha=prm["alpha"], batch_size=prm["batch_size"], learning_rate_init=prm["learning_rate_init"],
                                max_iter=40, early_stopping=True, validation_fraction=0.1, n_iter_no_change=4, random_state=SEED)
        pipe = Pipeline([("pre", linear_pre(scale=name != "rf")), ("m", est)])
        pipe.fit(Xtr, ytr, m__sample_weight=wtr)
        return pipe.predict_proba(Xte)[:, 1], None
    if name == "lightgbm":
        import lightgbm as lgb
        base = dict(LGB_PARAMS); base.update(prm)
        if eval_set is not None:
            base["n_estimators"] = 3000
        m = lgb.LGBMClassifier(**base)
        kw = {}
        if eval_set is not None:
            kw = dict(eval_set=[(eval_set[0], eval_set[1])], eval_sample_weight=[eval_set[2]], callbacks=[lgb.early_stopping(50, verbose=False)])
        m.fit(Xtr, ytr, sample_weight=wtr, categorical_feature=CAT, **kw)
        return m.predict_proba(Xte)[:, 1], (m.best_iteration_ if eval_set is not None else None)
    if name == "xgboost":
        import xgboost as xgb
        base = dict(n_estimators=700, tree_method="hist", enable_categorical=True, max_cat_to_onehot=1, n_jobs=2,
                    random_state=SEED, eval_metric="logloss"); base.update(prm)
        if eval_set is not None:
            base.update(n_estimators=3000, early_stopping_rounds=50)
        m = xgb.XGBClassifier(**base)
        kw = dict(eval_set=[(eval_set[0], eval_set[1])], sample_weight_eval_set=[eval_set[2]], verbose=False) if eval_set is not None else {}
        m.fit(Xtr, ytr, sample_weight=wtr, **kw)
        return m.predict_proba(Xte)[:, 1], (m.best_iteration + 1 if eval_set is not None else None)
    if name == "catboost":
        from catboost import CatBoostClassifier, Pool
        cast = lambda X: X.assign(**{c: X[c].astype(str) for c in CAT})
        base = dict(iterations=800, thread_count=2, random_seed=SEED, verbose=0, allow_writing_files=False)
        base.update({("iterations" if k == "n_estimators" else k): v for k, v in prm.items()})
        if eval_set is not None:
            base.update(iterations=3000, od_type="Iter", od_wait=50, use_best_model=True)
        m = CatBoostClassifier(**base)
        kw = dict(eval_set=Pool(cast(eval_set[0]), eval_set[1], weight=eval_set[2], cat_features=CAT)) if eval_set is not None else {}
        m.fit(cast(Xtr), ytr, sample_weight=wtr, cat_features=CAT, **kw)
        return m.predict_proba(cast(Xte))[:, 1], (m.get_best_iteration() + 1 if eval_set is not None else None)
    raise ValueError(name)


def params_for(name, tuned=False):
    if tuned:
        return json.load(open(f"{BASE}/results/tuning/best_params.json"))[name]["params"]
    return DEFAULTS[name]


def fit_predict(name, Xtr, ytr, wtr, Xte, tuned=False):
    return build(name, params_for(name, tuned), Xtr, ytr, wtr, Xte)[0]


def main(name, tuned=False):
    out = f"{BASE}/results/suite_tuned" if tuned else OUT
    os.makedirs(out, exist_ok=True)
    d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet",
                        columns=FEATS + CAT + ["malaria_rdt_pos", "weight_pooled", "survey_key", "cluster"])
    grp = d["survey_key"] + "_" + d["cluster"].astype(int).astype(str)
    y = d["malaria_rdt_pos"].astype(int).to_numpy()
    w = d["weight_pooled"].astype(float).to_numpy(); w = w / w.mean()
    X = d[FEATS + CAT].copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    t0 = time.time()
    cv = np.zeros(len(d)); fold = np.zeros(len(d), int)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, grp)):
        cv[te] = fit_predict(name, X.iloc[tr], y[tr], w[tr], X.iloc[te], tuned); fold[te] = k
        print(name, "fold", k, round(time.time() - t0), "s", flush=True)
    yr = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet", columns=["survey_year"])["survey_year"].to_numpy()
    trm = yr <= 2017
    temporal = np.full(len(d), np.nan)
    temporal[~trm] = fit_predict(name, X[trm], y[trm], w[trm], X[~trm], tuned)
    np.savez_compressed(f"{out}/{name}.npz", cv=cv, fold=fold, temporal=temporal, secs=time.time() - t0)
    print(name, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], tuned="--tuned" in sys.argv)
