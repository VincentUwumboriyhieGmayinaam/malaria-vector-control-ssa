"""Hyperparameter tuning for the seven learners (training-period data only).

Data      : surveys 2006–2017 only (the 2018–24 temporal test set is never touched);
            a random 40% of survey clusters is used to keep tuning feasible on 2 CPU cores.
Inner CV  : 3-fold cluster-grouped CV (children of one cluster never split across folds).
Objective : survey-weighted log-loss (a proper scoring rule: rewards discrimination AND calibration).
Search    : Optuna TPE sampler (Bayesian optimisation), seeded, with a median pruner; fixed budget per learner.
Boosters  : number of trees chosen by early stopping (50 rounds) on the inner validation fold;
            the final tree count is the mean best iteration x 1.1 (more data at refit).
Outputs   : results/tuning/best_params.json, results/tuning/trials_<learner>.csv
Usage     : python3 tune_suite.py <learner>
"""
from paths import ROOT, ML, RAW  # noqa: E402
import json
import os
import sys
import time
import warnings

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
BASE = ML; OUT = f"{BASE}/results/tuning"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, BASE)
from model_suite import FEATS, CAT, SEED, build  # noqa: E402

BUDGET = {"logistic": (10, 900), "elasticnet": (10, 1500), "lightgbm": (30, 2400), "xgboost": (25, 2400),
          "catboost": (15, 2700), "rf": (15, 2400), "mlp": (15, 2400)}  # (trials, seconds)


def space(name, t):
    if name == "logistic":
        return dict(C=t.suggest_float("C", 1e-3, 10, log=True))
    if name == "elasticnet":
        return dict(C=t.suggest_float("C", 1e-3, 1, log=True), l1_ratio=t.suggest_float("l1_ratio", 0.05, 0.95))
    if name == "lightgbm":
        return dict(learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True), num_leaves=t.suggest_int("num_leaves", 15, 255, log=True),
                    min_child_samples=t.suggest_int("min_child_samples", 20, 1000, log=True), subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0), reg_lambda=t.suggest_float("reg_lambda", 1e-3, 20, log=True),
                    reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True))
    if name == "xgboost":
        return dict(learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True), max_depth=t.suggest_int("max_depth", 3, 10),
                    min_child_weight=t.suggest_float("min_child_weight", 1, 200, log=True), subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0), reg_lambda=t.suggest_float("reg_lambda", 1e-3, 20, log=True),
                    reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True), gamma=t.suggest_float("gamma", 1e-3, 5, log=True))
    if name == "catboost":
        return dict(learning_rate=t.suggest_float("learning_rate", 0.03, 0.25, log=True), depth=t.suggest_int("depth", 4, 9),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 30, log=True), bagging_temperature=t.suggest_float("bagging_temperature", 0, 1),
                    random_strength=t.suggest_float("random_strength", 0.1, 5, log=True))
    if name == "rf":
        return dict(min_samples_leaf=t.suggest_int("min_samples_leaf", 5, 300, log=True), max_features=t.suggest_float("max_features", 0.1, 0.6),
                    max_samples=t.suggest_float("max_samples", 0.2, 0.7), max_depth=t.suggest_categorical("max_depth", [12, 18, 25, None]))
    if name == "mlp":
        h = t.suggest_categorical("hidden", ["64", "128-64", "256-128", "128-64-32"])
        return dict(hidden=h, alpha=t.suggest_float("alpha", 1e-5, 1e-1, log=True), learning_rate_init=t.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
                    batch_size=t.suggest_categorical("batch_size", [512, 1024, 2048]))


def main(name):
    d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet",
                        columns=list(dict.fromkeys(FEATS + CAT + ["malaria_rdt_pos", "weight_pooled", "survey_key", "cluster", "survey_year"])))
    d = d[d["survey_year"] <= 2017].reset_index(drop=True)
    g = d["survey_key"] + "_" + d["cluster"].astype(int).astype(str)
    rs = np.random.default_rng(SEED); ug = g.unique(); keep = set(rs.choice(ug, int(0.4 * len(ug)), replace=False))
    m = g.isin(keep).to_numpy(); d, g = d[m].reset_index(drop=True), g[m].reset_index(drop=True)
    y = d["malaria_rdt_pos"].astype(int).to_numpy(); w = d["weight_pooled"].to_numpy(); w = w / w.mean()
    X = d[FEATS + CAT].copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    folds = list(GroupKFold(n_splits=3).split(X, y, g))
    print(name, "tuning rows", len(d), flush=True)

    def objective(t):
        prm = space(name, t); losses, aucs, iters = [], [], []
        for k, (tr, te) in enumerate(folds):
            p, it = build(name, prm, X.iloc[tr], y[tr], w[tr], X.iloc[te], eval_set=(X.iloc[te], y[te], w[te]))
            losses.append(log_loss(y[te], np.clip(p, 1e-6, 1 - 1e-6), sample_weight=w[te]))
            aucs.append(roc_auc_score(y[te], p, sample_weight=w[te])); iters.append(it)
            t.report(float(np.mean(losses)), k)
            if t.should_prune():
                raise optuna.TrialPruned()
        t.set_user_attr("auc", float(np.mean(aucs)))
        t.set_user_attr("best_iter", float(np.mean([i for i in iters if i is not None])) if any(i is not None for i in iters) else None)
        return float(np.mean(losses))

    # trial 0 = the default (untuned) configuration, so tuning can only match or beat it
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0))
    from model_suite import DEFAULTS
    dflt = {k: v for k, v in DEFAULTS[name].items() if k in space(name, optuna.trial.FixedTrial(_fixed(name)))}
    if name == "rf":
        dflt["max_features"] = 0.15  # 'sqrt' of ~45 inputs, expressed as a fraction
    if dflt:
        study.enqueue_trial(dflt, skip_if_exists=True)
    t0 = time.time(); n, tmax = BUDGET[name]
    study.optimize(objective, n_trials=n, timeout=tmax, catch=(Exception,))
    tr = study.trials_dataframe(); tr.to_csv(f"{OUT}/trials_{name}.csv", index=False)
    best = study.best_trial; prm = dict(best.params)
    if name == "mlp":
        prm = space(name, optuna.trial.FixedTrial(best.params))
    bi = best.user_attrs.get("best_iter")
    if bi:
        prm["n_estimators"] = int(round(bi * 1.1))
    path = f"{OUT}/best_params.json"
    allp = json.load(open(path)) if os.path.exists(path) else {}
    first = study.trials[0]
    allp[name] = dict(params=prm, inner_cv_logloss=best.value, inner_cv_auc=best.user_attrs.get("auc"),
                      default_logloss=first.value if first.state.name == "COMPLETE" else None,
                      default_auc=first.user_attrs.get("auc"), n_trials=len(study.trials), secs=round(time.time() - t0))
    json.dump(allp, open(path, "w"), indent=1)
    print(name, "best", allp[name], flush=True)


def _fixed(name):
    """A valid point in the space, used only to read the space's parameter names."""
    pts = {"logistic": dict(C=1.0), "elasticnet": dict(C=0.1, l1_ratio=0.5),
           "lightgbm": dict(learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.001),
           "xgboost": dict(learning_rate=0.05, max_depth=7, min_child_weight=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.001, gamma=0.001),
           "catboost": dict(learning_rate=0.08, depth=6, l2_leaf_reg=3, bagging_temperature=1.0, random_strength=1.0),
           "rf": dict(min_samples_leaf=50, max_features=0.3, max_samples=0.3, max_depth=None),
           "mlp": dict(hidden="128-64", alpha=1e-3, learning_rate_init=1e-3, batch_size=1024)}
    return pts[name]


if __name__ == "__main__":
    main(sys.argv[1])
