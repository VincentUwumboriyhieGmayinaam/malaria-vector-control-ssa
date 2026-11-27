"""Aim 1 baseline: predictive models for malaria RDT positivity (children 6-59 months).

Models   : survey-weighted logistic regression (L2, imputed + missing flags) vs LightGBM
Validation (all weighted by weight_pooled):
  A. cluster-grouped 5-fold CV (children of one cluster never split across train/test)
  B. leave-one-country-out (spatial transportability)
  C. temporal: train surveys <= 2017, test 2018-2024
Feature sets: main (no survey-year PfPR) and sensitivity (+ survey-year PfPR)
Outputs: results/metrics.csv, results/oof_predictions.parquet, models/lgbm_full.txt
"""
from paths import ROOT, ML, RAW  # noqa: E402
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = ML
os.makedirs(f"{BASE}/results", exist_ok=True)
os.makedirs(f"{BASE}/models", exist_ok=True)
SEED = 2026

EXPOSURES = ["slept_under_itn", "hh_has_itn", "hh_itn_access", "hh_irs_12m"]
NUM = ["child_age_months", "child_sex_male", "wealth_quintile", "urban", "hh_members", "hh_children_u5",
       "hh_head_male", "hh_head_age", "improved_water", "improved_toilet", "electricity", "clean_fuel",
       "improved_floor", "improved_wall", "improved_roof", "mother_age", "mother_education", "mother_parity",
       "interview_month", "altitude_m", "survey_year",
       "pfpr_2_10_2000", "pfpr_2_10_lag5", "pf_incidence_2000", "rainfall_mm", "rainfall_mm_lag5", "temp_mean_c",
       "temp_diurnal_range_c", "lst_c", "evi", "aridity_index", "wet_days", "travel_time_city_min", "nightlights",
       "pop_density", "human_footprint", "irrigation"]
CAT = ["country", "survey_type"]
LGB_PARAMS = dict(objective="binary", learning_rate=0.05, n_estimators=700, num_leaves=63, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=2,
                  random_state=SEED, verbose=-1)


def metrics(y, p, w):
    return dict(n=int(len(y)), prevalence=float(np.average(y, weights=w)),
                auc=float(roc_auc_score(y, p, sample_weight=w)),
                pr_auc=float(average_precision_score(y, p, sample_weight=w)),
                brier=float(brier_score_loss(y, p, sample_weight=w)),
                mean_pred=float(np.average(p, weights=w)))


def lgb_fit_predict(Xtr, ytr, wtr, Xte, cats):
    m = lgb.LGBMClassifier(**LGB_PARAMS)
    m.fit(Xtr, ytr, sample_weight=wtr, categorical_feature=[c for c in cats if c in Xtr.columns])
    return m.predict_proba(Xte)[:, 1], m


def logit_pipeline(num, cat):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cat),
    ])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs"))])


def prep(d, feats, cats):
    X = d[feats].copy()
    for c in cats:
        if c in X:
            X[c] = X[c].astype("category")
    return X


def run():
    d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet")
    d["grp"] = d["survey_key"] + "_" + d["cluster"].astype(int).astype(str)
    y = d["malaria_rdt_pos"].astype(int).to_numpy()
    w = d["weight_pooled"].astype(float).to_numpy()
    w = w / w.mean()
    rows, oof = [], pd.DataFrame({"row": np.arange(len(d))})
    sets = {"main": EXPOSURES + NUM, "sensitivity_pfpr_survey_year": EXPOSURES + NUM + ["pfpr_2_10"]}

    for fs_name, feats in sets.items():
        # ---- A. cluster-grouped 5-fold CV ----
        for model in ("logistic", "lightgbm"):
            t = time.time()
            p = np.zeros(len(d))
            for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(d, y, d["grp"])):
                if model == "lightgbm":
                    X = prep(d, feats + CAT, CAT)
                    p[te], _ = lgb_fit_predict(X.iloc[tr], y[tr], w[tr], X.iloc[te], CAT)
                else:
                    pipe = logit_pipeline(feats, CAT)
                    pipe.fit(d.iloc[tr][feats + CAT], y[tr], lr__sample_weight=w[tr])
                    p[te] = pipe.predict_proba(d.iloc[te][feats + CAT])[:, 1]
            rows.append(dict(feature_set=fs_name, validation="cluster_5fold", model=model, **metrics(y, p, w),
                             secs=round(time.time() - t)))
            oof[f"{fs_name}__{model}"] = p
            print(rows[-1], flush=True)
            if fs_name != "main" and model == "logistic":
                break

        if fs_name != "main":
            continue
        # ---- B. leave-one-country-out (no country feature) ----
        feats_nc = feats + ["survey_type"]
        X = prep(d, feats_nc, ["survey_type"])
        p = np.zeros(len(d))
        per_country = []
        for c in sorted(d["country"].unique()):
            te = (d["country"] == c).to_numpy()
            p[te], _ = lgb_fit_predict(X[~te], y[~te], w[~te], X[te], ["survey_type"])
            if y[te].min() != y[te].max():
                per_country.append(dict(country=c, **metrics(y[te], p[te], w[te])))
        rows.append(dict(feature_set=fs_name, validation="leave_one_country_out", model="lightgbm", **metrics(y, p, w)))
        print(rows[-1], flush=True)
        pd.DataFrame(per_country).to_csv(f"{BASE}/results/loco_by_country.csv", index=False)
        oof["main__lightgbm_loco"] = p
        # ---- C. temporal ----
        tr = (d["survey_year"] <= 2017).to_numpy()
        X = prep(d, feats + CAT, CAT)
        pt, _ = lgb_fit_predict(X[tr], y[tr], w[tr], X[~tr], CAT)
        rows.append(dict(feature_set=fs_name, validation="temporal_train<=2017_test>=2018", model="lightgbm",
                         **metrics(y[~tr], pt, w[~tr])))
        pipe = logit_pipeline(feats, CAT)
        pipe.fit(d[tr][feats + CAT], y[tr], lr__sample_weight=w[tr])
        pl = pipe.predict_proba(d[~tr][feats + CAT])[:, 1]
        rows.append(dict(feature_set=fs_name, validation="temporal_train<=2017_test>=2018", model="logistic",
                         **metrics(y[~tr], pl, w[~tr])))
        print(rows[-2:], flush=True)

    pd.DataFrame(rows).to_csv(f"{BASE}/results/metrics.csv", index=False)
    oof.to_parquet(f"{BASE}/results/oof_predictions.parquet", index=False)
    # ---- final model on all data (main features) for interpretation ----
    X = prep(d, sets["main"] + CAT, CAT)
    _, m = lgb_fit_predict(X, y, w, X.iloc[:10], CAT)
    m.booster_.save_model(f"{BASE}/models/lgbm_full_main.txt")
    json.dump({"features": sets["main"] + CAT, "params": LGB_PARAMS}, open(f"{BASE}/models/lgbm_full_main.json", "w"), indent=1)
    print("done")


if __name__ == "__main__":
    run()
