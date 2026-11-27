"""Summarise the seven-learner comparison + super learner.

Outputs
  results/suite/metrics_suite.csv   – metrics per learner x design (CV, temporal test), with cluster-bootstrap 95% CIs for AUC
  results/suite/confusion_suite.pkl – weighted/unweighted 2x2 confusion matrices per learner x design
Thresholds: Youden-optimal threshold estimated in *training* data only
  CV design      – on all out-of-fold predictions (internal)
  temporal test  – on out-of-fold predictions of training-period surveys (2006–17), then applied unchanged to 2018–24
"""
from paths import ROOT, ML, RAW  # noqa: E402
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

warnings.filterwarnings("ignore")
import sys, os
BASE = ML
SRC = sys.argv[1] if len(sys.argv) > 1 else "suite_tuned"
S = f"{BASE}/results/{SRC}"
O = f"{BASE}/results/" + ("suite_final" if SRC == "suite_tuned" else "suite_default"); os.makedirs(O, exist_ok=True)
B = int(sys.argv[2]) if len(sys.argv) > 2 else 200
LEARNERS = ["logistic", "elasticnet", "rf", "xgboost", "lightgbm", "catboost", "mlp"]
LABEL = {"logistic": "Logistic regression (L2)", "elasticnet": "Elastic-net logistic regression", "rf": "Random forest",
         "xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost", "mlp": "Neural network (MLP)", "stack": "Super learner (stacked)"}
rng = np.random.default_rng(2026)

d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet", columns=["malaria_rdt_pos", "weight_pooled", "survey_key", "cluster", "survey_year"])
y = d["malaria_rdt_pos"].astype(int).to_numpy(); w = d["weight_pooled"].to_numpy(); w = w / w.mean()
grp = pd.factorize(d["survey_key"] + "_" + d["cluster"].astype(int).astype(str))[0]
train = (d["survey_year"] <= 2017).to_numpy(); test = ~train

P = {m: np.load(f"{S}/{m}.npz") for m in LEARNERS}
cv = {m: P[m]["cv"] for m in LEARNERS}; tp = {m: P[m]["temporal"] for m in LEARNERS}
fold = P["logistic"]["fold"]
secs = {m: float(P[m]["secs"]) for m in LEARNERS}

# ---------- super learner: logistic meta-learner on logits of base learners ----------
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
Z = np.column_stack([lg(cv[m]) for m in LEARNERS])
stack_cv = np.zeros(len(y))
for k in range(5):  # cross-validated meta-learner (same folds) -> honest stacked OOF predictions
    tr, te = fold != k, fold == k
    meta = LogisticRegression(C=1.0, max_iter=1000).fit(Z[tr], y[tr], sample_weight=w[tr])
    stack_cv[te] = meta.predict_proba(Z[te])[:, 1]
meta_t = LogisticRegression(C=1.0, max_iter=1000).fit(Z[train], y[train], sample_weight=w[train])
Zt = np.column_stack([lg(np.nan_to_num(tp[m], nan=0.5)) for m in LEARNERS])
stack_t = np.full(len(y), np.nan); stack_t[test] = meta_t.predict_proba(Zt[test])[:, 1]
cv["stack"], tp["stack"] = stack_cv, stack_t
meta_full = LogisticRegression(C=1.0, max_iter=1000).fit(Z, y, sample_weight=w)
weights = dict(zip(LEARNERS, meta_full.coef_[0].round(3)))
secs["stack"] = sum(secs.values())
MODELS = LEARNERS + ["stack"]


def youden(yy, pp, ww):
    f, t, th = roc_curve(yy, pp, sample_weight=ww); return float(th[np.argmax(t - f)])


def cal_slope(yy, pp, ww):
    m = LogisticRegression(C=1e6, max_iter=500).fit(lg(pp)[:, None], yy, sample_weight=ww)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def conf(yy, pp, ww, t):
    yh = (pp >= t).astype(int)
    cells = {"tn": (yy == 0) & (yh == 0), "fp": (yy == 0) & (yh == 1), "fn": (yy == 1) & (yh == 0), "tp": (yy == 1) & (yh == 1)}
    return {k: float(ww[m].sum()) for k, m in cells.items()}, {k: int(m.sum()) for k, m in cells.items()}


def boot_auc(yy, pp, ww, gg, ref=None):
    """Cluster bootstrap of AUC (and of AUC difference vs ref predictions)."""
    ug = np.unique(gg); idx_by = pd.Series(np.arange(len(gg))).groupby(gg).apply(np.array)
    a, dlt = [], []
    for _ in range(B):
        s = np.concatenate(idx_by.loc[rng.choice(ug, len(ug))].to_numpy())
        a.append(roc_auc_score(yy[s], pp[s], sample_weight=ww[s]))
        if ref is not None:
            dlt.append(a[-1] - roc_auc_score(yy[s], ref[s], sample_weight=ww[s]))
    out = np.percentile(a, [2.5, 97.5]).tolist()
    return out + (np.percentile(dlt, [2.5, 97.5]).tolist() if ref is not None else [np.nan, np.nan])


rows, CM = [], {}
for design, mask, preds in [("cv", np.ones(len(y), bool), cv), ("temporal", test, tp)]:
    yy, ww, gg = y[mask], w[mask], grp[mask]
    aucs = {m: roc_auc_score(yy, preds[m][mask], sample_weight=ww) for m in MODELS}
    best = max(aucs, key=aucs.get)
    for m in MODELS:
        pp = preds[m][mask]
        thr = youden(y, cv[m], w) if design == "cv" else youden(y[train], cv[m][train], w[train])
        W, N = conf(yy, pp, ww, thr)
        sens = W["tp"] / (W["tp"] + W["fn"]); spec = W["tn"] / (W["tn"] + W["fp"])
        ppv = W["tp"] / (W["tp"] + W["fp"]); npv = W["tn"] / (W["tn"] + W["fn"])
        slope, icpt = cal_slope(yy, pp, ww)
        lo, hi, dlo, dhi = boot_auc(yy, pp, ww, gg, None if m == best else preds[best][mask]) if B else [np.nan] * 4
        r = dict(design=design, model=m, label=LABEL[m], n=int(mask.sum()), prevalence=float(np.average(yy, weights=ww)),
                 auc=aucs[m], auc_lo=lo, auc_hi=hi, d_auc_vs_best=aucs[m] - aucs[best], d_lo=dlo, d_hi=dhi, best=best,
                 pr_auc=average_precision_score(yy, pp, sample_weight=ww), brier=float(np.average((pp - yy) ** 2, weights=ww)),
                 cal_slope=slope, cal_intercept=icpt, threshold=thr, sensitivity=sens, specificity=spec, ppv=ppv, npv=npv,
                 accuracy=(W["tp"] + W["tn"]) / sum(W.values()), f1=2 * ppv * sens / (ppv + sens), youden=sens + spec - 1,
                 train_secs=secs[m])
        rows.append(r); CM[(design, m)] = dict(W=W, N=N, **r)
        print(design, m, round(r["auc"], 3), [round(x, 3) for x in (lo, hi)], flush=True)

mt = pd.DataFrame(rows); mt.to_csv(f"{O}/metrics_suite.csv", index=False)
pd.DataFrame({"y": y[test], "w": w[test], **{m: tp[m][test] for m in MODELS}}).to_parquet(f"{O}/test_predictions.parquet", index=False)
pickle.dump(dict(cm=CM, label=LABEL, stack_weights=weights), open(f"{O}/confusion_suite.pkl", "wb"))
print(mt[["design", "model", "auc", "auc_lo", "auc_hi", "pr_auc", "brier", "cal_slope", "sensitivity", "specificity", "ppv"]].round(3).to_string())
print("stack weights", weights)
