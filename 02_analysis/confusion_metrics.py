"""Survey-weighted 2x2 confusion matrices and threshold metrics for each model (out-of-fold predictions)."""
from paths import ROOT, ML, RAW  # noqa: E402
import numpy as np, pandas as pd, pickle
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score

BASE = ML
d = pd.read_parquet(f"{BASE}/analysis_children_6_59m.parquet", columns=["malaria_rdt_pos", "weight_pooled"])
y = d["malaria_rdt_pos"].to_numpy(int); w = (d["weight_pooled"] / d["weight_pooled"].mean()).to_numpy()
oof = pd.read_parquet(f"{BASE}/results/oof_predictions.parquet", columns=["main__lightgbm", "main__logistic", "main__lightgbm_loco"])
models = [("main__lightgbm", "LightGBM", "Cluster-grouped CV"), ("main__logistic", "Logistic regression", "Cluster-grouped CV"),
          ("main__lightgbm_loco", "LightGBM", "Leave-one-country-out")]
out, rows = {}, []
for col, mdl, val in models:
    p = oof[col].to_numpy()
    fpr, tpr, thr = roc_curve(y, p, sample_weight=w)
    k = np.argmax(tpr - fpr); t = float(thr[k])           # Youden-optimal threshold
    yhat = (p >= t).astype(int)
    cell = lambda a, b: ((y == a) & (yhat == b))
    tn, fp, fn, tp = [cell(a, b) for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    W = {k_: float(w[m].sum()) for k_, m in zip(["tn", "fp", "fn", "tp"], [tn, fp, fn, tp])}
    N = {k_: int(m.sum()) for k_, m in zip(["tn", "fp", "fn", "tp"], [tn, fp, fn, tp])}
    sens = W["tp"] / (W["tp"] + W["fn"]); spec = W["tn"] / (W["tn"] + W["fp"])
    ppv = W["tp"] / (W["tp"] + W["fp"]); npv = W["tn"] / (W["tn"] + W["fn"])
    acc = (W["tp"] + W["tn"]) / sum(W.values()); f1 = 2 * ppv * sens / (ppv + sens)
    brier = float(np.average((p - y) ** 2, weights=w))
    r = dict(model=mdl, validation=val, threshold=t, auc=roc_auc_score(y, p, sample_weight=w), pr_auc=average_precision_score(y, p, sample_weight=w),
             sensitivity=sens, specificity=spec, ppv=ppv, npv=npv, accuracy=acc, f1=f1, brier=brier, youden=sens + spec - 1)
    rows.append(r); out[f"{mdl} | {val}"] = dict(W=W, N=N, **r)
mt = pd.DataFrame(rows); mt.to_csv(f"{BASE}/results/threshold_metrics.csv", index=False)
pickle.dump(out, open(f"{BASE}/results/confusion.pkl", "wb"))
print(mt.round(3).to_string())
for k_, v in out.items(): print(k_, v["N"])
