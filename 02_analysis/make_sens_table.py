"""Assemble sensitivity-analysis results + E-values -> results/sens_table.csv (used by report and Figure S3).
E-value (VanderWeele & Ding 2017) for a risk ratio below 1: with RR* = 1/RR, E = RR* + sqrt(RR* x (RR* - 1)).
For the CI, the E-value uses the bound closest to the null (1 if the CI includes 1)."""
from paths import ROOT, ML, RAW  # noqa: E402
import glob
import numpy as np
import pandas as pd

BASE = ML


def evalue(rr):
    if np.isnan(rr): return np.nan
    r = 1 / rr if rr < 1 else rr
    return r + np.sqrt(r * (r - 1))


def ev_ci(lo, hi):
    if lo <= 1 <= hi: return 1.0
    return evalue(hi if hi < 1 else lo)


main = pd.read_csv(f"{BASE}/results/causal_aipw_effects.csv").query("subgroup=='overall'")
mk = {"Child slept under ITN": "itn_use", "Household owns >=1 ITN": "itn_own", "Dwelling sprayed (IRS) in last 12 m": "irs"}
rows = []
for _, r in main.iterrows():
    rows.append(dict(exposure=mk[r.treatment], kind="main", order=0, analysis="Main analysis (RDT, all children)", n=r.n, treated_pct=r.treated_pct,
                     outcome_pct=np.nan, naive_rd_pp=np.nan, rd_pp=r.rd_pp, rd_lo=r.rd_lo, rd_hi=r.rd_hi, rr=r.rr, rr_lo=r.rr_lo, rr_hi=r.rr_hi))
ov = pd.concat([pd.read_csv(f) for f in glob.glob(f"{BASE}/results/causal_*_overlap.csv")]) if glob.glob(f"{BASE}/results/causal_*_overlap.csv") else None
S = pd.concat([pd.read_csv(f) for f in glob.glob(f"{BASE}/results/sens/*.csv") if "nomap_predict" not in f])
LAB = {"micro_rdt": (1, "RDT, children also tested by microscopy"), "micro": (2, "Microscopy outcome, same children"),
       "noact": (3, "Excluding children given an ACT for recent fever"), "nomap": (4, "Adjusted without MAP transmission layers"),
       "negctl_diar": (5, "Negative control: diarrhoea, last 2 weeks"), "negctl_cough": (6, "Negative control: cough, last 2 weeks")}
for _, r in S.iterrows():
    if r.run.startswith("comm_"): continue
    ex = r.run.split("_", 2)[-1] if r.run.startswith(("micro_rdt_", "negctl_")) else r.run.split("_", 1)[1]
    pre = r.run[: -len(ex) - 1]
    o, lab = LAB[pre]
    rows.append(dict(exposure=ex, kind="negctl" if pre.startswith("negctl") else "sens", order=o, analysis=lab, n=r.n, treated_pct=r.treated_pct,
                     outcome_pct=r.outcome_pct, naive_rd_pp=r.naive_rd_pp, rd_pp=r.rd_pp, rd_lo=r.rd_lo, rd_hi=r.rd_hi, rr=r.rr, rr_lo=r.rr_lo, rr_hi=r.rr_hi))
T = pd.DataFrame(rows)
T["e_point"] = T.rr.apply(evalue); T["e_ci"] = [ev_ci(a, b) for a, b in zip(T.rr_lo, T.rr_hi)]
T.loc[T.kind == "negctl", ["e_point", "e_ci"]] = np.nan
T = T.sort_values(["exposure", "order"]).reset_index(drop=True)
# keep a full grid per exposure for the forest plot (missing combinations dropped)
T.to_csv(f"{BASE}/results/sens_table.csv", index=False)
C = S[S.run.str.startswith("comm_")].copy()
C.to_csv(f"{BASE}/results/sens_community.csv", index=False)
print(T[["exposure", "analysis", "n", "rr", "rr_lo", "rr_hi", "e_point", "e_ci"]].round(3).to_string())
print(C[["run", "n", "treated_pct", "outcome_pct", "naive_rd_pp", "rd_pp", "rr", "rr_lo", "rr_hi"]].round(3).to_string())
