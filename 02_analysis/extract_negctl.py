"""Extract diarrhoea (h11) and cough (h31) in the last 2 weeks for children, linked as in harmonize.py (cluster, household, line=b16).
Only for surveys in the analysis file. Output: ml/negctl_outcomes.parquet"""
from paths import ROOT, ML, RAW  # noqa: E402
import sys, numpy as np, pandas as pd
sys.path.insert(0, ROOT)
import harmonize as H, dhsread as d
keys = set(pd.read_parquet(f"{ML}/analysis_children_6_59m.parquet", columns=["survey_key"])["survey_key"].unique())
out, log = [], []
for key, m in H.META.items():
    if key not in keys: continue
    f = m["files"]; p = H.path(f["KR"]) if "KR" in f else None
    if p is None: log.append((key, "no KR")); continue
    try:
        kr, _, _ = d.read_zip(p, ["v001", "v002", "b16", "h11", "h31", "h31b", "b5"])
    except Exception as e:
        log.append((key, repr(e)[:80])); continue
    if "b16" not in kr: log.append((key, "no b16")); continue
    kr = kr[kr["b16"].notna() & (kr["b16"] > 0)].drop_duplicates(["v001", "v002", "b16"])
    k = pd.DataFrame({"survey_key": key, "cluster": kr["v001"], "household": kr["v002"], "line": kr["b16"]})
    k["diarrhoea_2wks"] = H.yesno(kr["h11"], [1, 2], [0]) if "h11" in kr else np.nan
    k["cough_2wks"] = H.yesno(kr["h31"], [1, 2], [0]) if "h31" in kr else np.nan
    out.append(k); log.append((key, f"ok n={len(k)}"))
o = pd.concat(out, ignore_index=True)
o.to_parquet(f"{ML}/negctl_outcomes.parquet", index=False)
print(pd.DataFrame(log, columns=["key", "status"]).status.str[:5].value_counts()); print(o[["diarrhoea_2wks", "cough_2wks"]].mean(), len(o))
