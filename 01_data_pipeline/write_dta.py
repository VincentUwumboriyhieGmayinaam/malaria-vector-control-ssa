import sys, pandas as pd, numpy as np
base, label = sys.argv[1], sys.argv[2]
df = pd.read_parquet(base + ".parquet")
for c in df.columns:
    t = str(df[c].dtype)
    if t.startswith("Int") or t.startswith("float"):
        df[c] = df[c].astype("float32") if t != "float64" or True else df[c]
    elif t in ("string", "object"):
        df[c] = df[c].astype("string").str.slice(0, 244).astype("category")
# keep weights and cmc precise
for c in ("weight", "weight_pooled", "wealth_score", "interview_cmc"):
    if c in df: df[c] = df[c].astype("float64")
df.to_stata(base + ".dta", write_index=False, version=118, data_label=label[:80])
print("ok", df.shape)
