import sys, gc, pandas as pd, pyarrow.parquet as pq
base, label = sys.argv[1], sys.argv[2]
keys = sorted(pd.read_parquet(base + ".parquet", columns=["country"])["country"].dropna().unique())
half = len(keys) // 2
for part, ks in (("part1", keys[:half]), ("part2", keys[half:])):
    df = pd.read_parquet(base + ".parquet", filters=[("country", "in", list(ks))])
    for c in df.columns:
        t = str(df[c].dtype)
        if t.startswith("Int") or t.startswith("float"):
            df[c] = df[c].astype("float32")
        elif t in ("string", "object", "str"):
            df[c] = df[c].astype("string").str.slice(0, 244).astype("category")
    for c in ("weight", "weight_pooled", "wealth_score", "interview_cmc"):
        if c in df: df[c] = df[c].astype("float64")
    df.to_stata(f"{base}_{part}.dta", write_index=False, version=118, data_label=f"{label[:60]} {part} ({ks[0]}-{ks[-1]})")
    print(part, ks[0], "-", ks[-1], df.shape)
    del df; gc.collect()
