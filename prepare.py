"""Parse IBM AML HI-Small, attach pattern labels, build features and the temporal split.

Inputs  (aml_data/): HI-Small_Trans.csv, HI-Small_Patterns.txt
Output  (aml_data/): hi_small.parquet  (one row per transaction, with features, split and pattern columns)
"""
import re, sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).parent / "aml_data"
t0 = time.time()

cols = ["Timestamp", "FromBank", "FromAcct", "ToBank", "ToAcct", "AmtRecv", "RecvCur",
        "AmtPaid", "PayCur", "Format", "IsLaundering"]
df = pd.read_csv(D / "HI-Small_Trans.csv", header=0, names=cols,
                 dtype={"FromBank": str, "FromAcct": str, "ToBank": str, "ToAcct": str})
print(f"loaded {len(df):,} transactions in {time.time()-t0:.0f}s")

# ---- pattern file -> (attempt_id, pattern) per transaction key ----
def key_frame(f):
    return (f["Timestamp"].astype(str) + "|" + f["FromBank"].astype(str) + "|" + f["FromAcct"].astype(str) + "|" +
            f["ToBank"].astype(str) + "|" + f["ToAcct"].astype(str) + "|" +
            f["AmtPaid"].astype(float).round(2).astype(str) + "|" + f["PayCur"].astype(str) + "|" + f["Format"].astype(str))

rows, attempt, pattern = [], -1, None
begin = re.compile(r"BEGIN LAUNDERING ATTEMPT - ([A-Z\-]+)")
for line in open(D / "HI-Small_Patterns.txt"):
    line = line.strip()
    m = begin.match(line)
    if m:
        attempt += 1; pattern = m.group(1); continue
    if not line or line.startswith("END"):
        continue
    parts = line.split(",")
    if len(parts) >= 11:
        rows.append(parts[:10] + [attempt, pattern])
pt = pd.DataFrame(rows, columns=cols[:10] + ["attempt", "pattern"])
pt["AmtPaid"] = pt["AmtPaid"].astype(float)
pt["key"] = key_frame(pt)
print(f"pattern file: {attempt+1} attempts, {len(pt):,} transaction lines")
print(pt.groupby("pattern")["attempt"].nunique().to_string())

df["key"] = key_frame(df)
# a transaction can belong to several attempts; keep all memberships
memb = pt.groupby("key").agg(patterns=("pattern", lambda s: "|".join(sorted(set(s)))),
                             attempts=("attempt", lambda s: "|".join(map(str, sorted(set(s))))))
df = df.join(memb, on="key")
df["patterns"] = df["patterns"].fillna("")
df["attempts"] = df["attempts"].fillna("")
matched = (df["patterns"] != "").sum()
print(f"matched {matched:,} of {len(pt):,} pattern lines to transactions; "
      f"laundering total {df.IsLaundering.sum():,}, laundering w/o pattern {((df.IsLaundering==1)&(df.patterns=='')).sum():,}")

# ---- transaction-only features (C1) ----
ts = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M")
df["ts"] = ts
df["hour"] = ts.dt.hour
df["dow"] = ts.dt.dayofweek
df["log_amt_paid"] = np.log1p(df["AmtPaid"])
df["log_amt_recv"] = np.log1p(df["AmtRecv"])
df["same_bank"] = (df.FromBank == df.ToBank).astype(np.int8)
df["same_acct"] = ((df.FromBank == df.ToBank) & (df.FromAcct == df.ToAcct)).astype(np.int8)
df["cross_currency"] = (df.RecvCur != df.PayCur).astype(np.int8)
df["amt_round"] = (np.isclose(df["AmtPaid"] % 100, 0)).astype(np.int8)
for c in ["RecvCur", "PayCur", "Format"]:
    df[c] = df[c].astype("category")

# ---- temporal 60/20/20 split by transaction order ----
df = df.sort_values("ts", kind="stable").reset_index(drop=True)
n = len(df); a, b = int(0.6 * n), int(0.8 * n)
df["split"] = np.where(df.index < a, "train", np.where(df.index < b, "val", "test"))
print(df.groupby("split").agg(n=("IsLaundering", "size"), pos=("IsLaundering", "sum"),
                              start=("ts", "min"), end=("ts", "max")).to_string())

keep = ["ts", "split", "IsLaundering", "patterns", "attempts", "FromBank", "FromAcct", "ToBank", "ToAcct",
        "hour", "dow", "log_amt_paid", "log_amt_recv", "same_bank", "same_acct", "cross_currency", "amt_round",
        "RecvCur", "PayCur", "Format"]
df[keep].to_parquet(D / "hi_small.parquet", index=False)

# per-pattern counts by split (for the report)
stats = {}
for p in sorted(pt.pattern.unique()):
    m = df.patterns.str.contains(p, regex=False)
    stats[p] = {"attempts": int(pt[pt.pattern == p].attempt.nunique()),
                **{f"txns_{s}": int((m & (df.split == s)).sum()) for s in ["train", "val", "test"]}}
json.dump({"n": n, "laundering": int(df.IsLaundering.sum()),
           "laundering_no_pattern": int(((df.IsLaundering == 1) & (df.patterns == "")).sum()),
           "patterns": stats}, open(Path(__file__).parent / "results" / "data_stats.json", "w"), indent=2)
print(pd.DataFrame(stats).T.to_string())
print(f"done in {time.time()-t0:.0f}s")
