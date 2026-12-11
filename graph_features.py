"""C2: handcrafted subgraph features for every transaction (edge u -> v).

Computed on the full transaction graph (all periods). Only labels are hidden from training, never edges:
this is the transductive setting defined in the blueprint. Output: aml_data/graph_features.parquet,
row-aligned with aml_data/hi_small.parquet.

Features
  src_out_deg, src_in_deg, dst_out_deg, dst_in_deg   distinct counterparties over the whole period
  src_out_cnt, dst_in_cnt                            number of transactions
  src_day_out_deg, src_day_in_deg,                   distinct counterparties on the same calendar day
  dst_day_out_deg, dst_day_in_deg                    (fan-out / fan-in / gather-scatter shapes)
  recip                                              v -> u edge exists (2-cycle)
  cyc3                                               # of w with v -> w -> u (3-cycles through this edge)
  paths2                                             # of w with u -> w -> v (scatter-gather / bipartite shapes)
  src_banks_out, dst_banks_in                        distinct counterparty banks
"""
import time
from pathlib import Path
import numpy as np, pandas as pd
import scipy.sparse as sp

D = Path(__file__).parent / "aml_data"
t0 = time.time()
df = pd.read_parquet(D / "hi_small.parquet", columns=["ts", "FromBank", "FromAcct", "ToBank", "ToAcct"])
src_key = df.FromBank + ":" + df.FromAcct
dst_key = df.ToBank + ":" + df.ToAcct
codes, uniq = pd.factorize(pd.concat([src_key, dst_key], ignore_index=True))
n_e = len(df); N = len(uniq)
u = codes[:n_e].astype(np.int64); v = codes[n_e:].astype(np.int64)
print(f"{n_e:,} edges, {N:,} accounts ({time.time()-t0:.0f}s)")

out = pd.DataFrame(index=df.index)

# ---- whole-period degrees ----
pairs = pd.DataFrame({"u": u, "v": v})
up = pairs.drop_duplicates()
out_deg = np.bincount(up.u, minlength=N); in_deg = np.bincount(up.v, minlength=N)
out_cnt = np.bincount(u, minlength=N); in_cnt = np.bincount(v, minlength=N)
out["src_out_deg"] = out_deg[u]; out["src_in_deg"] = in_deg[u]
out["dst_out_deg"] = out_deg[v]; out["dst_in_deg"] = in_deg[v]
out["src_out_cnt"] = out_cnt[u]; out["dst_in_cnt"] = in_cnt[v]

# ---- same-day degrees ----
day = df.ts.dt.floor("D").values.astype("datetime64[D]").astype(np.int64)
dd = pd.DataFrame({"u": u, "v": v, "d": day}).drop_duplicates()
od = dd.groupby(["u", "d"]).size(); idg = dd.groupby(["v", "d"]).size()
od.index.names = ["acct", "d"]; idg.index.names = ["acct", "d"]
def lookup(s, acct):
    return s.reindex(pd.MultiIndex.from_arrays([acct, day], names=["acct", "d"])).fillna(0).values.astype(np.int32)
out["src_day_out_deg"] = lookup(od, u); out["src_day_in_deg"] = lookup(idg, u)
out["dst_day_out_deg"] = lookup(od, v); out["dst_day_in_deg"] = lookup(idg, v)
print(f"degrees done ({time.time()-t0:.0f}s)")

# ---- counterparty banks ----
fb = pd.factorize(df.FromBank)[0]; tb = pd.factorize(df.ToBank)[0]
out["src_banks_out"] = pd.DataFrame({"u": u, "b": tb}).drop_duplicates().groupby("u").size().reindex(range(N)).fillna(0).values[u]
out["dst_banks_in"] = pd.DataFrame({"v": v, "b": fb}).drop_duplicates().groupby("v").size().reindex(range(N)).fillna(0).values[v]

# ---- reciprocity, 3-cycles, 2-hop paths (binary adjacency, self-loops removed) ----
nl = up[up.u != up.v]
A = sp.csr_matrix((np.ones(len(nl), np.float32), (nl.u.values, nl.v.values)), shape=(N, N))
AT = A.T.tocsr()
out["recip"] = np.asarray(A[v, u]).ravel().astype(np.int8)
def rowdot(M1, idx1, M2, idx2, chunk=250_000):
    res = np.zeros(len(idx1), np.float32)
    for i in range(0, len(idx1), chunk):
        res[i:i+chunk] = np.asarray(M1[idx1[i:i+chunk]].multiply(M2[idx2[i:i+chunk]]).sum(1)).ravel()
    return res
# cyc3(u->v) = sum_w A[v,w] A[w,u] = <row v of A, row u of A^T>
out["cyc3"] = rowdot(A, v, AT, u)
print(f"cycles done ({time.time()-t0:.0f}s)")
# paths2(u->v) = sum_w A[u,w] A[w,v] = <row u of A, row v of A^T>
out["paths2"] = rowdot(A, u, AT, v)
selfloop = u == v
out.loc[selfloop, ["cyc3", "paths2", "recip"]] = 0

out = out.astype(np.float32)
out.to_parquet(D / "graph_features.parquet", index=False)
print(out.describe().T[["mean", "50%", "max"]].round(2).to_string())
print(f"done in {time.time()-t0:.0f}s")
