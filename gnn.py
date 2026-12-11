"""C3/C4: edge-classification GNN on the directed transaction graph (Multi-GNN style, simplified for CPU).

Accounts are nodes. Message passing runs over the directed account-pair graph: the parallel transactions
between two accounts are merged into one edge carrying their mean transaction features and log count
(1.02M pair edges instead of 5.08M transactions). Each layer runs GINE message passing along edges AND
along reversed edges (reverse message passing, Egressy et al. 2024) and sums them. Every individual
transaction is then classified from [h_src, h_dst, transaction embedding].
Full-batch and transductive: all transactions shape the graph; only training labels enter the loss.
  gnn_c3: transaction features = C1 features
  gnn_c4: C3 + normalized absolute time and time of day (temporal information)
Same settings, threshold rule, metrics and log format as baselines.py.
Usage: python3 gnn.py --models gnn_c3,gnn_c4 --settings id,lopo --seeds 0
"""
import argparse, json, time, platform, os
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch_geometric.nn import GINEConv
from torch_geometric.utils import scatter
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

R = Path(__file__).parent / "results"
PATTERNS = ["BIPARTITE", "CYCLE", "FAN-IN", "FAN-OUT", "GATHER-SCATTER", "RANDOM", "SCATTER-GATHER", "STACK"]
NUM = ["hour", "dow", "log_amt_paid", "log_amt_recv", "same_bank", "same_acct", "cross_currency", "amt_round"]
CAT = ["RecvCur", "PayCur", "Format"]

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="gnn_c3")
ap.add_argument("--settings", default="id")
ap.add_argument("--seeds", default="0")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--hidden", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-2)
ap.add_argument("--eval_every", type=int, default=10)
ap.add_argument("--patience", type=int, default=6, help="evaluations without improvement before stopping")
ap.add_argument("--log", default=str(R / "runs.jsonl"))
args = ap.parse_args()
torch.set_num_threads(os.cpu_count())

df = pd.read_parquet(Path(__file__).parent / "aml_data" / "hi_small.parquet")
y = df["IsLaundering"].values.astype(np.int8)
split = df["split"].values
is_p = {p: np.array([p in s for s in df["patterns"].values]) for p in PATTERNS}
src_key = df.FromBank + ":" + df.FromAcct; dst_key = df.ToBank + ":" + df.ToAcct
codes, uniq = pd.factorize(pd.concat([src_key, dst_key], ignore_index=True))
n_e, N = len(df), len(uniq)
src = codes[:n_e].astype(np.int64); dst = codes[n_e:].astype(np.int64)
pair_id, pairs = pd.factorize(pd.Series(src) * N + pd.Series(dst))
P = len(pairs)
pair_index = torch.from_numpy(np.stack([pairs.values // N, pairs.values % N]).astype(np.int64))
pair_rev = pair_index.flip(0)
pair_id_t = torch.from_numpy(pair_id.astype(np.int64))
src_t, dst_t = torch.from_numpy(src), torch.from_numpy(dst)

tr0 = split == "train"
num = df[NUM].values.astype(np.float32)
mu, sd = num[tr0].mean(0), num[tr0].std(0) + 1e-6
oh = pd.get_dummies(df[CAT], dtype=np.float32).values
E_C3 = np.hstack([(num - mu) / sd, oh]).astype(np.float32)
t = (df.ts - df.ts.min()).dt.total_seconds().values.astype(np.float32)
tod = (df.ts.dt.hour * 60 + df.ts.dt.minute).values.astype(np.float32) / 1440.0
E_C4 = np.hstack([E_C3, ((t - t.mean()) / t.std())[:, None], tod[:, None]]).astype(np.float32)
cnt = np.bincount(pair_id, minlength=P).astype(np.float32)

def pair_features(E):
    Et = torch.from_numpy(E)
    mean = scatter(Et, pair_id_t, dim=0, dim_size=P, reduce="mean")
    return torch.cat([mean, torch.from_numpy(np.log1p(cnt))[:, None]], 1)
print(f"graph: {N:,} accounts, {n_e:,} transactions, {P:,} account-pair edges", flush=True)

class EdgeGNN(nn.Module):
    def __init__(self, e_dim, h, layers=2, dropout=0.1):
        super().__init__()
        self.node0 = nn.Parameter(torch.zeros(1, h))
        self.penc = nn.Sequential(nn.Linear(e_dim + 1, h), nn.ReLU(), nn.Linear(h, h))
        self.tenc = nn.Sequential(nn.Linear(e_dim, h), nn.ReLU(), nn.Linear(h, h))
        mk = lambda: GINEConv(nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h)), edge_dim=h)
        self.fwd = nn.ModuleList([mk() for _ in range(layers)])
        self.rev = nn.ModuleList([mk() for _ in range(layers)])
        self.norm = nn.ModuleList([nn.BatchNorm1d(h) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, 1))
    def nodes(self, pf):
        e = self.penc(pf)
        x = self.node0.expand(N, -1)
        for f, r, bn in zip(self.fwd, self.rev, self.norm):
            x = x + self.drop(torch.relu(bn(f(x, pair_index, e) + r(x, pair_rev, e))))
        return x
    def classify(self, x, et, idx):
        return self.head(torch.cat([x[src_t[idx]], x[dst_t[idx]], self.tenc(et[idx])], 1)).squeeze(1)

def best_threshold(yv, sv):
    pr, rc, th = precision_recall_curve(yv, sv)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    i = int(np.nanargmax(f1[:-1])); return float(th[i]), float(f1[i])

def run(E, pf, tr, va, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    hp = dict(hidden=args.hidden, layers=2, dropout=0.1, lr=args.lr, weight_decay=1e-5, steps_max=args.steps,
              eval_every=args.eval_every, patience_evals=args.patience, pos_weight=10.0, optimizer="Adam",
              reverse_mp=True, message_graph="account pairs (mean features + log count)", full_batch=True,
              device="cpu", tx_feature_dim=E.shape[1])
    m = EdgeGNN(E.shape[1], args.hidden)
    opt = torch.optim.Adam(m.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    et = torch.from_numpy(E); yt = torch.from_numpy(y.astype(np.float32))
    tri = torch.from_numpy(np.where(tr)[0]); all_idx = torch.arange(n_e)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(hp["pos_weight"]))
    best, bad, hist, best_s, t0 = -1, 0, [], None, time.time()
    for step in range(1, hp["steps_max"] + 1):
        m.train(); opt.zero_grad()
        loss = lossf(m.classify(m.nodes(pf), et, tri), yt[tri]); loss.backward(); opt.step()
        if step % hp["eval_every"] and step < hp["steps_max"]: continue
        m.eval()
        with torch.no_grad():
            x = m.nodes(pf)
            s = torch.cat([torch.sigmoid(m.classify(x, et, all_idx[i:i + 1_000_000])) for i in range(0, n_e, 1_000_000)]).numpy()
        ap_va = average_precision_score(y[va], s[va])
        hist.append({"step": step, "loss": round(loss.item(), 5), "val_pr_auc": round(float(ap_va), 5), "sec": round(time.time() - t0, 1)})
        print(f"  step {step} loss {loss.item():.4f} val PR-AUC {ap_va:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if ap_va > best:
            best, bad, best_s = ap_va, 0, s; hp["best_step"] = step
        else:
            bad += 1
            if bad >= hp["patience_evals"]: break
    hp["history"] = hist
    return best_s, hp

settings = []
if "id" in args.settings: settings.append(("id", None))
if "lopo" in args.settings: settings += [(f"lopo:{p}", p) for p in PATTERNS]
for seed in map(int, args.seeds.split(",")):
    for mname in args.models.split(","):
        E = E_C3 if mname == "gnn_c3" else E_C4
        pf = pair_features(E)
        for sname, held in settings:
            t0 = time.time()
            drop = is_p[held] if held else np.zeros(n_e, bool)
            tr = (split == "train") & ~drop; va = (split == "val") & ~drop; te = split == "test"
            s, hp = run(E, pf, tr, va, seed)
            thr, f1_va = best_threshold(y[va], s[va])
            yt_, st = y[te], s[te]; pred = st >= thr
            res = {"model": mname, "setting": sname, "held_out": held, "seed": seed, "threshold": thr,
                   "val_f1": f1_va, "test_f1": float(f1_score(yt_, pred)), "test_pr_auc": float(average_precision_score(yt_, st)),
                   "test_precision": float(pred[yt_ == 1].sum() / max(pred.sum(), 1)), "test_recall": float(pred[yt_ == 1].mean()),
                   "n_train": int(tr.sum()), "n_train_pos": int(y[tr].sum()), "pattern_recall": {}, "pattern_pr_auc": {}}
            legit = yt_ == 0
            for p in PATTERNS:
                mp = is_p[p][te]
                if mp.sum() == 0: continue
                res["pattern_recall"][p] = float(pred[mp].mean())
                sel = mp | legit
                res["pattern_pr_auc"][p] = float(average_precision_score(mp[sel].astype(int), st[sel]))
            res["hparams"] = hp; res["seconds"] = round(time.time() - t0, 1)
            res["machine"] = f"{platform.machine()} {platform.processor()} {platform.platform()}"
            with open(args.log, "a") as f: f.write(json.dumps(res) + "\n")
            hr = f" heldout_recall={res['pattern_recall'].get(held, float('nan')):.3f}" if held else ""
            print(f"[{mname} {sname} s{seed}] F1={res['test_f1']:.3f} PR-AUC={res['test_pr_auc']:.3f}{hr} ({res['seconds']}s)", flush=True)
