"""Tree and MLP models: LightGBM on transaction features (C1), LightGBM + subgraph features (C2, model "lgbm_c2"),
and a simple MLP on transaction features.

Settings:
  id          - standard temporal split, all patterns in training
  lopo:<P>    - label-withheld LOPO: every transaction of pattern P removed from train and val;
                test set is the unchanged ID test set, so the ID vs LOPO gap for P is like-for-like.
Usage: python3 baselines.py [--models lgbm,mlp] [--settings id,lopo] [--seeds 0]
Every run is appended to results/runs.jsonl.
"""
import argparse, json, time, platform, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

R = Path(__file__).parent / "results"
PATTERNS = ["BIPARTITE", "CYCLE", "FAN-IN", "FAN-OUT", "GATHER-SCATTER", "RANDOM", "SCATTER-GATHER", "STACK"]
NUM = ["hour", "dow", "log_amt_paid", "log_amt_recv", "same_bank", "same_acct", "cross_currency", "amt_round"]
CAT = ["RecvCur", "PayCur", "Format"]

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="lgbm,mlp")
ap.add_argument("--settings", default="id,lopo")
ap.add_argument("--seeds", default="0")
args = ap.parse_args()

df = pd.read_parquet(Path(__file__).parent / "aml_data" / "hi_small.parquet")
y = df["IsLaundering"].values.astype(np.int8)
split = df["split"].values
pat = df["patterns"].values
is_p = {p: np.array([p in s for s in pat]) for p in PATTERNS}
GRAPH = []
if "lgbm_c2" in args.models:
    g = pd.read_parquet(Path(__file__).parent / "aml_data" / "graph_features.parquet")
    GRAPH = list(g.columns)
    df = pd.concat([df, g], axis=1)

def best_threshold(yv, sv):
    pr, rc, th = precision_recall_curve(yv, sv)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    i = int(np.nanargmax(f1[:-1]))
    return float(th[i]), float(f1[i])

# ---------------- models ----------------
def run_lgbm(tr, va, te, seed, extra=()):
    import lightgbm as lgb
    X = df[NUM + CAT + list(extra)]
    # v2: scale_pos_weight=10 made val PR-AUC peak at round 1 (degenerate runs); removed and regularized
    params = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=200,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  metric="average_precision", seed=seed, verbose=-1, num_threads=os.cpu_count())
    dtr = lgb.Dataset(X[tr], y[tr], categorical_feature=CAT)
    dva = lgb.Dataset(X[va], y[va], categorical_feature=CAT, reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    hp = {**params, "num_boost_round_max": 1500, "early_stopping": 150, "best_iteration": m.best_iteration,
          "features": NUM + CAT + list(extra)}
    imp = m.feature_importance("gain"); hp["gain_importance"] = dict(zip(X.columns, (imp / imp.sum()).round(4).tolist()))
    return m.predict(X[va], num_iteration=m.best_iteration), m.predict(X[te], num_iteration=m.best_iteration), hp

def run_mlp(tr, va, te, seed):
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cpu"  # MPS hung on this workload; small MLP is fast on CPU
    torch.set_num_threads(os.cpu_count())
    num = df[NUM].values.astype(np.float32)
    mu, sd = num[tr].mean(0), num[tr].std(0) + 1e-6
    oh = pd.get_dummies(df[CAT], dtype=np.float32).values
    X = np.hstack([(num - mu) / sd, oh]).astype(np.float32)
    hp = dict(hidden=[128, 64], dropout=0.2, lr=1e-3, weight_decay=1e-5, batch=4096, epochs_max=8,
              patience=3, pos_weight=20.0, optimizer="Adam", device=dev, input_dim=X.shape[1])
    net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(hp["pos_weight"], device=dev))
    Xtr, ytr = torch.from_numpy(X[tr]), torch.from_numpy(y[tr].astype(np.float32))
    def predict(idx):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(idx), 65536):
                out.append(torch.sigmoid(net(torch.from_numpy(X[idx[i:i+65536]]).to(dev))).cpu().numpy().ravel())
        return np.concatenate(out)
    va_idx, te_idx = np.where(va)[0], np.where(te)[0]
    best, best_state, bad = -1, None, 0
    for ep in range(hp["epochs_max"]):
        net.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), hp["batch"]):
            b = perm[i:i+hp["batch"]]
            opt.zero_grad(); loss = lossf(net(Xtr[b].to(dev)).squeeze(1), ytr[b].to(dev)); loss.backward(); opt.step()
        s = average_precision_score(y[va], predict(va_idx))
        print(f"  mlp epoch {ep+1} val PR-AUC {s:.4f}", flush=True)
        if s > best:
            best, bad = s, 0; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}; hp["best_epoch"] = ep + 1
        else:
            bad += 1
            if bad >= hp["patience"]: break
    net.load_state_dict(best_state)
    return predict(va_idx), predict(te_idx), hp

MODELS = {"lgbm": run_lgbm, "mlp": run_mlp, "lgbm_c2": lambda tr, va, te, seed: run_lgbm(tr, va, te, seed, GRAPH)}

# ---------------- experiment loop ----------------
settings = []
if "id" in args.settings: settings.append(("id", None))
if "lopo" in args.settings: settings += [(f"lopo:{p}", p) for p in PATTERNS]

for seed in map(int, args.seeds.split(",")):
    for mname in args.models.split(","):
        for sname, held in settings:
            t0 = time.time()
            drop = is_p[held] if held else np.zeros(len(df), bool)
            tr = (split == "train") & ~drop
            va = (split == "val") & ~drop
            te = split == "test"
            s_va, s_te, hp = MODELS[mname](tr, va, te, seed)
            thr, f1_va = best_threshold(y[va], s_va)
            yt, pred = y[te], (s_te >= thr)
            res = {"model": mname, "setting": sname, "held_out": held, "seed": seed, "threshold": thr,
                   "val_f1": f1_va, "test_f1": float(f1_score(yt, pred)),
                   "test_pr_auc": float(average_precision_score(yt, s_te)),
                   "test_precision": float(pred[yt == 1].sum() / max(pred.sum(), 1)),
                   "test_recall": float(pred[yt == 1].mean()),
                   "n_train": int(tr.sum()), "n_train_pos": int(y[tr].sum()), "pattern_recall": {}, "pattern_pr_auc": {}}
            legit_te = yt == 0
            for p in PATTERNS:
                mp = is_p[p][te]
                if mp.sum() == 0: continue
                res["pattern_recall"][p] = float(pred[mp].mean())
                sel = mp | legit_te
                res["pattern_pr_auc"][p] = float(average_precision_score(mp[sel].astype(int), s_te[sel]))
            res["hparams"] = hp; res["seconds"] = round(time.time() - t0, 1)
            res["machine"] = f"{platform.machine()} {platform.processor()} {platform.platform()}"
            with open(R / "runs.jsonl", "a") as f: f.write(json.dumps(res) + "\n")
            hr = f" heldout_recall={res['pattern_recall'].get(held, float('nan')):.3f}" if held else ""
            print(f"[{mname} {sname} s{seed}] F1={res['test_f1']:.3f} PR-AUC={res['test_pr_auc']:.3f}{hr} "
                  f"({res['seconds']}s)", flush=True)
