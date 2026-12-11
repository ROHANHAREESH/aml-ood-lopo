"""Aggregate results/runs.jsonl into tables (CSV) and figures for the Phase 2 report."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).parent / "results"
runs = [json.loads(l) for l in open(R / "runs.jsonl")]
PAT = ["BIPARTITE", "CYCLE", "FAN-IN", "FAN-OUT", "GATHER-SCATTER", "RANDOM", "SCATTER-GATHER", "STACK"]

# keep the latest run per (model, setting, seed)
dedup = {}
for r in runs: dedup[(r["model"], r["setting"], r["seed"])] = r
runs = list(dedup.values())

# Table A: ID overall metrics, mean ± sd over seeds
idr = pd.DataFrame([{k: r[k] for k in ["model", "seed", "test_f1", "test_pr_auc", "test_precision", "test_recall", "seconds"]}
                    for r in runs if r["setting"] == "id"])
A = idr.groupby("model").agg(["mean", "std"]).drop(columns="seed")
A.to_csv(R / "table_id_overall.csv"); print(A.round(3))

# Table B: per-pattern recall/PR-AUC, ID vs LOPO (held-out), mean over seeds
rows = []
for m in sorted({r["model"] for r in runs}):
    for p in PAT:
        idv = [r for r in runs if r["model"] == m and r["setting"] == "id"]
        lov = [r for r in runs if r["model"] == m and r["setting"] == f"lopo:{p}"]
        if not idv or not lov: continue
        ir = np.array([r["pattern_recall"][p] for r in idv]); lr = np.array([r["pattern_recall"][p] for r in lov])
        ia = np.array([r["pattern_pr_auc"][p] for r in idv]); la = np.array([r["pattern_pr_auc"][p] for r in lov])
        rows.append(dict(model=m, pattern=p, id_recall=ir.mean(), id_recall_sd=ir.std(ddof=1) if len(ir) > 1 else 0,
                         lopo_recall=lr.mean(), lopo_recall_sd=lr.std(ddof=1) if len(lr) > 1 else 0,
                         recall_gap=ir.mean() - lr.mean(), id_prauc=ia.mean(), lopo_prauc=la.mean(),
                         prauc_gap=ia.mean() - la.mean(), seeds=len(lov)))
B = pd.DataFrame(rows); B.to_csv(R / "table_pattern_gap.csv", index=False)
print(B.round(3).to_string())

# Figure: ID vs LOPO recall per pattern, one panel per model
ORDER = ["mlp", "lgbm", "lgbm_c2", "gnn_c3", "gnn_c4"]
NAMES = {"lgbm": "LightGBM, transaction features (C1)", "mlp": "MLP, transaction features",
         "lgbm_c2": "LightGBM + subgraph features (C2)", "gnn_c3": "GNN (C3)", "gnn_c4": "GNN + temporal (C4)"}
models = [m for m in ORDER if m in set(B.model)]
ncol = 2; nrow = (len(models) + 1) // 2
fig, axes = plt.subplots(nrow, ncol, figsize=(10.4, 3.2 * nrow), sharey=True, squeeze=False)
axes = axes.ravel()
for ax in axes[len(models):]: ax.axis("off")
x = np.arange(len(PAT)); w = 0.38
for ax, m in zip(axes, models):
    b = B[B.model == m].set_index("pattern").loc[PAT]
    ax.bar(x - w/2, b.id_recall, w, yerr=b.id_recall_sd, label="ID (pattern seen)", color="#E07B1F", capsize=2)
    ax.bar(x + w/2, b.lopo_recall, w, yerr=b.lopo_recall_sd, label="LOPO (pattern held out)", color="#7A7A7A", capsize=2)
    ax.set_title(NAMES.get(m, m), fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([p.replace("-", "-\n") for p in PAT], fontsize=7)
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
for i in range(0, len(models), ncol): axes[i].set_ylabel("Recall on pattern (test)")
axes[0].legend(fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig(R / "fig_pattern_recall.png", dpi=200)
print("saved figures")
