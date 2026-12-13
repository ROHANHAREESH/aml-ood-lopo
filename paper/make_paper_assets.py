"""Generate every number, table and figure used by paper/main.tex from results/runs.jsonl.
Outputs: paper/generated/{numbers.tex, tab_overall.tex, tab_patterns.tex, tab_data.tex}
         paper/figs/{fig_gap.pdf, fig_importance.pdf, fig_gnn_curves.pdf, fig_pipeline.pdf}"""
import json, shutil
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent; R = ROOT / "results"
G = Path(__file__).parent / "generated"; FG = Path(__file__).parent / "figs"
G.mkdir(exist_ok=True); FG.mkdir(exist_ok=True)
PAT = ["BIPARTITE", "CYCLE", "FAN-IN", "FAN-OUT", "GATHER-SCATTER", "RANDOM", "SCATTER-GATHER", "STACK"]
PN = {"BIPARTITE": "Bipartite", "CYCLE": "Cycle", "FAN-IN": "Fan-in", "FAN-OUT": "Fan-out",
      "GATHER-SCATTER": "Gather-scatter", "RANDOM": "Random", "SCATTER-GATHER": "Scatter-gather", "STACK": "Stack"}
ORDER = ["mlp", "lgbm", "lgbm_c2", "gnn_c3", "gnn_c4"]
MN = {"mlp": "MLP", "lgbm": "C1 GBT", "lgbm_c2": "C2 GBT+graph", "gnn_c3": "C3 GNN", "gnn_c4": "C4 GNN+time"}
MKEY = {"mlp": "Mlp", "lgbm": "Cone", "lgbm_c2": "Ctwo", "gnn_c3": "Cthree", "gnn_c4": "Cfour"}
COL = {"mlp": "#B0B0B0", "lgbm": "#7A7A7A", "lgbm_c2": "#E07B1F", "gnn_c3": "#2F6B9A", "gnn_c4": "#7FB3D5"}

runs = {}
for l in open(R / "runs.jsonl"):
    r = json.loads(l); runs[(r["model"], r["setting"], r["seed"])] = r
runs = list(runs.values())
models = [m for m in ORDER if any(r["model"] == m for r in runs)]
sel = lambda m, s: [r for r in runs if r["model"] == m and r["setting"] == s]

macros = []
def mac(name, val): macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")
f3 = lambda x: f"{x:.3f}"
pm = lambda a: f"{np.mean(a):.3f}" + (f" $\\pm$ {np.std(a, ddof=1):.3f}" if len(a) > 1 else "")
def sgn(x, d=1):
    v = round(float(x), d) + 0.0  # +0.0 turns -0.0 into 0.0
    return f"+{v:.{d}f}" if v > 0 else (f"{0:.{d}f}" if v == 0 else f"$-${-v:.{d}f}")

# ---------- overall ID table ----------
rows = []
for m in models:
    r = sel(m, "id")
    f1 = [x["test_f1"] for x in r]; pa = [x["test_pr_auc"] for x in r]
    pr = [x["test_precision"] for x in r]; rc = [x["test_recall"] for x in r]
    rows.append(f"{MN[m]} & {pm(f1)} & {pm(pa)} & {np.mean(pr):.3f} & {np.mean(rc):.3f} \\\\")
    k = MKEY[m]
    mac(f"{k}F", f"{np.mean(f1):.3f}"); mac(f"{k}Fsd", f"{np.std(f1, ddof=1):.3f}" if len(f1) > 1 else "--")
    mac(f"{k}PR", f"{np.mean(pa):.3f}"); mac(f"{k}Seeds", str(len(r)))
    mac(f"{k}Sec", f"{np.mean([x['seconds'] for x in r]):.0f}")
    mac(f"{k}Fmin", f"{min(f1):.3f}"); mac(f"{k}Fmax", f"{max(f1):.3f}")
    lo_all = [x for x in runs if x["model"] == m and x["setting"].startswith("lopo:")]
    if lo_all: mac(f"{k}LopoF", f"{np.mean([x['test_f1'] for x in lo_all]):.3f}")
    if m.startswith("gnn"):
        allm = [x for x in runs if x["model"] == m]
        cap = sum(max(x["hparams"]["history"], key=lambda e: e["val_pr_auc"])["step"] >= 380 for x in allm)
        mac(f"{k}CapHit", str(cap)); mac(f"{k}Nruns", str(len(allm)))
(G / "tab_overall.tex").write_text(
    "\\begin{table}[t]\\centering\\caption{In-distribution test performance (mean $\\pm$ sd over 3 seeds).}\\label{tab:overall}\n"
    "\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{lcccc}\\toprule\n"
    "Model & F1 & PR-AUC & Prec. & Rec. \\\\\\midrule\n" + "\n".join(rows) +
    "\n\\bottomrule\\end{tabular}\\end{table}\n")

# ---------- per-pattern gap table ----------
gap_rows, gapd = [], {}
for m in models:
    idr = sel(m, "id")
    for p in PAT:
        lo = sel(m, f"lopo:{p}")
        if not idr or not lo: continue
        seeds = sorted({x["seed"] for x in lo})
        ir = np.mean([x["pattern_recall"][p] for x in idr]); lr = np.mean([x["pattern_recall"][p] for x in lo])
        ia = np.mean([x["pattern_pr_auc"][p] for x in idr]); la = np.mean([x["pattern_pr_auc"][p] for x in lo])
        # paired-by-seed recall gaps where both exist
        idv = [x["pattern_recall"][p] for x in idr]; lov = [x["pattern_recall"][p] for x in lo]
        ida = [x["pattern_pr_auc"][p] for x in idr]; loa = [x["pattern_pr_auc"][p] for x in lo]
        # standard error of the ID-LOPO difference (needs >=2 seeds on both sides)
        se = np.sqrt(np.var(idv, ddof=1) / len(idv) + np.var(lov, ddof=1) / len(lov)) if min(len(idv), len(lov)) > 1 else np.nan
        sea = np.sqrt(np.var(ida, ddof=1) / len(ida) + np.var(loa, ddof=1) / len(loa)) if min(len(ida), len(loa)) > 1 else np.nan
        gapd[(m, p)] = dict(id_r=ir, lo_r=lr, gap=ir - lr, id_a=ia, lo_a=la, gap_a=ia - la,
                            sd=se, se_a=sea, n=len(lo))
gm_all = [m for m in models if any((m, p) in gapd for p in PAT)]
gm = [m for m in gm_all if m != "mlp"]  # table omits MLP (reported in text and figure)
hdr = " & ".join([f"\\multicolumn{{3}}{{c}}{{{MN[m]}}}" for m in gm])
cm = " ".join([f"\\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(gm))])
sub = " & ".join(["ID & LOPO & $\\Delta$"] * len(gm))
body = []
for p in PAT:
    cells = []
    for m in gm:
        d = gapd.get((m, p))
        cells += [f3(d["id_r"]), f3(d["lo_r"]), sgn(100 * d["gap"])] if d else ["--"] * 3
    body.append(PN[p] + " & " + " & ".join(cells) + " \\\\")
means = []
for m in gm_all:
    ds = [gapd[(m, p)] for p in PAT if (m, p) in gapd]
    if m in gm: means += [f3(np.mean([d["id_r"] for d in ds])), f3(np.mean([d["lo_r"] for d in ds])),
              "\\textbf{" + sgn(100 * np.mean([d["gap"] for d in ds])) + "}"]
    k = MKEY[m]
    mac(f"{k}GapR", sgn(100 * np.mean([d["gap"] for d in ds])))
    mac(f"{k}GapA", sgn(np.mean([d["gap_a"] for d in ds]), 3))
    mac(f"{k}IdR", f3(np.mean([d["id_r"] for d in ds]))); mac(f"{k}LoR", f3(np.mean([d["lo_r"] for d in ds])))
    mac(f"{k}NposA", str(sum(d["gap_a"] > 0 for d in ds)))
    best = max(ds, key=lambda d: d["gap"]); bp = [p for p in PAT if gapd.get((m, p)) is best][0]
    mac(f"{k}MaxGapP", PN[bp]); mac(f"{k}MaxGap", sgn(100 * best["gap"]))
    mac(f"{k}LopoSeeds", str(min(d["n"] for d in ds)))
    if all(np.isfinite(d["sd"]) for d in ds):
        mac(f"{k}Nclear", str(sum(d["gap"] > 2 * d["sd"] for d in ds)))
        mac(f"{k}NclearA", str(sum(d["gap_a"] > 2 * d["se_a"] for d in ds)))
        mac(f"{k}NnegA", str(sum(d["gap_a"] < 0 for d in ds)))
        mac(f"{k}SEmin", f"{100 * min(d['sd'] for d in ds):.0f}"); mac(f"{k}SEmax", f"{100 * max(d['sd'] for d in ds):.0f}")
body.append("\\midrule Mean & " + " & ".join(means) + " \\\\")
(G / "tab_patterns.tex").write_text(
    "\\begin{table*}[t]\\centering\\caption{Recall on each pattern's test transactions when the pattern is in training (ID) "
    "and when it is withheld (LOPO). $\\Delta$ = ID $-$ LOPO in recall points (positive = lost when unseen). All values are means over 3 seeds, except C4 LOPO (1 seed).}"
    "\\label{tab:patterns}\n\\setlength{\\tabcolsep}{3pt}\\small\\begin{tabular}{l" + "ccc" * len(gm) + "}\\toprule\n"
    f"& {hdr} \\\\ {cm}\nPattern & {sub} \\\\\\midrule\n" + "\n".join(body) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")

# ---------- data table ----------
st = json.load(open(R / "data_stats.json"))
drows = [f"{PN[p]} & {v['attempts']} & {v['txns_train']} & {v['txns_val']} & {v['txns_test']} \\\\" for p, v in st["patterns"].items()]
(G / "tab_data.tex").write_text(
    "\\begin{table}[t]\\centering\\caption{Laundering attempts and pattern transactions per split (HI-Small).}\\label{tab:data}\n"
    "\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{lcccc}\\toprule Pattern & Attempts & Train & Val & Test \\\\\\midrule\n"
    + "\n".join(drows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
mac("Ntx", f"{st['n']:,}".replace(",", "{,}")); mac("Nlaund", f"{st['laundering']:,}".replace(",", "{,}"))
mac("Nnopat", f"{st['laundering_no_pattern']:,}".replace(",", "{,}"))
mac("Nruns", str(len(runs)))
(G / "numbers.tex").write_text("% generated by make_paper_assets.py -- do not edit\n" + "\n".join(macros) + "\n")

# ---------- figure: recall gap and PR-AUC gap per pattern ----------
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.4), sharey=False)
w = 0.8 / max(len(gm_all), 1); x = np.arange(len(PAT))
for i, m in enumerate(gm_all):
    for ax, key, scale in ((axes[0], "gap", 100), (axes[1], "gap_a", 1)):
        vals = [scale * gapd[(m, p)][key] if (m, p) in gapd else np.nan for p in PAT]
        err = [100 * gapd[(m, p)]["sd"] if key == "gap" and (m, p) in gapd else 0 for p in PAT]
        ax.bar(x + (i - (len(gm_all) - 1) / 2) * w, vals, w, color=COL[m], label=MN[m],
               yerr=np.nan_to_num(err) if key == "gap" else None, capsize=1.2, error_kw={"lw": 0.6})
for ax, t in zip(axes, ["Recall gap (points)", "PR-AUC gap"]):
    ax.axhline(0, color="k", lw=0.6); ax.set_title(t, fontsize=8.5); ax.set_xticks(x)
    ax.set_xticklabels([PN[p] for p in PAT], rotation=40, ha="right", fontsize=7); ax.grid(axis="y", alpha=0.3)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, fontsize=7, frameon=False)
plt.tight_layout(rect=(0, 0, 1, 0.9)); plt.savefig(FG / "fig_gap.pdf"); plt.close()

# ---------- figure: C2 gain importance (ID runs) ----------
imp = [r["hparams"].get("gain_importance") for r in sel("lgbm_c2", "id") if r["hparams"].get("gain_importance")]
if imp:
    s = pd.DataFrame(imp).mean().sort_values(ascending=True).tail(12)
    graph_cols = set(pd.read_parquet(ROOT / "aml_data" / "graph_features.parquet").columns) if (ROOT / "aml_data" / "graph_features.parquet").exists() else set()
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.barh(s.index, s.values, color=["#E07B1F" if c in graph_cols else "#7A7A7A" for c in s.index])
    ax.set_xlabel("Share of total gain (C2, ID)"); ax.tick_params(axis="y", labelsize=6.5); ax.grid(axis="x", alpha=0.3)
    plt.tight_layout(); plt.savefig(FG / "fig_importance.pdf"); plt.close()
    tot = pd.DataFrame(imp).mean()
    mac_extra = f"\\newcommand{{\\CtwoGraphGain}}{{{100 * tot[[c for c in tot.index if c in graph_cols]].sum():.0f}}}"
    with open(G / "numbers.tex", "a") as f: f.write(mac_extra + "\n")

# ---------- figure: GNN validation curves ----------
curves = [r for r in runs if r["model"] in ("gnn_c3", "gnn_c4") and r["setting"] == "id"]
if curves:
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for r in curves:
        h = r["hparams"]["history"]
        ax.plot([e["step"] for e in h], [e["val_pr_auc"] for e in h], color=COL[r["model"]], lw=1,
                alpha=0.9 if r["seed"] == 0 else 0.5, label=f"{MN[r['model']]} (seed {r['seed']})")
    ax.set_xlabel("Full-graph training step"); ax.set_ylabel("Validation PR-AUC"); ax.grid(alpha=0.3)
    ax.legend(fontsize=5.5, frameon=False); plt.tight_layout(); plt.savefig(FG / "fig_gnn_curves.pdf"); plt.close()

shutil.copy(R / "fig_pipeline.pdf", FG / "fig_pipeline.pdf")
print("models:", models); print((G / "numbers.tex").read_text())
