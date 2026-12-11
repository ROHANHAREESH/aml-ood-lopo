"""Build the Phase 2 (Implementation & Baselines) report PDF from results/."""
import json, sys
from pathlib import Path
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping

HERE = Path(__file__).parent; R = HERE / "results"
OUT = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "reports" / "CS271_Phase2_Implementation_Baselines.pdf")
(HERE / "reports").mkdir(exist_ok=True)
# Fonts: macOS system Arial. On other systems point F at any folder holding these four TTF files.
F = "/System/Library/Fonts/Supplemental/"
for n, f in [("Arial", "Arial.ttf"), ("Arial-Bold", "Arial Bold.ttf"), ("Arial-Italic", "Arial Italic.ttf"), ("Arial-BoldItalic", "Arial Bold Italic.ttf")]:
    pdfmetrics.registerFont(TTFont(n, F + f))
addMapping("Arial", 0, 0, "Arial"); addMapping("Arial", 1, 0, "Arial-Bold"); addMapping("Arial", 0, 1, "Arial-Italic"); addMapping("Arial", 1, 1, "Arial-BoldItalic")

ACCENT, LIGHT = colors.HexColor("#E07B1F"), colors.HexColor("#FDF1E6")
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Arial", fontSize=10, leading=13.5, spaceAfter=5)
small = ParagraphStyle("s", parent=body, fontSize=8.8, leading=11.5, spaceAfter=0)
smallb = ParagraphStyle("sb", parent=small, fontName="Arial-Bold", textColor=colors.white)
h1 = ParagraphStyle("h1", parent=body, fontName="Arial-Bold", fontSize=13.5, leading=17, spaceBefore=10, spaceAfter=5, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=body, fontName="Arial-Bold", fontSize=10.8, leading=14, spaceBefore=6, spaceAfter=3, keepWithNext=1)
title = ParagraphStyle("t", parent=body, fontName="Arial-Bold", fontSize=16, leading=20, alignment=1, spaceAfter=4)
sub = ParagraphStyle("st", parent=body, fontSize=10, alignment=1, textColor=colors.HexColor("#444444"), spaceAfter=2)
cap = ParagraphStyle("cap", parent=body, fontSize=8.8, leading=11.5, textColor=colors.HexColor("#444444"))
bul = ParagraphStyle("bl", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=2.5)

S = []
P = lambda t, st=body: S.append(Paragraph(t, st))
def B(items):
    for t in items: S.append(Paragraph(t, bul, bulletText="•"))
def table(rows, widths, align_right_from=None):
    data = [[Paragraph(str(c), smallb if i == 0 else small) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D9C3AE")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("BACKGROUND", (0, 0), (-1, 0), ACCENT)]
    st += [("BACKGROUND", (0, i), (-1, i), LIGHT) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st)); S.append(t); S.append(Spacer(1, 4))

stats = json.load(open(R / "data_stats.json"))
A = pd.read_csv(R / "table_id_overall.csv", header=[0, 1], index_col=0)
Bt = pd.read_csv(R / "table_pattern_gap.csv")
runs = [json.loads(l) for l in open(R / "runs.jsonl")]
hp = {m: next(r["hparams"] for r in runs if r["model"] == m and r["setting"] == "id") for m in ["lgbm", "mlp"]}
bestit = [r["hparams"]["best_iteration"] for r in runs if r["model"] == "lgbm" and r["setting"] == "id"]
bestep = [r["hparams"]["best_epoch"] for r in runs if r["model"] == "mlp" and r["setting"] == "id"]
sg = lambda x: f"{x:+.1f}".replace("-", "−")
ms = lambda m, c: f"{A.loc[m, (c, 'mean')]:.3f} ± {A.loc[m, (c, 'std')]:.3f}"
gap = Bt.groupby("model")[["id_recall", "lopo_recall", "recall_gap", "prauc_gap"]].mean()

# ---------------- title ----------------
P("Phase 2: Implementation &amp; Baselines", title)
P("Out-of-Distribution Generalization in Anti-Money-Laundering Detection", sub)
P("Rohan Hareesh &nbsp;·&nbsp; CS271 Topics in Machine Learning, Fall 2026", sub)
S.append(Spacer(1, 6))

P("Summary", h1)
P(f"This phase implements the data pipeline, the leave-one-pattern-out (LOPO) protocol, and the two control-group "
  f"baselines planned in the blueprint: <b>LightGBM [2] on transaction-only features</b> (configuration C1) and a "
  f"<b>simple MLP</b> (PyTorch [3]) on the same features. Both were trained on the IBM AML HI-Small dataset under the standard "
  f"in-distribution (ID) temporal split and under all eight LOPO splits, with 3 seeds each (54 logged runs). "
  f"On the ID split, LightGBM reaches minority-class F1 {ms('lgbm','test_f1')} and the MLP {ms('mlp','test_f1')}; "
  f"both have PR-AUC ≈ 0.18. Withholding a pattern changes recall on that pattern by only "
  f"{gap.loc['lgbm','recall_gap']*100:+.1f} points on average for LightGBM and {sg(gap.loc['mlp','recall_gap']*100)} "
  f"points for the MLP, within seed-to-seed noise: transaction-only models detect a similar fraction of every pattern "
  f"whether or not they have seen it. "
  f"This sets the control for Phase 3: any OOD gap that appears once graph structure is added (C2–C4) can be "
  f"attributed to what those models learn about pattern structure.")

# ---------------- technical specification ----------------
P("1. Technical Specification", h1)
P("1.1 Hardware", h2)
table([["Component", "Specification"],
       ["Machine", "Apple Mac, Apple M5 system-on-chip (10 CPU cores: 4 performance + 6 efficiency)"],
       ["Memory", "16 GB unified memory"],
       ["OS", "macOS 26.5.2 (arm64)"],
       ["Accelerator", "None used. The Apple GPU (PyTorch MPS backend) hung on the MLP workload, so all training runs on CPU. "
                       "GPU time (SJSU HPC or Colab) is planned for the GNN models in Phase 3."],
       ["Runtime", f"LightGBM ≈ {A.loc['lgbm',('seconds','mean')]:.0f} s per run; MLP ≈ {A.loc['mlp',('seconds','mean')]:.0f} s per run; "
                   "data preparation ≈ 10 s; all 54 runs in under 30 minutes"]],
      [1.3, 5.6])
P("1.2 Software dependencies", h2)
table([["Package", "Version", "Use"],
       ["Python", "3.14.2", "Runtime"],
       ["pandas / pyarrow", "3.0.2 / 24.0.0", "CSV parsing, feature table, Parquet storage"],
       ["NumPy", "2.4.4", "Array operations"],
       ["scikit-learn", "1.8.0", "PR-AUC, F1, precision–recall curve / threshold selection"],
       ["LightGBM", "4.7.0", "Gradient-boosted tree baseline (C1)"],
       ["PyTorch", "2.11.0", "MLP baseline (CPU)"],
       ["matplotlib", "3.10.8", "Figures"],
       ["Planned (Phase 3)", "PyTorch Geometric, snapml", "Multi-GNN (C3/C4) and Graph Feature Preprocessor (C2)"]],
      [1.6, 1.7, 3.6])
P("Code: <font face='Courier'>cs271_aml/prepare.py</font> (parsing, features, split), "
  "<font face='Courier'>baselines.py</font> (training/evaluation, appends to <font face='Courier'>results/runs.jsonl</font>), "
  "<font face='Courier'>summarize.py</font> (tables, figure). Every run logs setting, seed, hyperparameters, metrics, "
  "runtime and machine, which will form the Phase 3 experiment log.", small)

P("1.3 Data and preprocessing", h2)
P(f"IBM AML <b>HI-Small</b> (Altman et al. [1]; Kaggle): <b>{stats['n']:,}</b> transactions, "
  f"<b>{stats['laundering']:,}</b> laundering (0.10%), of which <b>{stats['laundering_no_pattern']:,}</b> carry no pattern "
  f"label. The patterns file lists {sum(v['attempts'] for v in stats['patterns'].values())} laundering attempts; all "
  f"3,209 pattern lines were matched back to transactions by (timestamp, accounts, banks, amount, currency, format). "
  f"Transactions are sorted by time and split 60/20/20 into train (Sep 1–6), validation (Sep 6–8) and test (Sep 8–18). "
  f"The laundering rate rises over time (train 0.075%, validation 0.107%, test 0.177%), so test PR-AUC is not directly "
  f"comparable to validation PR-AUC.")
rows = [["Pattern", "Attempts", "Train txns", "Val txns", "Test txns"]]
for p, v in stats["patterns"].items():
    rows.append([p, v["attempts"], v["txns_train"], v["txns_val"], v["txns_test"]])
table(rows, [2.0, 1.1, 1.25, 1.25, 1.3])
P("<b>Features (transaction-only, identical for both baselines):</b> log amount paid, log amount received, hour, "
  "day of week, same-bank flag, self-transfer flag, cross-currency flag, round-amount flag, and categorical receiving "
  "currency, payment currency and payment format. No account identifiers or graph statistics are used; those are "
  "added in C2–C4.")

P("1.4 Experimental protocol", h2)
B(["<b>ID split:</b> train on all training transactions; all patterns present.",
   "<b>LOPO-<i>p</i> (label-withheld, as defined in the blueprint):</b> every transaction of pattern "
   "<i>p</i> is removed from training and validation; unlabeled laundering stays in training. The test set is the "
   "<i>unchanged</i> ID test set, so recall on <i>p</i> is compared like-for-like between ID and LOPO. The "
   "transductive/inductive distinction applies only once graph structure is used (C2–C4); these baselines see "
   "single transactions only.",
   "<b>Threshold:</b> chosen to maximize F1 on the validation set (which contains no <i>p</i> under LOPO), then frozen.",
   "<b>Metrics:</b> overall minority-class F1, precision, recall and PR-AUC on test; per-pattern recall at the frozen "
   "threshold and per-pattern PR-AUC (pattern-<i>p</i> transactions vs. all legitimate test transactions).",
   "<b>Seeds:</b> 0, 1, 2 for every model × setting (2 models × 9 settings × 3 seeds = 54 runs)."])

P("1.5 Hyperparameters", h2)
lg, ml = hp["lgbm"], hp["mlp"]
table([["Model", "Hyperparameters"],
       ["LightGBM (C1)", f"objective binary; learning rate {lg['learning_rate']}; num_leaves {lg['num_leaves']}; "
        f"min_child_samples {lg['min_child_samples']}; feature_fraction {lg['feature_fraction']}; bagging_fraction "
        f"{lg['bagging_fraction']} (every iteration); L2 {lg['lambda_l2']}; up to {lg['num_boost_round_max']} rounds with "
        f"early stopping (patience {lg['early_stopping']}) on validation PR-AUC; native categorical handling. "
        f"Best iteration on ID: {', '.join(map(str, bestit))}."],
       ["MLP", f"input {ml['input_dim']} (8 standardized numeric + one-hot categoricals) → 128 → 64 → 1, ReLU, dropout "
        f"{ml['dropout']}; Adam, lr {ml['lr']}, weight decay {ml['weight_decay']}; batch {ml['batch']}; BCE with "
        f"pos_weight {ml['pos_weight']:.0f}; up to {ml['epochs_max']} epochs, early stopping (patience {ml['patience']}) "
        f"on validation PR-AUC. Best epoch on ID: {', '.join(map(str, bestep))}."]],
      [1.3, 5.6])
P("These are fixed, hand-set values. The equal-budget Optuna search described in the blueprint is applied to all "
  "configurations in Phase 3.", small)

# ---------------- results ----------------
P("2. Baseline Results", h1)
P("2.1 In-distribution performance (test set, mean ± sd over 3 seeds)", h2)
table([["Model", "F1 (laundering)", "PR-AUC", "Precision", "Recall", "Time / run"],
       ["LightGBM (C1)", ms("lgbm", "test_f1"), ms("lgbm", "test_pr_auc"), ms("lgbm", "test_precision"), ms("lgbm", "test_recall"), f"{A.loc['lgbm',('seconds','mean')]:.0f} s"],
       ["MLP", ms("mlp", "test_f1"), ms("mlp", "test_pr_auc"), ms("mlp", "test_precision"), ms("mlp", "test_recall"), f"{A.loc['mlp',('seconds','mean')]:.0f} s"]],
      [1.3, 1.2, 1.2, 1.1, 1.1, 1.0])
P("Both models rank laundering similarly (PR-AUC ≈ 0.18 against a 0.18% test base rate, about 100× random). LightGBM "
  "trades recall for precision at its chosen threshold and is far more stable across seeds; the MLP's threshold and "
  "recall vary more.")

P("2.2 Per-pattern recall: pattern seen (ID) vs. held out (LOPO)", h2)
rows = [["Pattern", "LGBM ID", "LGBM LOPO", "LGBM gap", "MLP ID", "MLP LOPO", "MLP gap"]]
for p in stats["patterns"]:
    l = Bt[(Bt.model == "lgbm") & (Bt.pattern == p)].iloc[0]; m = Bt[(Bt.model == "mlp") & (Bt.pattern == p)].iloc[0]
    rows.append([p, f"{l.id_recall:.3f}", f"{l.lopo_recall:.3f}", f"{l.recall_gap:+.3f}".replace("-", "−"),
                 f"{m.id_recall:.3f}", f"{m.lopo_recall:.3f}", f"{m.recall_gap:+.3f}".replace("-", "−")])
rows.append(["<b>Mean</b>", f"{gap.loc['lgbm','id_recall']:.3f}", f"{gap.loc['lgbm','lopo_recall']:.3f}", f"<b>{gap.loc['lgbm','recall_gap']:+.3f}</b>",
             f"{gap.loc['mlp','id_recall']:.3f}", f"{gap.loc['mlp','lopo_recall']:.3f}", f"<b>{gap.loc['mlp','recall_gap']:+.3f}</b>".replace("-", "−")])
table(rows, [1.6, 0.85, 0.9, 0.85, 0.85, 0.9, 0.85])
P("Gap = ID recall − LOPO recall on the same test transactions (positive = performance lost when the pattern is unseen). "
  "Means over 3 seeds; per-pattern standard deviations are up to 0.06 for LightGBM and up to 0.15 for the MLP.", cap)
S.append(KeepTogether([Image(str(R / "fig_pattern_recall.png"), width=6.9 * inch, height=6.9 * inch * 680 / 2080),
                       Paragraph("Figure 1. Recall on each pattern's test transactions when the pattern is in training "
                                 "(orange) vs. withheld (grey). Error bars: ±1 sd over 3 seeds.", cap)]))

P("2.3 Observations", h2)
B([f"<b>Transaction-only baselines show almost no OOD gap.</b> Mean recall gap is {gap.loc['lgbm','recall_gap']*100:+.1f} "
   f"points (LightGBM) and {sg(gap.loc['mlp','recall_gap']*100)} points (MLP); per-pattern PR-AUC gaps are within ±0.02. "
   "Averaged over patterns, the gap for a single seed ranges from −0.1 to +4.8 points for LightGBM and from −8.0 to "
   "+10.8 for the MLP, so neither mean is distinguishable from zero. Without access to the transaction graph these "
   "models cannot represent a pattern's shape; they most likely rely on cues shared by all patterns (payment format, "
   "currency, amount), which Phase 3 will check with SHAP. They have little pattern-specific knowledge to lose.",
   "<b>Patterns to watch:</b> SCATTER-GATHER, STACK and FAN-OUT have the largest LightGBM drops (3.6–5.2 points), and "
   "STACK and FAN-OUT the largest MLP drops (10.0 and 6.9 points). With 3 seeds these drops are within one to two "
   "standard deviations, so they are leads to re-test with more seeds and bootstrap CIs, not findings.",
   "<b>Absolute detection is low</b> (F1 0.22–0.26). This matches the motivation for graph features in prior work, "
   "and makes these models an appropriate control rather than a competitive detector.",
   "<b>Implication for the research question:</b> the interesting comparison is whether C2–C4 gain ID performance by "
   "learning pattern structure (hypothesis H3) and give that gain back under LOPO. The flat C1 gap is the reference "
   "line for that comparison."])

P("2.4 Issues found and fixed", h2)
B(["<b>Degenerate LightGBM runs.</b> The first configuration (scale_pos_weight = 10) made validation PR-AUC peak at "
   "boosting round 1 for 2 of 3 seeds, so early stopping returned near-constant models (F1 0.13). Removing the class "
   "weight and adding regularization gave stable best iterations of 220–260 and F1 0.26. The discarded runs are kept in "
   "<font face='Courier'>runs_lgbm_v1_discarded.jsonl</font>.",
   "<b>MPS hang.</b> PyTorch's Apple-GPU backend stalled at 0% utilization on the MLP; CPU training takes about 20 s per run.",
   "<b>Split check:</b> LOPO training and validation data contain no held-out pattern transactions; this holds by "
   "construction, since every transaction listed under pattern <i>p</i> is dropped before training."])

P("3. Next Steps (Phase 3, due Dec 13)", h1)
P("<b>Change from the blueprint roadmap:</b> the roadmap also scheduled C2 and Multi-GNN (C3) in-distribution runs, "
  "checked against published numbers, for this phase. Those move to Phase 3 so that the full LOPO pipeline, logging and "
  "a stable C1 control were finished first.")
B(["C2: add Graph Feature Preprocessor subgraph features (fan-in/out, cycles, scatter-gather) to LightGBM.",
   "C3/C4: Multi-GNN with and without temporal features, on GPU; rerun ID + 8 LOPO splits × 3 seeds.",
   "Equal-budget hyperparameter search for all configurations; bootstrap CIs over attempts; strict and inductive "
   "sensitivity runs; feature-group ablation and pattern-similarity analysis."])

P("References", h1)
refst = ParagraphStyle("ref", parent=body, fontSize=9, leading=11.8, leftIndent=22, firstLineIndent=-22, spaceAfter=3)
for i, r in enumerate([
    "E. Altman, J. Blanuša, L. von Niederhäusern, B. Egressy, A. Anghel, and K. Atasu. Realistic Synthetic Financial "
    "Transactions for Anti-Money Laundering Models. <i>NeurIPS Datasets and Benchmarks Track</i>, 2023.",
    "G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu. LightGBM: A Highly Efficient Gradient "
    "Boosting Decision Tree. <i>NeurIPS</i>, 2017.",
    "A. Paszke et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. <i>NeurIPS</i>, 2019."], 1):
    P(f"[{i}]&nbsp;&nbsp;{r}", refst)

def footer(c, d):
    c.saveState(); c.setFont("Arial", 8); c.setFillColor(colors.HexColor("#777777"))
    c.drawString(0.8 * inch, 0.5 * inch, "CS271 · Phase 2: Implementation & Baselines · Rohan Hareesh")
    c.drawRightString(7.7 * inch, 0.5 * inch, f"Page {d.page}"); c.restoreState()

SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch, topMargin=0.7 * inch,
                  bottomMargin=0.75 * inch, title="CS271 Phase 2: Implementation & Baselines",
                  author="Rohan Hareesh").build(S, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
