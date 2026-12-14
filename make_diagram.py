"""Summary diagram of the research pipeline -> results/fig_pipeline.png (+ .pdf)."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

R = Path(__file__).parent / "results"
ORANGE, LIGHT, GREY, INK = "#E07B1F", "#FDF1E6", "#F2F2F2", "#222222"
fig, ax = plt.subplots(figsize=(13, 4.7)); ax.set_xlim(0, 13); ax.set_ylim(0, 4.7); ax.axis("off")

def box(x, y, w, h, title, lines, fc=LIGHT, ec=ORANGE, tsize=9.5, lsize=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 0.17, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=INK)
    ax.text(x + 0.1, y + h - 0.48, "\n".join(lines), ha="left", va="top", fontsize=lsize, color=INK, linespacing=1.35)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, lw=1.3, color=INK))

def stage(x, label):
    ax.text(x, 4.55, label, ha="center", va="center", fontsize=10.5, fontweight="bold", color=ORANGE)

stage(1.3, "1  Data"); stage(3.95, "2  Splits"); stage(6.75, "3  Models"); stage(9.45, "4  Training"); stage(11.85, "5  Evaluation")

box(0.15, 2.75, 2.3, 1.55, "IBM AML HI-Small", ["5.08M transactions", "515K accounts", "5,177 laundering (0.10%)", "1,968 without pattern label"])
box(0.15, 0.1, 2.3, 2.3, "Pattern labels", ["Patterns file: 370 attempts,", "8 typologies (fan-in/out,", "cycle, stack, bipartite,", "scatter-gather, gather-", "scatter, random)", "matched to transactions"])
arrow(1.3, 2.75, 1.3, 2.4)

box(2.75, 2.75, 2.4, 1.55, "Temporal split", ["sorted by time, 60/20/20", "train  Sep 1–6", "val    Sep 6–8", "test   Sep 8–18"])
box(2.75, 0.1, 2.4, 2.3, "ID  vs.  LOPO-p (×8)", ["ID: all patterns in training", "LOPO-p: transactions of", "pattern p removed from", "train + val labels;", "test set unchanged;", "edges stay visible", "(transductive)"], fc=GREY, ec=INK)
arrow(2.45, 3.5, 2.75, 3.5); arrow(2.45, 1.25, 2.75, 1.25); arrow(3.95, 2.75, 3.95, 2.4)

box(5.45, 3.35, 2.6, 0.95, "Transaction features only", ["C1  LightGBM", "MLP  baseline (same features)"])
box(5.45, 1.95, 2.6, 1.15, "+ Engineered structure", ["C2  LightGBM + 15 subgraph", "features (degrees, cycles, paths)"], lsize=7.6)
box(5.45, 0.1, 2.6, 1.6, "+ Learned structure", ["C3  GNN: GINE + reverse", "message passing over the", "account graph", "C4  C3 + temporal features"], lsize=7.6)
arrow(5.15, 1.4, 5.45, 3.8); arrow(5.15, 1.25, 5.45, 2.5); arrow(5.15, 1.1, 5.45, 0.9)

box(8.35, 0.6, 2.2, 3.7, "Same protocol for all", ["fixed hyperparameters", "early stopping on", "  validation PR-AUC", "threshold = max", "  validation F1, frozen", "3 seeds per split", "  (C4 LOPO: 1 seed)", "every run logged in", "  runs.jsonl (config,", "  metrics, history)"], fc=GREY, ec=INK)
arrow(8.05, 3.8, 8.35, 3.8); arrow(8.05, 2.5, 8.35, 2.5); arrow(8.05, 0.9, 8.35, 0.9)

box(10.85, 2.6, 2.05, 1.7, "Test metrics", ["minority-class F1, PR-AUC", "precision / recall", "per-pattern recall", "per-pattern PR-AUC"], lsize=7.6)
box(10.85, 0.1, 2.05, 2.2, "OOD gap", ["gap(p) = recall_ID(p)", "        − recall_LOPO(p)", "compared MLP/C1 → C2 → C3/C4:", "which representation", "generalizes to unseen", "patterns?"], fc=GREY, ec=INK, lsize=7.6)
arrow(10.55, 3.45, 10.85, 3.45); arrow(11.875, 2.6, 11.875, 2.3)

plt.tight_layout(pad=0.2)
for ext in ("png", "pdf"): plt.savefig(R / f"fig_pipeline.{ext}", dpi=220)
print("saved")
