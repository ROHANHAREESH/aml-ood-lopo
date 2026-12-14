"""Build the Phase 3 methodology PDF (1–2 pages + summary diagram).
Usage: python3 build_phase3_report.py [OUT.pdf]"""
import sys
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping

HERE = Path(__file__).parent; R = HERE / "results"
OUT = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "reports" / "CS271_Phase3_Methodology.pdf")
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
F = "/System/Library/Fonts/Supplemental/"  # macOS Arial; point elsewhere on other systems
for n, f in [("Arial", "Arial.ttf"), ("Arial-Bold", "Arial Bold.ttf"), ("Arial-Italic", "Arial Italic.ttf"), ("Arial-BoldItalic", "Arial Bold Italic.ttf")]:
    pdfmetrics.registerFont(TTFont(n, F + f))
addMapping("Arial", 0, 0, "Arial"); addMapping("Arial", 1, 0, "Arial-Bold"); addMapping("Arial", 0, 1, "Arial-Italic"); addMapping("Arial", 1, 1, "Arial-BoldItalic")

ACCENT, LIGHT = colors.HexColor("#E07B1F"), colors.HexColor("#FDF1E6")
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Arial", fontSize=9.6, leading=12.6, spaceAfter=4)
small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=10.8, spaceAfter=0)
smallb = ParagraphStyle("sb", parent=small, fontName="Arial-Bold", textColor=colors.white)
h1 = ParagraphStyle("h1", parent=body, fontName="Arial-Bold", fontSize=11.5, leading=14, spaceBefore=6, spaceAfter=3, keepWithNext=1)
title = ParagraphStyle("t", parent=body, fontName="Arial-Bold", fontSize=15, leading=19, alignment=1, spaceAfter=2)
sub = ParagraphStyle("st", parent=body, fontSize=9.5, alignment=1, textColor=colors.HexColor("#444444"), spaceAfter=1)
cap = ParagraphStyle("cap", parent=body, fontSize=8.5, leading=10.8, textColor=colors.HexColor("#444444"))
bul = ParagraphStyle("bl", parent=body, leftIndent=12, bulletIndent=3, spaceAfter=2)

S = []
P = lambda t, st=body: S.append(Paragraph(t, st))
def B(items):
    for t in items: S.append(Paragraph(t, bul, bulletText="•"))
def table(rows, widths):
    data = [[Paragraph(str(c), smallb if i == 0 else small) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D9C3AE")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
          ("BACKGROUND", (0, 0), (-1, 0), ACCENT)]
    st += [("BACKGROUND", (0, i), (-1, i), LIGHT) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st)); S.append(t); S.append(Spacer(1, 3))

P("Phase 3: Methodology", title)
P("Out-of-Distribution Generalization in Anti-Money-Laundering Detection", sub)
P("Rohan Hareesh &nbsp;·&nbsp; CS271 Topics in Machine Learning, Fall 2026 &nbsp;·&nbsp; "
  "Code and logs: github.com/ROHANHAREESH/aml-ood-lopo", sub)
S.append(Spacer(1, 4))

S.append(KeepTogether([Image(str(R / "fig_pipeline.png"), width=7.0 * inch, height=7.0 * inch * 1034 / 2860),
                       Paragraph("<b>Figure 1.</b> Research pipeline. Every model uses the same splits, training protocol and "
                                 "evaluation metrics; the model family, graph representation and temporal information "
                                 "vary across the configurations.", cap)]))

P("1. Research process", h1)
P("The question is how robust gradient-boosted trees and graph neural networks are when a laundering pattern is "
  "absent from training. Instead of the usual temporal benchmark, where every pattern appears in both training and "
  "test data, I create a <b>controlled distribution shift</b>: each of the eight laundering patterns is withheld from "
  "training in turn (leave-one-pattern-out, LOPO), and recall on that pattern is compared with the in-distribution (ID) "
  "split on the <i>same</i> test transactions. Five model variants are evaluated: an MLP baseline, C1, C2, C3 and C4. "
  "The C1–C4 configurations progressively incorporate engineered graph structure, learned graph structure and temporal "
  "information, allowing the effects of progressively richer representations and model architectures to be compared "
  "across the ID-to-LOPO gap.")

P("2. Data and labelling", h1)
P("IBM AML HI-Small (Altman et al., NeurIPS 2023) has 5.08 million synthetic transactions involving 515,000 accounts, 5,177 of "
  "them laundering. A separate patterns file lists 370 laundering attempts, each tagged with one of eight typologies "
  "(fan-in, fan-out, gather-scatter, scatter-gather, cycle, stack, bipartite, random). I parse this file and match every "
  "listed transaction to the main table on (timestamp, banks, accounts, amount, currency, format); all 3,209 transactions matched. "
  "1,968 laundering transactions belong to no listed attempt (“unlabeled laundering”).")

P("3. Splits", h1)
B(["<b>Temporal 60/20/20:</b> transactions sorted by time; train Sep 1–6, validation Sep 6–8, test Sep 8–18 (2022).",
   "<b>ID:</b> train on every training transaction, all patterns present.",
   "<b>LOPO-<i>p</i> (×8), with labels withheld:</b> every transaction listed under pattern <i>p</i> is removed from the "
   "training and validation sets (graph models still see it as an unlabeled edge); unlabeled laundering stays in training as positives. The test set is "
   "unchanged, so ID and LOPO recall on <i>p</i> are measured on identical transactions.",
   "<b>Transductive graph access:</b> graph-based models (C2–C4) see every transaction as an edge, including test "
   "and held-out ones, but never their labels. This is analogous to a bank observing all transfers without having labels for a new "
   "laundering tactic."])

P("4. Models", h1)
table([["Config.", "Model", "Input", "Tests"],
       ["MLP", "2-layer MLP (128-64)", "The same 11 transaction features as C1", "Baseline (no structure)"],
       ["C1", "LightGBM", "11 transaction features: log amounts, hour, weekday, same-bank, "
        "self-transfer, cross-currency, round-amount, currencies, payment format", "No structure (control)"],
       ["C2", "LightGBM", "C1 + 15 subgraph features of both accounts: in/out degree (whole period and same day), "
        "transaction counts, counterparty banks, reciprocity, 3-cycles and 2-hop paths through the edge", "Engineered structure"],
       ["C3", "Edge-classification GNN", "Accounts are nodes; 2 GINE layers with forward and reverse message passing "
        "over the account-pair graph (parallel transfers merged: mean features + log count); each transaction "
        "classified from [h<sub>src</sub>, h<sub>dst</sub>, transaction embedding]", "Learned structure"],
       ["C4", "GNN", "C3 + normalized timestamp and time of day on every transaction", "Temporal information"]],
      [0.65, 1.35, 3.85, 1.15])
P("C3 and C4 are based on the multigraph GNN proposed by Egressy et al. (AAAI 2024), using its reverse message passing, simplified to run "
  "full-batch on a CPU: no port numbering or ego IDs, and parallel edges merged for message passing (1.02M pair edges "
  "instead of 5.08M), while classification stays per transaction.", small)

P("5. Training and model selection", h1)
B(["<b>Same rules for every model:</b> fixed hyperparameters (no per-split tuning); early stopping on validation "
   "PR-AUC (LightGBM: lr 0.02, 31 leaves, patience 150 rounds; MLP: Adam 1e-3, patience 3 epochs; GNN: hidden 32, "
   "Adam 1e-2, up to 400 full-graph steps, evaluated every 20, patience 5 evaluations).",
   "<b>Decision threshold:</b> the value that maximizes F1 on validation, frozen before testing. Under LOPO, "
   "pattern-<i>p</i> transactions are excluded from the validation set used to choose the threshold (graph models "
   "see them only as unlabeled edges), so the threshold cannot be tuned toward the unseen pattern.",
   "<b>Seeds:</b> 3 seeds for C1, MLP, C2 and the C3 GNN on all nine splits; C4, at about 15–30 minutes per GNN run on CPU, "
   "uses 3 seeds on the ID split and 1 seed on the LOPO splits."])

P("6. Evaluation", h1)
B(["<b>Overall:</b> minority-class F1, precision, recall and PR-AUC on the test set.",
   "<b>Per pattern:</b> recall on pattern-<i>p</i> test transactions at the frozen threshold, and PR-AUC of those "
   "transactions against all legitimate test transactions.",
   "<b>OOD gap:</b> gap(<i>p</i>) = recall<sub>ID</sub>(<i>p</i>) − recall<sub>LOPO-<i>p</i></sub>(<i>p</i>). Reported per "
   "pattern and averaged, with seed standard deviations. A gap is considered clear only when it exceeds twice the "
   "corresponding standard error of the seed-to-seed variation."])

P("7. Experiment tracking and reproducibility", h1)
P("Every run appends one JSON record to <font face='Courier'>results/runs.jsonl</font>: model, split, seed, all "
  "hyperparameters, threshold, every metric, runtime, machine, LightGBM feature importances and the GNN's "
  "validation curve. Discarded configurations are kept in a separate log rather than deleted. The repository contains "
  "the full pipeline (<font face='Courier'>prepare.py → graph_features.py → baselines.py / gnn.py → summarize.py</font>), "
  "pinned package versions and a one-command data download.")

P("8. Changes from the blueprint", h1)
P("(1) Subgraph features are computed by my own, fully open code (the same feature families — degrees, fan-in/out, "
  "cycles, scatter-gather paths) instead of IBM's Graph Feature Preprocessor library. (2) The GNN is simplified as described above to fit a CPU budget. (3) The planned "
  "equal-budget hyperparameter search is replaced by one fixed configuration per model family, applied identically "
  "to every split, so that ID and LOPO differ only in the training data.", body)

def footer(c, d):
    c.saveState(); c.setFont("Arial", 8); c.setFillColor(colors.HexColor("#777777"))
    c.drawString(0.75 * inch, 0.45 * inch, "CS271 · Phase 3: Methodology · Rohan Hareesh")
    c.drawRightString(7.75 * inch, 0.45 * inch, f"Page {d.page}"); c.restoreState()

SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch, topMargin=0.6 * inch,
                  bottomMargin=0.7 * inch, title="CS271 Phase 3: Methodology", author="Rohan Hareesh"
                  ).build(S, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
