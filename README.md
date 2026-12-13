# Unseen Laundering Patterns: Leave-One-Pattern-Out Evaluation of AML Detectors

Course project for CS271 (Topics in Machine Learning), Fall 2026 — Rohan Hareesh.

Anti-money-laundering (AML) models are usually evaluated on temporal or random splits in which every laundering
pattern appears in both training and test data. This project asks how well detectors catch a pattern they have
**never seen**: on the IBM AML **HI-Small** synthetic dataset, each of the eight labeled laundering patterns is
withheld from training in turn (leave-one-pattern-out, *LOPO*) and recall on that pattern is compared with the
standard in-distribution (*ID*) split.

> **Research question.** How robust are gradient-boosted trees and graph neural networks when detecting laundering
> patterns that are absent from training data?

## Repository layout

| Path | What it does |
|---|---|
| `prepare.py` | Parses the transactions and the patterns file, attaches pattern/attempt labels to transactions, builds transaction-level features and the 60/20/20 temporal split → `aml_data/hi_small.parquet`, `results/data_stats.json` |
| `graph_features.py` | C2 subgraph features for every transaction (degrees, same-day degrees, counterparty banks, reciprocity, 3-cycles, 2-hop paths) → `aml_data/graph_features.parquet` |
| `baselines.py` | Trains and evaluates LightGBM (C1), LightGBM + subgraph features (C2, `lgbm_c2`) and an MLP on the ID split and all 8 LOPO splits; appends one JSON line per run to `results/runs.jsonl` |
| `gnn.py` | Edge-classification GNN (C3; C4 adds temporal features): GINE layers with reverse message passing over the account graph, full-batch on CPU |
| `make_diagram.py` | Pipeline summary figure `results/fig_pipeline.png` |
| `summarize.py` | Aggregates `runs.jsonl` into `results/table_id_overall.csv`, `results/table_pattern_gap.csv` and `results/fig_pattern_recall.png` |
| `build_phase2_report.py`, `build_phase3_report.py` | Build the course report PDFs from `results/` (optional, macOS fonts) |
| `results/` | Experiment log (`runs.jsonl`, 119 runs), summary tables and figures |
| `paper/` | Final IEEE paper: `main.tex`, `make_paper_assets.py` (builds every table, figure and number from `runs.jsonl`), `main.pdf` |
| `run_gnn_queue.sh` | Runs the first 22 GNN experiments in sequence (C3 LOPO seeds 1–2 were run separately, see below) |

## Setup

```bash
git clone https://github.com/ROHANHAREESH/aml-ood-lopo.git
cd aml-ood-lopo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The dataset is **not** included (≈476 MB). Download the two HI-Small files from Kaggle —
[IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
(Altman et al., NeurIPS 2023) — into `aml_data/`:

```bash
mkdir -p aml_data
for f in HI-Small_Trans.csv HI-Small_Patterns.txt; do
  curl -L -o "aml_data/$f" \
    "https://www.kaggle.com/api/v1/datasets/download/ealtman2019/ibm-transactions-for-anti-money-laundering-aml?file_name=$f"
done
```

If the direct download is refused, sign in to Kaggle and download the two files from the dataset page.

## Reproduce the results

```bash
python3 prepare.py                                          # ~10 s
python3 graph_features.py                                   # ~10 s
python3 baselines.py --models lgbm,mlp,lgbm_c2 --seeds 0,1,2  # 81 runs, ~55 min on an Apple M5 CPU
python3 gnn.py --models gnn_c3,gnn_c4 --settings id,lopo --seeds 0 \
       --steps 400 --eval_every 20 --patience 5 --lr 0.01   # ~15–30 min per run on CPU
python3 gnn.py --models gnn_c3,gnn_c4 --settings id --seeds 1,2 \
       --steps 400 --eval_every 20 --patience 5 --lr 0.01   # (or just ./run_gnn_queue.sh, ~7.5 h total)
python3 gnn.py --models gnn_c3 --settings lopo --seeds 1,2 \
       --steps 400 --eval_every 20 --patience 5 --lr 0.01   # 16 more C3 runs, ~4.5 h
python3 summarize.py                                        # tables + figure in results/
cd paper && python3 make_paper_assets.py && tectonic main.tex   # paper tables/figures + PDF
```

`baselines.py` appends to `results/runs.jsonl`; delete that file first for a clean rerun. Options:
`--models lgbm,mlp,lgbm_c2`, `--settings id,lopo`, `--seeds 0,1,2`.

### Protocol

- **Split:** transactions sorted by timestamp, 60/20/20 train/validation/test (Sep 1–6 / 6–8 / 8–18, 2022).
- **ID:** train on all training transactions.
- **LOPO-*p* (label-withheld):** every transaction listed under pattern *p* is removed from training and validation;
  laundering without a pattern label stays in training. The test set is the unchanged ID test set, so recall on *p*
  is compared like-for-like.
- **Threshold:** maximizes F1 on validation, then frozen.
- **Metrics:** minority-class F1, precision, recall, PR-AUC; per-pattern recall at the frozen threshold and
  per-pattern PR-AUC (pattern-*p* transactions vs. all legitimate test transactions).
- **Features (C1):** log amounts, hour, day of week, same-bank / self-transfer / cross-currency / round-amount flags,
  receiving currency, payment currency, payment format. No account identifiers or graph features.

### Results (test set, mean ± sd over 3 seeds on the ID split)

| Model | F1 | PR-AUC | Mean recall gap (ID − LOPO) |
|---|---|---|---|
| LightGBM, transaction features (C1) | 0.259 ± 0.017 | 0.179 ± 0.000 | +2.1 points |
| MLP, transaction features | 0.219 ± 0.026 | 0.178 ± 0.007 | −0.6 points |
| LightGBM + subgraph features (C2) | 0.664 ± 0.006 | 0.657 ± 0.003 | +4.6 points (PR-AUC gap > 0 on all 8 patterns) |
| GNN (C3) | 0.547 ± 0.040 | 0.529 ± 0.039 | +3.0 points (no pattern beyond 2 SE; PR-AUC higher under LOPO on 7/8) |
| GNN + time (C4) | 0.512 ± 0.125 | 0.480 ± 0.162 | +21.2 points (driven by unstable LOPO runs; 1 LOPO seed) |

Graph structure raises detection sharply and introduces a real OOD gap: with subgraph features, holding a
pattern out lowers its recall by up to 9.5 points (STACK) and its PR-AUC on every pattern, yet held-out recall stays
about twice that of the transaction-only model. Transaction-only models show no gap distinguishable from seed noise: without the transaction graph they cannot
represent a pattern's shape, so they have little pattern-specific knowledge to lose. With 3 seeds per split, the CPU-trained
GNN (C3) shows no gap distinguishable from seed noise on any pattern, but its seed noise is about four times C2's and
it is under-trained at 400 steps, so only large GNN gaps are ruled out. C4 (absolute timestamps) trains unstably. Per-pattern
numbers are in `results/table_pattern_gap.csv`; the full analysis is in `paper/main.pdf`.

`results/runs_lgbm_v1_discarded.jsonl` keeps an earlier LightGBM configuration (`scale_pos_weight=10`) whose early
stopping fired at round 1 for 2 of 3 seeds; it is excluded from the tables.

## Status

- [x] Data pipeline, pattern labelling, ID + LOPO splits, experiment logging
- [x] Baselines: LightGBM (C1) and MLP on transaction features
- [x] C2: LightGBM + subgraph features (fan-in/out, cycles, scatter-gather)
- [x] C3/C4: GNN without / with temporal features
- [x] Final paper (`paper/`)
- [ ] Sensitivity runs (strict LOPO, inductive graph access) and bootstrap CIs

## Environment used

Apple M5 (10 CPU cores), 16 GB RAM, macOS 26.5.2, Python 3.14.2, CPU only. Package versions are pinned in
`requirements.txt`.

## References

- E. Altman et al. *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models.* NeurIPS Datasets
  and Benchmarks, 2023.
- G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS, 2017.
