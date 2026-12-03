# Model Selection Report

> **Current results — rerun on the current pipeline.** The analysis further
> down was produced by the pre-fix pipeline, before the column-alignment fix
> and the chronological `TransactionDT` split, and is retained only as history.
> The comparison that applies today was rerun with `make benchmark`
> (`scripts/benchmark_models.py`) against the canonical graph, the current
> 16-feature pipeline and the committed chronological split:

| Model | Test ROC-AUC | Test PR-AUC | Precision | Recall | F1 | Val PR-AUC | Test threshold | Best epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GCN | 0.5332 | 0.0411 | 0.0557 | 0.1200 | 0.0761 | 0.0432 | 0.563 | 0 |
| GAT | 0.6302 | 0.0546 | 0.0670 | 0.1826 | 0.0981 | 0.0539 | 0.608 | 0 |
| GraphSAGE | 0.7108 | 0.0929 | 0.0984 | 0.4797 | 0.1633 | 0.0794 | 0.198 | 99 |

> Raw rows: `reports/gnn_benchmark_results.csv`.
>
> **Why these numbers are trustworthy:** the GraphSAGE rerun reproduces the
> registry *exactly* — 0.7108 / 0.0929 / 0.0984 / 0.4797 / 0.1633, threshold
> 0.198, and a confusion matrix of tn 71,947 / fp 13,551 / fn 1,604 / tp 1,479
> identical to the one committed. The same harness therefore measures GCN and
> GAT, and `pytest` pins the GraphSAGE side of that agreement
> (`test_shipped_artifacts_reproduce_the_committed_metrics`).
>
> **The caveat that matters:** all three ran the *champion's* recipe — same
> features, seed, Adam(5e-4, 5e-4), fraud class weight 5.0, early stopping on
> validation PR-AUC with patience 15. This answers "would another architecture
> win under the recipe the shipped model uses", not "what is each
> architecture's best achievable score". GCN and GAT both peaked at epoch 0 and
> degraded from there, which says the recipe does not suit them; they were not
> tuned individually, and a tuned GCN/GAT row would be a different experiment.
> On the evidence here, GraphSAGE remains the right champion.

---

# Historical analysis (pre-fix pipeline)

> Everything below this point predates the column-alignment fix and the
> chronological split. It is retained to show how the champion was chosen, not
> to describe current behaviour.

## Project

Graph Fraud AI

## Phase

11.2 - Champion Model Selection

---

# Objective

Select the best-performing GNN architecture for financial fraud detection using benchmark results and previous optimized training results.

---

# Candidate Models

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| GCN | 0.5470 | 0.0392 |
| GAT | 0.4821 | 0.0370 |
| GraphSAGE Benchmark | 0.6615 | 0.0763 |
| GraphSAGE Improved | 0.6760 | 0.0821 |

---

# Selected Champion Model

## GraphSAGE Improved

Checkpoint:
models/production/graphsage_improved.pt


---

# Selection Reason

GraphSAGE achieved the strongest performance on the fraud detection task.

The optimized GraphSAGE model achieved:

- ROC-AUC: 0.6760
- PR-AUC: 0.0821
- Recall: 0.3775
- F1 Score: 0.1694

Because fraud detection contains severe class imbalance, PR-AUC and recall were prioritized over accuracy.

---

# Final Architecture Decision

The production architecture will use:
IEEE-CIS Dataset
    ↓
Graph Construction
    ↓
Graph Feature Engineering
    ↓
GraphSAGE GNN
    ↓
Inference Engine
    ↓
API Deployment

---

# Deployment Status

Current status:

Training complete.

Deployment pending.

Next phase:

Phase 12 - Inference Engine Development.