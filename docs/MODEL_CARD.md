# Model Card — Graph Fraud AI

Everything below is traceable to a committed artifact or to
`models/registry/model_registry.json`. Where a number could not be verified,
that is stated instead of filled in.

## Model

| | |
|---|---|
| Task | Binary classification: is this transaction fraudulent? |
| Architecture | GraphSAGE, 2 layers, hidden dim 64, dropout 0.3, 16 input features |
| Champion checkpoint | `models/production/graphsage_improved.pt` (47 KB) |
| Decision threshold | **0.198**, read from the checkpoint's `validation_threshold` |
| Training | seed 42, lr 5e-4, weight decay 5e-4, fraud class weight 5.0, best epoch 99 |

There is exactly one served model. GCN and GAT were explored earlier; both
were rerun on the current pipeline (`make benchmark`, 2026-12-04) under the
same training recipe and both are clearly worse on test — GAT 0.0546 PR-AUC and
GCN 0.0411 against GraphSAGE's 0.0929, with neither improving on its first
epoch. That rerun also reproduced this card's GraphSAGE numbers exactly, so the
comparison is in the same measurement space; the caveat is that no
per-architecture tuning was attempted. Details:
[`reports/results/model_selection_report.md`](../reports/results/model_selection_report.md).

## Data

IEEE-CIS Fraud Detection. The shipped artifacts contain **590,540
transactions** and **606,272 graph nodes** — the difference is entity nodes
(cards, devices, addresses, emails), which are never scored and never returned
as an answer.

The split is **chronological on the real `TransactionDT`**, 70/15/15, with
strictly increasing, non-overlapping ranges (asserted at build time in
`src/graph/prepare_gnn_dataset.py`):

| Split | TransactionDT range |
|---|---|
| train | 86,400 – 10,437,996 |
| validation | 10,438,003 – 13,151,840 |
| test | 13,151,880 – 15,811,131 |

### The honest caveat: transductive degree features

The 16 features are degree and ratio statistics over the *whole* graph —
`log_card_degree`, `entity_degree_mean/max/min/std`, `hub_entity_count`, and
similar. A node's feature vector therefore depends on edges from every split,
including future ones. This is a **transductive** setup: the split is
chronological in the labels, but the features are computed with hindsight.

That is a real limitation, not a rounding issue, and it is the main reason the
test numbers below should be read as "performance on this graph", not "expected
performance on next month's traffic". An inductive version would have to
recompute degrees from training-window edges only.

Related artifact: entity nodes with very large degree (a shared device or
address) push `hub_entity_count` and the max-degree features to extremes. The
model was trained with these present, so a transaction's score partly reflects
how well-connected its entities are.

### Missingness on entity nodes

Only transactions have a transaction feature row. Entity nodes (card, device,
address, email) are reindexed into the feature matrix and their absent columns
are filled with `0` (`src/graph/pyg_converter.py`), so on those nodes a zero is
"not applicable", not a measurement — `log_transaction_amount` and the ratio
features are 0 for every entity node. A node with no feature row at all is a
hard error at graph-build time, not a silent zero.

## Operating point

Chosen on validation, applied unchanged to test.

| Split | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| validation | 0.7008 | 0.0794 | — | — | 0.1641 |
| test | 0.7108 | 0.0929 | 0.0984 | 0.4797 | 0.1633 |

Test confusion matrix at threshold 0.198, over 88,581 transactions:

| | |
|---|---:|
| true negatives | 71,947 |
| false positives | 13,551 |
| false negatives | 1,604 |
| true positives | 1,479 |

- Fraud prevalence in the test split is **3.5%** (3,083 of 88,581), so PR-AUC
  0.0929 is roughly **2.7×** the 0.035 no-skill baseline. PR-AUC, not ROC-AUC,
  is the number to watch here.
- **Precision 9.8%**: about one alert in ten is actually fraud.
- **Recall 48%**: the model misses about half of the frauds.
- **≈158 false positives per 1,000 legitimate transactions** (13,551 / 85,498
  negatives), or ≈153 per 1,000 transactions scored.

A queue at this operating point is a triage list, not an accusation. Roughly
nine of every ten flagged transactions are legitimate.

## Intended use

- Prioritising transactions for human review, where an analyst can dismiss a
  false positive cheaply.
- Research on graph-structured fraud modelling and on honouring a chronological
  evaluation protocol.

## Not intended for

- Automatic decline or account blocking. The precision does not support it.
- Scoring traffic whose entity graph differs from the training graph (new
  merchants, new device vendors) — the features are built from that graph.
- Any setting where a wrong decline costs as much as a missed fraud.
- Presenting the explanation as evidence of *why*: see below.

## What the explanation is, and is not

`/predict` returns `risk_level`, `risk_factors`, and a `graph_context` holding
the transaction's stored neighbours. That is a **rule-based summary** derived
from the probability, the threshold and the neighbour list — not an
attribution. No GNNExplainer, no gradient saliency, no edge-importance
weights. It reports the model's confidence and which nodes are adjacent; it
does not claim those nodes caused the score.

Neighbours in that payload are **graph node indices, not `TransactionID`s**,
because that is the identifier space the model actually sees. The top-level
`transaction_id` is the caller's IEEE-CIS id, echoed back unchanged.

## Notebooks

`notebooks/` no longer contains absolute paths, and the mock threshold sweep in
`07_model_evaluation.ipynb` — which printed precision/recall for thresholds the
model was never evaluated at — has been removed rather than re-simulated.

The stored outputs are still from earlier runs. Some reference paths that do
not exist in a fresh clone (`data/processed/*`, `models/deployment/model_info.json`),
and re-executing them needs the raw IEEE-CIS data. Until they are re-run,
treat numbers printed in notebook outputs as historical, not as current
results: the registry and this card are the source of truth.

## Reproducing these numbers

```bash
make verify-artifacts                                 # hash every shipped artifact
python scripts/precompute_probabilities.py --force    # regenerate serving payload
```

Artifact hashes are recorded in `models/registry/model_registry.json`. The
serving payload is a pure function of the checkpoint and the graph, and was
verified to reproduce the previous in-process forward pass: node 12345 →
0.4101966 (previously 0.410197), entity-node probe 600000 → 0.551786
(previously 0.5518).
