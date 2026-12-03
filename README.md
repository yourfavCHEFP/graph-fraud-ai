# Graph Fraud AI

A production-oriented graph neural network fraud detection system built on the IEEE-CIS Fraud Detection dataset. It engineers graph degree and ratio features, evaluates GCN, GAT and GraphSAGE (GraphSAGE is the champion; the GCN/GAT runs are superseded, see `reports/results/model_selection_report.md`), and serves transaction-level predictions through FastAPI and Streamlit. What the model is and is not good at — including its transductive degree features and 9.8% precision at the operating threshold — is documented in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-GNN-purple)
![Tests](https://img.shields.io/badge/tests-pytest-red)
![Status](https://img.shields.io/badge/status-complete-brightgreen)


## Architecture

```text
IEEE-CIS data
    ↓
Preprocessing
    ↓
Graph construction
    ↓
16 graph degree/ratio features (transductive)
    ↓
GCN / GAT / GraphSAGE comparison
    ↓
GraphSAGE champion
    ↓
Inference + explainability
    ↓
FastAPI
    ↓
Streamlit / hosted demo
```

## Champion

- Architecture: GraphSAGE
- Registry: `models/registry/model_registry.json`
- Checkpoint: `models/production/graphsage_improved.pt`
- Feature pipeline: `2026-08-31-column-alignment-fix`
- Feature count: 16
- Serving payload: `models/production/probabilities.pt` (precomputed scores)

## Test performance

These metrics were regenerated after retraining the production GraphSAGE
model against the corrected feature pipeline and chronological split.

| Metric | Value |
|---|---:|
| ROC-AUC | 0.7108 |
| PR-AUC | 0.0929 |
| Precision | 0.0984 |
| Recall | 0.4797 |
| F1 | 0.1633 |

At the operating threshold of 0.198 this is roughly **158 false positives per
1,000 legitimate transactions**. The confusion matrix, the prevalence baseline
and the caveats are in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

These metrics are the recorded benchmark results in the repository registry; they should not be interpreted as a guarantee of production performance.

## Prediction threshold policy

The deployed model uses the checkpoint's own tuned `validation_threshold`
by default (currently 0.198, not the conventional 0.5). An operator can
override this via the `FRAUD_THRESHOLD_OVERRIDE` environment variable,
but doing so means production predictions will differ from the
threshold the evaluated metrics above were computed at -- leave it unset
unless that's a deliberate, understood tradeoff.

## What "explanation" currently means

The API's `explanation` field is threshold-based reasoning (fraud
probability vs. threshold) plus local graph neighborhood context (the
transaction's stored neighbor node indices) -- it is **not** formal
feature attribution (e.g. SHAP/integrated gradients). Prediction itself
is a full-graph GraphSAGE forward pass, but it runs **offline**
(`scripts/precompute_probabilities.py`), not at service startup: `/predict`
looks up that node's precomputed probability and never loads the graph.

## API

```bash
uvicorn deployment.fastapi.app:app --host 0.0.0.0 --port 8000
```

Health:

```text
GET /health
GET /ready
POST /predict
```

Prediction request (`transaction_id` is an IEEE-CIS `TransactionID`, not a
graph node index; entity nodes have no id and are rejected):

```json
{"transaction_id": 2987000}
```

`/predict` requires an `x-api-key` header once `API_KEY` is set, and is rate
limited per client address. The full contract -- error codes, CORS defaults,
environment variables -- is in `deployment/fastapi/README.md`.

## Dashboard

The **primary, currently-recommended live demo is Streamlit Community
Cloud** (`deployment/streamlit/`). A Hugging Face Space
(`deployment/huggingface/`) also runs the same model in-process. The
FastAPI + Render deployment (`deployment/fastapi/`) is the
production-architecture reference implementation, and it now fits Render's
512 MB free instance: measured peak RSS is **~228 MB**, because serving loads
a precomputed probability payload instead of scoring the whole graph at
startup (see `docs/deployment/production-runbook.md`). The Docker build needs
no `git lfs pull` -- the graph is not copied into the image.

```bash
streamlit run deployment/streamlit/app.py
```

Set `API_URL` when the API is hosted remotely, and `API_KEY` when that API
requires a key.

## Docker

```bash
docker compose up --build
```

## Deployment prerequisites

The graph artifact (`data/graph/fraud_graph_ready.pt`) is committed to
this repository **via Git LFS** (not excluded -- see `.gitattributes`).
The model checkpoint (`models/production/graphsage_improved.pt`, ~47 KB)
and the serving payload (`models/production/probabilities.pt`, ~20 MB) are
normal Git blobs, not LFS. A plain `git clone` without Git LFS support
installed will check out a small text pointer file in place of the graph;
verify with:

```bash
head -c 100 models/production/graphsage_improved.pt
head -c 100 data/graph/fraud_graph_ready.pt
```

If the graph file prints `version https://git-lfs.github.com/spec/v1...`
instead of binary content, Git LFS did not actually fetch the real file in
that environment. Serving does not read the graph, so this no longer breaks
the API: `scripts/verify_artifacts.py` and `scripts/check_deployment.py` fail
on it, and the Docker build runs the latter.

Recorded SHA-256 values for the graph, checkpoint, feature table and the
three serving artifacts (`probabilities.pt`, `transaction_mask.npy`,
`node_index_to_transaction_id.parquet`) live in
`models/registry/model_registry.json` under `artifact_hashes`;
`make verify-artifacts` checks all of them at once.

Run the source-level audit with:

```bash
python scripts/check_deployment.py
```

## Production validation status

The active production path is currently in a stable state based on the repo-level checks we run for this project:

- `make check` — passed (`ruff format --check`, `ruff check`, and `pytest -q`)
- `make verify-artifacts` — passed (hashes every shipped artifact against the registry)
- `python scripts/check_deployment.py` — passed

Fresh validation result:

- `pytest -q`: 64 passed, 1 warning
- Artifact verification: passed
- Deployment audit: passed

The warning is a non-blocking Starlette deprecation notice from the test stack and does not indicate a project-level failure.

## Project phases

- Phase 10.9 — graph feature engineering (degree and ratio features)
- Phase 11 — GNN benchmarking and GraphSAGE champion selection
- Phase 12 — production inference layer
- Phase 13 — FastAPI serving
- Phase 14 — deployment foundation
- Phase 15 — explainability and investigation
- Phase 16 — inference/API integration
- Phase 17–20 — production hardening, reliability, deployment configuration, and portfolio readiness

## Repository principles

- No fraud labels are used to construct graph features.
- No global dataset statistics are used in the feature pipeline.
- Model selection is based on validation evidence, with PR-AUC emphasized for the imbalanced fraud task.
- Runtime secrets belong in environment variables, never in Git.

## Documentation

- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) — what the model does, its metrics, and its limits
- [`docs/deployment/production-runbook.md`](docs/deployment/production-runbook.md) — serving cost, artifacts, environment variables
- [`deployment/fastapi/README.md`](deployment/fastapi/README.md) — API contract
- [`reports/README.md`](reports/README.md) — index of historical reports, and which are superseded
- [`AUDIT_REPORT.md`](AUDIT_REPORT.md) — the pre-remediation audit this repository was fixed against, with its findings and phased remediation plan

## License

MIT. See [`LICENSE`](LICENSE).
