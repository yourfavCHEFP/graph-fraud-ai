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
16 leakage-safe graph features (Phase 10.9)
    ↓
GCN / GAT / GraphSAGE benchmark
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
- Feature pipeline: Phase 10.9
- Feature count: 16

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
transaction's directly-connected entity nodes) -- it is **not** formal
feature attribution (e.g. SHAP/integrated gradients). Prediction itself
is a full-graph GraphSAGE forward pass computed ONCE at service startup;
each `/predict` call looks up that node's precomputed probability rather
than running fresh per-request inference.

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

Prediction request:

```json
{"transaction_id": 12345}
```

## Dashboard

The **primary, currently-recommended live demo is Streamlit Community
Cloud** (`deployment/streamlit/`). A Hugging Face Space
(`deployment/huggingface/`) also runs the same model in-process. The
FastAPI + Render deployment (`deployment/fastapi/`) is kept as the
production-architecture reference implementation, but it is **not
deployable on Render's free tier**: the one-time full-graph forward pass
peaks at roughly 2.4 GB RSS, far above the 512 MB free instance (see
`docs/deployment/production-runbook.md`). It needs an instance with at
least 3 GB of RAM, and the Docker build must fetch the Git LFS graph
artifact.

```bash
streamlit run deployment/streamlit/app.py
```

Set `API_URL` when the API is hosted remotely.

## Docker

```bash
docker compose up --build
```

## Deployment prerequisites

The graph artifact (`data/graph/fraud_graph_ready.pt`) is committed to
this repository **via Git LFS** (not excluded -- see `.gitattributes`).
The model checkpoint (`models/production/graphsage_improved.pt`, ~47 KB)
is a normal Git blob, not LFS. A plain `git clone` without Git LFS
support installed will check out a small text pointer file in place of
the graph; verify with:

```bash
head -c 100 models/production/graphsage_improved.pt
head -c 100 data/graph/fraud_graph_ready.pt
```

If the graph file prints `version https://git-lfs.github.com/spec/v1...`
instead of binary content, Git LFS did not actually fetch the real file
in that environment -- the API will fail loudly at startup in that case
(see `src/inference/predictor.py`'s LFS pointer check), not silently.

Recorded SHA-256 values for the graph, checkpoint, and feature table are
in `models/registry/model_registry.json` under `artifact_hashes`; check
them with `shasum -a 256`.

Run the source-level audit with:

```bash
python scripts/check_deployment.py
```

## Production validation status

The active production path is currently in a stable state based on the repo-level checks we run for this project:

- `make check` — passed (`ruff format --check`, `ruff check`, and `pytest -q`)
- `python scripts/check_deployment.py` — passed

Fresh validation result:

- `pytest -q`: 27 passed, 1 warning
- Deployment audit: passed

The warning is a non-blocking Starlette deprecation notice from the test stack and does not indicate a project-level failure.

## Project phases

- Phase 10.9 — leakage-safe graph feature engineering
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
