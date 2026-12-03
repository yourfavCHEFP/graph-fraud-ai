# Production Runbook

## Artifact strategy

The champion checkpoint (`models/production/graphsage_improved.pt`) and
graph artifact (`data/graph/fraud_graph_ready.pt`) are committed to this
repository -- the graph **via Git LFS** (see `.gitattributes`), the
checkpoint as a normal ~47 KB Git blob. Neither is excluded by
`.gitignore`.

**Verify a real binary, not an LFS pointer:**

```bash
head -c 100 models/production/graphsage_improved.pt
head -c 100 data/graph/fraud_graph_ready.pt
```

A real file prints binary garbage. A file that instead prints
`version https://git-lfs.github.com/spec/v1...` is a pointer -- the
deploy environment's `git clone`/`docker build` did not actually pull
LFS content. `src/inference/predictor.py` detects this at startup and
fails with a clear error naming the exact file, rather than a cryptic
pickle error deep inside torch.

## Verifying and rebuilding artifacts

```bash
make verify-artifacts
```

Checks every artifact hash recorded in `models/registry/model_registry.json`,
rejects LFS pointers, asserts that only one canonical `fraud_graph_ready*.pt`
exists, and verifies the checkpoint/graph contract (feature names, input
dimension, normalization shapes, chronological and disjoint masks).

The served graph can be rebuilt from the intermediate artifacts:

```bash
make build-graph
python scripts/build_graph.py --output /tmp/graph.pt --check-hash
```

Rebuilding requires inputs that are **not** in a fresh clone:
`data/graph/fraud_graph.pkl` and `data/processed/train_graph_features.parquet`
(both gitignored), plus the committed `node_features.parquet`. Rebuilding the
feature table itself additionally requires the raw IEEE-CIS CSVs and is not
scripted yet.

## Local API

```bash
uvicorn deployment.fastapi.app:app --host 0.0.0.0 --port 8000
```

## Readiness check

```text
GET /health   -- liveness only: process is up, does NOT confirm the model loaded
GET /ready    -- reflects real model state: 200 if loaded, 503 if startup failed
```

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

## Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"transaction_id": 12345}'
```

## Threshold policy

The checkpoint's own `validation_threshold` (currently 0.198) is
authoritative by default. `FRAUD_THRESHOLD_OVERRIDE` is an optional,
intentional override -- leave it unset in normal operation, since
setting it means production no longer matches the threshold the
evaluated metrics were computed at.

## Known limitation: full-graph startup cost

The predictor performs ONE full-graph GraphSAGE forward pass at startup
(computing every transaction's probability once), then serves
`/predict` as an O(1) lookup against that precomputed result -- it does
NOT run fresh per-request subgraph extraction and aggregation. For a
~606K-node graph, that startup pass is memory-intensive enough to
exceed Render's free-tier 512MB limit; this is why the currently
recommended live demo is Streamlit Community Cloud
(`deployment/streamlit/`) or the Hugging Face Space
(`deployment/huggingface/`), not the Render-hosted API.

Measured on the committed artifacts: ~382 MB RSS after imports and a
~2.4 GB peak during the forward pass. The tensor clean-up in
`src/inference/predictor.py` only lowers steady-state memory *after* the
peak, so it does not bring the service inside the 512 MB free tier.
Render needs an instance with at least 3 GB of RAM, and the image build
must fetch the LFS graph content (the current Dockerfile does not run
`git lfs pull`).

## Streamlit

```bash
streamlit run deployment/streamlit/app.py
```

Set `API_URL` (must include the `/predict` path, e.g.
`https://your-service.onrender.com/predict`) when pointing at a remote
API rather than running one locally.
