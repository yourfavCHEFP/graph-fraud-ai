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
LFS content. Serving no longer reads the graph, so the startup guard in
`src/inference/predictor.py` covers the checkpoint and the probabilities
artifact; `scripts/verify_artifacts.py` and `scripts/check_deployment.py`
are what reject a pointer graph, and CI fails on one before any deploy.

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

Rebuilding requires inputs that are **not** in a fresh clone: the raw IEEE-CIS
CSVs. Everything downstream of them is produced by repo code, in this order:

| Step | Target | Output |
| --- | --- | --- |
| merge and clean raw CSVs | `make preprocess-data` | `data/processed/train_processed.parquet` |
| engineered features | `make features` | `data/processed/train_features.parquet` |
| bipartite transaction/entity graph | `make graph-pkl` | `data/graph/fraud_graph.pkl` |
| per-node graph statistics | `make node-features` | `data/graph/node_features.parquet` |
| features plus graph position | `make graph-features` | `data/processed/train_graph_features.parquet` |

```bash
make data
```

runs all five in that order. `make graph-pkl` walks the 590k transactions twice
and takes several minutes; the others complete in well under a minute each.

`make node-features` and `make graph-features` refuse to overwrite an existing
artifact unless you add `FORCE=--force`. That guard matters for
`node_features.parquet`, which is committed and hash-pinned in the registry: a
rebuild reproduces every value exactly, but not the byte stream, so
`make verify-artifacts` reports a hash mismatch until the registry entry is
refreshed in the same commit.

Later copies of `train_graph_features.parquet` do not carry
`fraud_neighbor_count` / `fraud_neighbor_ratio`. Those columns were never
actually computed -- every value was `0.0` -- and they derive from the label, so
reproducing them would bake target leakage into the feature table. Nothing reads
either column.

## Retraining

`src/models/train_graphsage_improved.py` is the only supported training
entrypoint. It reads the committed `data/graph/fraud_graph_ready.pt` and
overwrites `models/production/graphsage_improved.pt` in place:

```bash
python src/models/train_graphsage_improved.py
```

Fixed hyperparameters (module constants, no CLI flags): seed `42`, at most
`100` epochs with early stopping patience `15`, hidden dim `64`, dropout `0.4`,
encoder layers `2`, fraud class weight `5.0`, chronological split with
`0.10` validation and `0.10` test.

The checkpoint it writes carries `feature_names`, `feature_pipeline_version`,
`split_strategy`, normalization mean/std, and `validation_threshold` -- the
same contract `make verify-artifacts` and the serving health check enforce. If
the feature pipeline changed, re-run `make build-graph` before retraining, then
`make verify-artifacts` afterwards; the committed hash in
`models/registry/model_registry.json` must be updated in the same commit as the
new checkpoint or the gate will fail.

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

## Startup cost: no graph, no forward pass

The predictor does **not** load the graph and does **not** run a forward
pass. `scripts/precompute_probabilities.py` computes every node's
probability offline and commits the result to
`models/production/probabilities.pt` (~20 MB); the service loads that plus
the 47 KB checkpoint, both with `weights_only=True`, and answers `/predict`
as a `TransactionID` lookup.

Measured on the committed artifacts: **~228 MB peak RSS**. The previous
design loaded the 105 MB graph and ran one full-graph pass, peaking at
~2.4 GB -- over Render's 512 MB free tier, which is why the API was never
deployable there. That is no longer the constraint: 228 MB leaves headroom
on the 512 MB tier, and because the graph is now only a training and
verification input, the image build no longer needs `git lfs pull`.

Regenerate after changing the graph or the checkpoint:

```bash
python scripts/precompute_probabilities.py            # refuses to overwrite
python scripts/precompute_probabilities.py --force    # after an artifact change
```

All three outputs (`probabilities.pt`, `transaction_mask.npy`,
`node_index_to_transaction_id.parquet`) are recorded in the registry and
gated by `make verify-artifacts`. The precompute step needs
`data/processed/train_graph_features.parquet` (gitignored) for the
`TransactionID` mapping and the LFS graph; serving needs neither.

## Serving environment variables

| Variable | Default | Effect |
|---|---|---|
| `API_KEY` | unset | When set, `/predict` requires a matching `x-api-key` header and answers 401 otherwise. When unset the service still starts and logs one warning -- that is the local, test and demo-Space default, not a production setting. |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-client-address cap, answering 429 with `Retry-After`. The counter is in process memory: correct for the single instance this deploys as, wrong the moment there are two. |
| `ALLOW_ORIGINS` | empty | Comma-separated exact origins allowed to call the API from a browser. Empty means no cross-origin access at all. |
| `FRAUD_THRESHOLD_OVERRIDE` | unset | Deliberate deviation from the checkpoint's tuned threshold; see the comment in `render.yaml` before using it. |

`/health`, `/ready`, `/` and the OpenAPI docs never require a key.

## Streamlit

```bash
streamlit run deployment/streamlit/app.py
```

Set `API_URL` (must include the `/predict` path, e.g.
`https://your-service.onrender.com/predict`) when pointing at a remote
API rather than running one locally.

## Dependency locks

`locks/` holds the fully resolved dependency sets, generated with
`uv pip compile` from each requirement surface: `core`, `api`, `huggingface`,
`streamlit` and `dev`. They pin the transitive packages that the requirement
files leave to the resolver, which is what makes an install reproducible.
Regenerate the one you changed:

```bash
uv pip compile requirements-api.txt --python-version 3.11 > locks/api.lock
```

CI installs the dev set and runs `pip check` on every pull request, so an
inconsistent pin fails there rather than at deploy time.

## Memory budget

Measured on the image built from this Dockerfile, run with `--memory=512m`: the
container reaches `/ready` and answers a real `/predict` call at **185 MiB** as
reported by `docker stats`, against a 400 MB budget.

The CI `container` job repeats this on every pull request -- build, run under
the same hard cap, exercise `/ready` and `/predict`, then fail if memory reaches
400 MB. A startup regression shows up there rather than in production.
