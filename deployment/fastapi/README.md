# FastAPI Service

Start:

```bash
uvicorn deployment.fastapi.app:app --reload
```

## Endpoints

```text
GET  /health          Liveness only -- process is up, does NOT confirm the model loaded.
GET  /ready           Reflects real model state: 200 if the predictor loaded successfully
                       at startup, 503 if it did not (generic error message only --
                       the real exception is server-log-only, never returned to callers).
POST /predict          Score a transaction. See below. NOT a GET endpoint (a previous
                       version of this file incorrectly listed it as one).
```

## Authentication

`/predict` requires an `x-api-key` header matching the `API_KEY` environment
variable. `/health`, `/ready`, `/` and the OpenAPI docs stay open so an
orchestrator can probe the service without a secret.

If `API_KEY` is unset the service still starts -- local development, the test
suite and the demo Space depend on that -- but every request is allowed and
the server logs one warning naming the risk. Set it in any deployment
reachable from the internet; `render.yaml` generates one.

`RATE_LIMIT_PER_MINUTE` (default 60) caps requests per client address and
answers 429 with a `Retry-After` header. The counter lives in process memory,
which is the whole story for the single instance this deploys as; more than
one instance would need shared state.

`ALLOW_ORIGINS` defaults to empty, which means no cross-origin browser access
at all. Set it to an explicit origin (e.g. `https://app.example.com`) to admit
a browser UI. It controls CORS, never authentication.

## POST /predict

`transaction_id` is an IEEE-CIS `TransactionID` from the training data, not a
graph node index. Entity nodes (cards, devices, addresses) have no such id, so
their node indices are rejected rather than silently scored.

Request:

```json
{"transaction_id": 2987000}
```

Successful response (200):

```json
{
  "transaction_id": 2987000,
  "prediction": "fraud",
  "fraud_probability": 0.8734,
  "threshold": 0.198,
  "model": "GraphSAGE",
  "explanation": {
    "risk_level": "high",
    "risk_factors": ["model confidence exceeded fraud threshold"],
    "graph_context": {
      "transaction_id": 2987000,
      "neighbor_count": 3,
      "neighbors": [4821, 993, 15602]
    }
  }
}
```

The probability is a lookup against the precomputed payload; the graph is not
loaded and no forward pass runs. `neighbors` are graph node indices, which is
what the model saw -- they are not `TransactionID`s.

Error responses:

```text
400   transaction_id is not a known transaction (unknown id, or an entity node)
401   missing or wrong x-api-key
422   malformed request body (e.g. missing/non-integer transaction_id)
429   rate limit exceeded (see Retry-After)
503   model not ready (see /ready for the generic reason)
500   unexpected internal failure (generic message; real exception is
      logged server-side only, never returned to the caller)
```
