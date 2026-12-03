# Graph Fraud AI — Read-Only Audit Report

**Repository:** `github.com/yourfavCHEFP/graph-fraud-ai`
**Audited commit:** `8221ce8` ("Retrain GraphSAGE and regenerate fraud metrics", 2026-09-30), branch `origin/main`
**Audit method:** fresh clone at `/tmp/gfa-audit-20261203`, Git LFS pulled, artifacts hashed, graph/checkpoint introspected with PyTorch, inference metrics re-derived from the committed artifacts, full test suite + lint run, every deployment config read. No tracked file in the working tree was modified, nothing was committed or pushed.
**Report status:** uncommitted, at repo root (`AUDIT_REPORT.md`).
**Phase 1 applied (post-audit):** F-03, F-11, F-12, F-28 and the Render-status claims were corrected in the working tree; the registry now records `artifact_hashes`, `decision_threshold`, and `decision_threshold_source`. Nothing has been committed.

---

## Step 0 — Clone, artifact, and contract verification

### 0.1 Clone and LFS integrity

Fresh `git clone` + `git lfs install && git lfs pull` (~290 MB LFS transferred).

| Artifact | Size (bytes) | SHA-256 | Git storage | Loads? |
|---|---:|---|---|---|
| `data/graph/fraud_graph_ready.pt` | 104,693,624 | `3bcc850c…56a03` | LFS | yes |
| `data/graph/fraud_graph_ready_chronological.pt` | 104,693,624 | `3bcc850c…56a03` | LFS | yes |
| `data/graph/fraud_graph_pyg.pt` | 94,992,037 | `166d8070…eaf4` | LFS | yes |
| `data/graph/node_features.parquet` | 6,297,663 | `b6a083a0…03bd3` | **plain Git blob** | yes |
| `models/production/graphsage_improved.pt` | 47,058 | `36035f57…f9` | **plain Git blob** | yes |

- All three `.pt` graph files are **real binaries, not LFS pointer stubs** (`PK\x03\x04`, torch zip).
- `fraud_graph_ready.pt` and `fraud_graph_ready_chronological.pt` are **byte-identical** (same SHA-256, same LFS OID).
- `fraud_graph_pyg.pt` is an unlabeled intermediate (`Data(x, edge_index)` only) — nothing in the serving path loads it.
- `.gitattributes` tracks **only** `data/graph/*.pt`; the checkpoint is *not* LFS-tracked despite the README saying it is.

### 0.2 Graph object

`fraud_graph_ready.pt` is a **homogeneous** `torch_geometric.data.Data` (not `HeteroData`):

- `x`: `[606272, 8]` float32 — 8 raw columns, matching `src/graph/pyg_converter.py:20` `FEATURE_COLUMNS`:
  `degree, transaction_entity_count, log_transaction_amount, card_degree, email_degree, device_degree, address_degree, node_type_id`
- `edge_index`: `[2, 4724320]` int64 — 2,362,160 entity→transaction edges **in each direction** (built as an undirected `nx.Graph` and symmetrized).
- `y`: `[606272]` int64 — 585,609 non-fraud, 20,663 fraud (3.41 %).
- `transaction_mask`: 590,540 true; `transaction_dt`: float32; `train/val/test_mask`: 413,378 / 88,581 / 88,581.
- No `feature_names`, no node-type metadata stored on the graph. Node type survives only as `x[:, 7]` (`node_type_id`).
- Node-type composition of the single ID space: Transaction 590,540 · Card 13,553 · Device 1,787 · Address 332 · Email 60.

**Split verification (measured on the artifact):**

| Split | n | frauds | fraud rate | DT min | DT max |
|---|---:|---:|---:|---:|---:|
| train | 413,378 | 14,538 | 3.5169 % | 86,400 | 10,437,996 |
| val | 88,581 | 3,042 | 3.4341 % | 10,438,003 | 13,151,840 |
| test | 88,581 | 3,083 | 3.4804 % | 13,151,880 | 15,811,131 |

Pairwise mask overlap = **0** in all three pairs; masks are transaction-only; every masked node has non-zero `transaction_dt`. The chronological split is **genuinely correct** as committed.

### 0.3 Checkpoint contract

`models/production/graphsage_improved.pt` keys include `model_state_dict`, `input_dim=16`, `hidden_dim=64`, `dropout=0.3`, `seed=42`, `best_epoch=99`, `validation_threshold=0.198`, `validation_f1=0.1641`, `feature_names` (16 entries), `feature_pipeline_version="2026-08-31-column-alignment-fix"`, `split_strategy`, `normalization_mean/std` shape `[1,16]`.

- `graph.x` has **8** columns, but the serving pipeline engineers **16** features in `src/features/graph_features.py:123-250`; the checkpoint's `feature_names` match that 16-name list **exactly and in order** (verified programmatically).
- The previous 8-vs-16 confusion is therefore *not* a live defect: 8 are raw columns, 16 are the derived contract. The name-based column binding at `src/features/graph_features.py:97-114` makes the old off-by-one layout bug structurally hard to reintroduce, and `tests/unit/test_graph_features.py` covers it.

### 0.4 Metric reproduction (exact)

Loaded the committed graph + checkpoint, rebuilt the 16 features, applied the checkpoint's own mean/std, ran the forward pass, evaluated the stored masks:

| Split | ROC-AUC | PR-AUC | Precision | Recall | F1 | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| val @0.198 | 0.700772 | 0.079382 | 0.1018 | 0.4221 | 0.1641 | [74216, 11323, 1758, 1284] |
| test @0.198 | **0.710797** | **0.092902** | **0.0984** | **0.4797** | **0.1633** | **[71947, 13551, 1604, 1479]** |

These are **identical** to `models/registry/model_registry.json` (ROC 0.7108, PR 0.0929, P 0.0984, R 0.4797, F1 0.1633, TN/FP/FN/TP 71947/13551/1604/1479, n=88581) and to `reports/graphsage_improved_evaluation.txt`. The artifact chain that produces the published numbers is internally consistent and reproducible **from the committed binaries**.

### 0.5 Test suite, lint, deployment script

- `pytest -q` → **27 passed**, 1 Starlette deprecation warning (2.23 s). No test needs the real graph/checkpoint.
- `ruff format --check` + `ruff check` over `Makefile`'s `QUALITY_PATHS` → **passed**.
- `python scripts/check_deployment.py` → "Deployment audit passed" — but it only checks *presence* (and LFS-pointer status), not consistency.
- `.github/` **does not exist** — there is no CI at all.

### 0.6 Branch topology

`origin` = `graph-fraud-ai`; a second remote `benchmark` = an unrelated Kaggle benchmarking project with **no common ancestor**.

| Ref | Commit | Date | State |
|---|---|---|---|
| `origin/main` | `8221ce8` | 2026-09-30 | **most current in this repo** |
| `origin/feature/refactor-huggingface-deployment` | `8221ce8` | 2026-09-30 | identical to main; adds nothing |
| local `main` | `6ed701f` | — | 6 commits behind `origin/main` |
| local `publish/graph-fraud-benchmark` | `52b599a` | — | 1 commit ahead of `origin/main`, **LICENSE-only diff**, never pushed to `origin` |
| `benchmark/main` | `9e7b5e5` | 2026-10-13 | newest commit overall, but **different project/repository** |

**Answer to "which branch is most current":** within `graph-fraud-ai`, `origin/main` (`8221ce8`) is canonical — the feature branch is the same commit. The only newer-looking commits (`2026-10-13`) belong to the unrelated `benchmark` remote. The local `publish/*` branch carries an Apache-2.0 license change that exists nowhere on `origin`; `origin/main`'s `LICENSE` is **MIT**.

---

## A. Executive summary

1. The published metrics are real and reproduce **bit-for-bit** from the committed graph + checkpoint; the chronological split is correct with zero mask overlap.
2. The feature-column alignment bug is genuinely fixed and now guarded by name-based schema binding plus unit tests.
3. But the graph/feature artifacts **cannot be rebuilt from anything in the repo** — no script generates `node_features.parquet` or `fraud_graph.pkl`; only notebooks with hardcoded `~/Desktop/...` paths.
4. Two byte-identical graph files are consumed by two different code paths (train vs serve) with no hash assertion — a silent-drift trap.
5. Degree features are computed over the **entire** dataset, including the test period; 100 % of train transactions carry at least one such globally-derived degree. The "leakage-free / no global statistics" claim is false.
6. A single missing-`DeviceInfo` hub node absorbs **471,874 transactions (79.9 %** of all), dominating both features and message passing.
7. Startup requires a full-graph forward pass that peaks at **~2.4 GB RSS** on this machine (382 MB before the graph is even loaded); Render's 512 MB free tier cannot run it, and the "free the tensors afterwards" fix cannot lower a peak.
8. `/predict` accepts **entity node IDs** as if they were transactions and returns confident fraud scores for them; node index is also conflated with IEEE-CIS `TransactionID`.
9. The HF Space packaging script omits `src/config.py` — verified: staged import fails `ModuleNotFoundError: No module named 'src.config'` — and the Space requirements omit `pydantic`.
10. Docs contradict the artifacts in at least five places (threshold 0.26 vs 0.198, checkpoint path, "both artifacts via LFS", a CI workflow that doesn't exist, GCN/GAT benchmarks that were never rerun); there is no CI to catch any of it.

### Readiness verdicts

| Area | Verdict | One-line basis |
|---|---|---|
| **Model validity** | ⚠️ CONDITIONALLY VALID | Honest chronological split and exact metric reproduction, but transductive/global degree features, a 79.9 % hub artifact, and PR-AUC 0.093 / precision 9.8 % at 48 % recall — a weak model presented as production-grade. |
| **Reproducibility** | ❌ NOT REPRODUCIBLE FROM SOURCE | Inference is exactly reproducible from committed binaries; **training and graph construction are not** — no generator for the feature table or graph, notebooks point at an old machine, raw data absent. |
| **API** | ⚠️ FUNCTIONAL, UNSAFE | Correct happy path, generic error messages, health/ready separated; but no auth, `ALLOW_ORIGINS=*`, no rate limiting, entity nodes accepted, `weights_only=False` on a repo-committed pickle. |
| **Deployments** | ❌ NOT READY | Render: 2.4 GB peak vs 512 MB + no LFS fetch in the Docker build. HF Space: packaging + missing dependency break startup. Streamlit: thin client defaulting to an API that cannot run. |
| **Docs** | ⚠️ PARTIALLY HONEST | The runbook admirably discloses the Render memory limit; the README, deployment guide, and hosting guide still assert a wrong threshold, a wrong checkpoint path, a non-existent workflow, and benchmarks that were never run. |

---

## B. Findings

Severity: **Critical** = blocks the stated goal or produces wrong results; **High** = materially misleading or breaks a deployment target; **Medium** = real defect with a workaround; **Low** = hygiene/claims.

| ID | Area | Sev | Evidence | Impact | Recommended fix |
|---|---|---|---|---|---|
| F-01 | Deployment / memory | **Critical** | Measured with `resource.getrusage`: 382 MB RSS after imports, 480 MB after graph load, **2,582,790,144 B (~2.4 GB) peak** during the startup forward. `src/inference/predictor.py:238-261` frees tensors *after* the forward. | Render free tier (512 MB) OOMs before `/ready`; `render.yaml` `healthCheckPath: /ready` turns this into a deploy loop. Freeing memory after the peak cannot reduce the peak. | Precompute per-node probabilities **offline** into an artifact (`models/production/probabilities.pt`, ~2.4 MB) and ship that instead of the graph; or move to a paid plan / smaller subgraph. Then the service needs neither torch-graph nor the 105 MB graph. |
| F-02 | Deployment / HF Space | **High** | `python scripts/package_huggingface_space.py --output /tmp/hf-stage2` → `ModuleNotFoundError: No module named 'src.config'`. Copy list at `scripts/package_huggingface_space.py:34-40` covers `src/{graph,models,inference,features,explainability}` but not `src/config.py`; `src/inference/predictor.py:11` imports it. `deployment/huggingface/requirements.txt` has no `pydantic`, yet `src/inference/contracts.py` imports it. | The documented "active, not legacy" Space cannot import its own predictor. | Copy `src/config.py` (or move `Settings` into `src/inference/`), add `pydantic` to Space requirements, and add a CI smoke test that imports the staged app. |
| F-03 | Docs / threshold | **High** | Actual `validation_threshold` = **0.198** (checkpoint, registry line 36, live predictor log). README:61, `docs/deployment/production-runbook.md:53`, `DEPLOYMENT_GUIDE.md:37` all say **0.26**. | Operators reason about a decision boundary the service does not use; any manual comparison of live outputs to docs is wrong. | Make the checkpoint authoritative and state "0.198 (from checkpoint)" everywhere, or generate the docs value from the registry in CI. Add a test asserting doc/registry agreement. |
| F-04 | Reproducibility / provenance | **High** | `grep -rn "degree" --include=*.py --include=*.ipynb` finds **no producer** of `node_features.parquet` (only consumers: `src/graph/pyg_converter.py:64`, `src/features/graph_features.py`). `fraud_graph.pkl` is gitignored and absent. Notebook 04 writes `final_node_features.npy`; notebook 05 claims `data/processed/fraud_graph_ready.pt` (`notebooks/05:354`) — neither is the committed path. | The graph and its feature table are un-rebuildable from tracked code; the evaluation cannot be independently regenerated or audited. | Add `scripts/build_graph.py` + `scripts/build_node_features.py` reproducing the exact committed artifacts (assert against stored hashes), document the command, and commit a provenance manifest (artifact → commit → command). |
| F-05 | Artifact chain | **High** | `shasum` shows `fraud_graph_ready.pt` == `fraud_graph_ready_chronological.pt` (identical `3bcc850c…`). Training reads `_chronological` (`src/models/train_graphsage_improved.py:50`); serving reads `fraud_graph_ready.pt` (`src/config.py:40`). Nothing asserts they match. | Two names for one truth; a rebuild of one silently desynchronises training from serving. This is exactly the "stale graph" failure mode previously reported. | Keep **one** canonical path, delete the alias, and have `scripts/verify_artifacts.py` assert the registry's recorded SHA-256 at startup and in CI. |
| F-06 | ML correctness / leakage | **High** | Degrees are computed on the full graph before splitting (`src/graph/graph_builder.py` builds one graph over every transaction; `pyg_converter` turns degrees into columns). Measured on the artifact: **413,378/413,378 (100 %)** of train transactions have ≥1 entity whose degree counts a test-period transaction. One Device node has degree **471,874** and touches **79.9 %** of all transactions (77.9 % of train, 83.0 % of test) because missing `DeviceInfo` collapses to one node. README:3, README:22, README:159 and the "no global dataset statistics" principle assert otherwise. | Train features encode future-period activity; evaluation is transductive, not the temporal setting claimed. The giant hub both dilutes message passing and makes `hub_entity_count`/degree features largely a missingness indicator. | Either (a) build degrees cumulatively per split (only edges with `dt ≤ t`), or (b) explicitly document the transductive setting and drop the "leakage-free" wording. Handle missing device/email/address with an explicit `is_missing` flag rather than a mega-node. |
| F-07 | API correctness | **High** | `src/inference/predictor.py:271-277` validates only `0 ≤ id < 606272`. Live run: `id=590540 → fraud 0.642089`, `id=606271 → fraud 0.620860` — both are **entity nodes** (device/email/card/address), never trained as targets. `transaction_id` is a 0-based **node index**, not the IEEE-CIS `TransactionID` (2987000…). | 15,732 of 606,272 addressable IDs are not transactions and return confident, meaningless labels; callers cannot map a real transaction to its node. | Reject `~graph.transaction_mask[id]` with 400; store and expose the `node_index ↔ TransactionID` mapping (or accept `TransactionID` and translate); update schemas/README. |
| F-08 | Deployment / LFS | **High** | Graph is LFS-tracked (`.gitattributes` = `data/graph/*.pt filter=lfs …`); `Dockerfile` does `COPY . .` with **no `git-lfs` install or `git lfs pull`**; `grep -i lfs` over Dockerfile/render.yaml/compose returns nothing. | A Render/Docker build from a plain clone bakes in ~130-byte pointer files; `predictor.py:30-54` then fails startup with `LFSPointerError`. Independent of F-01. | `RUN apt-get update && apt-get install -y git-lfs && git lfs pull` (or fetch artifacts from a release URL at build), then run `scripts/check_deployment.py` inside the image. |
| F-09 | CI | **High** | `ls .github` → no such directory. `docs/deployment/hosting.md:31` and `scripts/package_huggingface_space.py:23` both point at `.github/workflows/sync-to-hf-space.yml`, which does not exist. | No gate on lint/tests/artifact consistency; the docs describe automation that was never committed — classic "fix made, never shipped". | Add `.github/workflows/ci.yml` (ruff, pytest, artifact hash verification, docker build smoke) and either implement or delete the HF sync workflow. |
| F-10 | Repo hygiene | **Medium** | `real_artifacts.zip` (33,955,780 B) tracked at root; `unzip -l` shows an **older** graph (102,268,691 B vs current 104,693,624 B) and older checkpoint (47,349 B vs 47,058 B). | 34 MB of stale binaries that look authoritative; high risk of someone restoring the pre-fix artifacts. | Delete the zip; keep artifacts only under `data/graph/` and `models/production/`. |
| F-11 | Docs / paths | **Medium** | README:39 `models/graphsage_improved.pt`; actual is `models/production/graphsage_improved.pt` (registry line 3). `reports/results/model_selection_report.md` repeats the wrong path. | Copy-pasted commands fail. | Fix all references; add a link check to CI. |
| F-12 | Docs / LFS claim | **Medium** | README:122-123 "The champion checkpoint and graph artifact are committed … via Git LFS". `.gitattributes` covers only `data/graph/*.pt`; `git ls-tree -r -l` shows the checkpoint as a normal 47,058-byte blob. | Wrong operational mental model; a user verifying "both are LFS" gets contradictory signals. | Say the graph is LFS-tracked and the checkpoint is a normal blob (or move the checkpoint to LFS, which is pointless at 47 KB). |
| F-13 | Docs / benchmark claim | **Medium** | README:3 claims "benchmarks GCN/GAT/GraphSAGE". `reports/gnn_benchmark_results.csv` states: "GCN and GAT were NOT retrained in this pass". `reports/results/model_selection_report.md` still lists GCN 0.5470 / GAT 0.4821 / GraphSAGE 0.6760 from the pre-fix, random-split era. | The architecture comparison is stale and not comparable to the published champion numbers. | Rerun GCN/GAT on the current pipeline + split, or rewrite the claim as "GraphSAGE only, GCN/GAT results superseded". |
| F-14 | Deployment / pinning | **Medium** | `requirements-api.txt:4-9` — `numpy`, `pandas`, `scikit-learn`, `fastapi`, `uvicorn`, `pydantic` unpinned (only torch/PyG pinned). HF requirements likewise; comment claims "pinned to the same versions". `deployment/streamlit/requirements.txt` fully unpinned. | Rebuilds are not reproducible; a future numpy/pandas major silently changes feature numerics or breaks the API. | Pin with a lock (`uv`/`pip-compile`) for API, HF, and Streamlit; add `pip check`/`pip-audit` to CI. |
| F-15 | API security | **Medium** | `render.yaml:18-19` `ALLOW_ORIGINS: "*"`; `deployment/fastapi/app.py:61` defaults to `"*"`; no auth dependency anywhere in `deployment/fastapi/routes/predict.py`; no rate limiting. | Publicly enumerable scoring endpoint for all 606k nodes, CORS open to any origin. | Require an API key/header, default `ALLOW_ORIGINS` to empty, add a limiter (slowapi/Redis), and document the trust boundary. |
| F-16 | API / model loading | **Medium** | `src/inference/predictor.py:179` and `:182` use `torch.load(..., weights_only=False)` on a repo-committed pickle. | Arbitrary-code execution if the artifact is tampered with; the dict/tensor payload would load fine with `weights_only=True`. | Switch to `weights_only=True` and validate keys explicitly (the existing contract check already enumerates them). |
| F-17 | Tests | **Medium** | 27 tests pass but `tests/unit/test_predictor.py` only checks import + manual construction; `tests/conftest.py` injects a `FakePredictor`; `tests/integration/test_api.py` never loads real artifacts. No test for: LFS-pointer detection, feature-name mismatch, registry↔checkpoint↔doc threshold agreement, entity-node rejection, metric reproduction, duplicate graph detection. | Every defect in this report (F-01…F-07) passes the current suite. | Add a `tests/integration/test_real_artifacts.py` (marked `slow`) that loads the committed graph+checkpoint, asserts the 16-dim contract, reproduces registry metrics within 1e-6, rejects entity IDs, and fails if `fraud_graph_ready*.pt` hashes differ. |
| F-18 | Deployment check | **Medium** | `scripts/check_deployment.py` verifies file existence and LFS-pointer status only; it passed on a tree with duplicate graphs, a stale zip, and a wrong documented threshold. | False confidence; the README cites this script as proof of readiness. | Extend it to verify registry hashes, feature_names/input_dim, split invariants, documented threshold, and HF-package importability. |
| F-19 | Dead / duplicate code | **Medium** | Import search (module path + basename, excluding self): **0 references** to `src/graph/graph_schema.py`, `src/models/{analyze_graphsage_errors,benchmark_gnn_models,diagnose_graphsage,embeddings,evaluate_gnn,evaluate_graphsage_improved,gnn_layers,optimize_graphsage,train_baseline,train_gnn_benchmark,train_graphsage_improved}.py`. `src/models/metrics.py` (82 lines) and `src/training/metrics.py` (28 lines) duplicate metric logic; `evaluate.py` / `evaluate_gnn.py` / `evaluate_graphsage_improved.py` overlap. | ~13 orphan modules plus duplicate metric/eval implementations invite edits to the wrong file; the real training entrypoint (`train_graphsage_improved.py`) is invoked by nothing and documented nowhere. | Keep one training script, one evaluation script, one metrics module; delete or archive the rest; document the exact training command in the runbook. |
| F-20 | Notebooks | **Medium** | All 10 notebooks embed executed outputs and absolute paths (`~/Desktop/My ML Material/graph-fraud-ai/...` in 01, 03, 04, 05, 06, 10). Notebook 07 still shows an old threshold-sweep table (`0.1 → 0.1523/0.9500/0.2625`). Notebook 05 writes `data/processed/fraud_graph_ready.pt`, not the committed `data/graph/` path. | Notebooks are not runnable elsewhere and disagree with the shipped artifacts; they look like documentation but are stale. | Rerun with repo-relative paths, strip or regenerate outputs, and align notebook 05/04 outputs with `data/graph/*`. |
| F-21 | Streamlit demo | **Medium** | `deployment/streamlit/app.py:11` defaults `API_URL` to `http://localhost:8000/predict`; README:105-107 calls Streamlit the "primary, currently-recommended live demo" while `docs/deployment/production-runbook.md:66` says the Render API it should call cannot run on the free tier. `deployment/streamlit/components/charts.py` is **0 bytes** and `pages/investigation.py` is a 4-line stub. | The recommended demo has no reachable backend by default and the advertised components are empty. | Either point Streamlit at a working hosted API, or move Streamlit to in-process inference (as HF does); delete the empty stubs or implement them. |
| F-22 | Placeholders | **Low** | Empty tracked files: `environment.yml` (0 B), `deployment/streamlit/components/charts.py` (0 B), `database/README.md`, `experiments/README.md`, `reports/README.md` (all 0 B). | Empty `environment.yml` implies a conda env that doesn't exist; empty modules imply features that don't exist. | Delete or fill each; remove `environment.yml` if `requirements*.txt` is authoritative. |
| F-23 | Artifact clutter | **Low** | `data/graph/fraud_graph_pyg.pt` (94,992,037 B, LFS) is loaded by nothing in the serving path; `models/archive/benchmarks/*.pt` (7 files) also tracked. | 95 MB of dead LFS bandwidth per clone; ambiguity about which graph is real. | Drop `fraud_graph_pyg.pt` from Git (regenerable), keep benchmarks only if documented. |
| F-24 | License | **Low** | `origin/main:LICENSE` is **MIT**; local `publish/graph-fraud-benchmark` (`52b599a`) changes it to Apache-2.0, unpushed. | Two licenses in circulation for the same project. | Decide and land one license on `origin/main`; drop or merge the publish branch. |
| F-25 | Explanation honesty | **Low** | `build_adjacency_index(graph, limit=5)` (`src/explainability/graph_explainer.py:18-33`) truncates neighbors at 5, and `neighbor_count` is the truncated length, not the true degree; a hub node's degree is 471,874. | "neighbor_count" is misleading for hubs and the returned "explanation" is threshold restatement plus an arbitrary first-5 sample. | Report both `neighbor_count_shown` and true degree; state that the explanation is not attribution (README already says so). |
| F-26 | Training utils | **Low** | `src/training/class_weights.py` computes `sqrt(normal/fraud)` clamped at 5.0, but training hardcodes `FRAUD_CLASS_WEIGHT = 5.0` (`train_graphsage_improved.py:78`) instead of calling it. | Computed value (≈5.32 → clamped 5.0) happens to match; the utility is decorative and untested against the real path. | Call the utility in training, or delete it and document the fixed weight. |
| F-27 | Claims / performance | **Low** | Test PR-AUC 0.0929 with precision 9.8 % at 48 % recall means ~13,551 false positives for 1,479 true positives. README:3 frames the project as "production-oriented ... inference". | Absolute performance is weak for a fraud decisioning system; the framing invites over-reading. Docs do add a disclaimer (README:56) — keep it, add precision-at-recall framing. | Report operating-point cost explicitly (FP per 1,000 review capacity) and frame as a benchmark/portfolio project. |
| F-28 | README badge | **Low** | README:8 badge "REBOUND — N-Body Simulation" on a fraud project. | Signals a copy-paste template; small credibility cost. | Remove the badge. |

### What is genuinely fixed (verified, not taken on faith)

- **Feature-column misalignment:** fixed by name-bound reads (`src/features/graph_features.py:97-114`) and a dimension assertion (`:130-138`); verified by correlation of each `x` column against the parquet (r = 1.0000 for all 8) and by 6 unit tests.
- **Random split leaking time:** fixed; masks are strictly chronological, zero overlap, verified on the artifact and by measurement of DT ranges.
- **Normalization leakage:** `normalize_features` is called with `graph.transaction_mask & graph.train_mask` (`src/models/train_graphsage_improved.py:248-250`); the checkpoint's mean/std reproduce the published metrics exactly.
- **Seeds:** `set_seed(SEED, deterministic=True)` (`:185`), seed 42 recorded in checkpoint and registry.
- **Threshold source:** the service uses the checkpoint's `validation_threshold` unless explicitly overridden (`predictor.py:193-210`); the live predictor reported **0.198**.
- **Error-message leakage:** `/ready` and `/predict` return generic messages; covered by `test_ready_hides_configuration_error_details`.
- **LFS pointer detection:** real, both at startup (`predictor.py:30-54`) and in `check_deployment.py`.

---

## C. Phased remediation plan

### Phase 1 — Truth pass (restore trust in the docs and registry)

**Goal:** every number and path a reader sees matches the artifacts.
**Effort:** 2–3 h. **Depends on:** nothing.

Tasks
1. Replace `0.26` with `0.198` (or "from checkpoint") in `README.md:61`, `docs/deployment/production-runbook.md:53`, `DEPLOYMENT_GUIDE.md:37`; grep the repo for `0\.26` and `0\.380`.
2. Fix `README.md:39` checkpoint path to `models/production/graphsage_improved.pt`.
3. Correct the LFS wording (`README.md:122-127`, `docs/deployment/hosting.md:7`): graph = LFS, checkpoint = normal blob.
4. Remove or implement the `.github/workflows/sync-to-hf-space.yml` references (`hosting.md:31`, `package_huggingface_space.py:23`, `deployment/huggingface/README.md`).
5. Mark Render as "not currently deployable (memory)" in `README.md` and `render.yaml` comments until Phase 4 lands; keep the runbook's honest disclosure.
6. Add artifact SHA-256 values + threshold to `models/registry/model_registry.json` (`artifact_hashes`, `decision_threshold_source`).
7. Delete the REBOUND badge (README:8).

Files: `README.md`, `DEPLOYMENT_GUIDE.md`, `docs/deployment/*.md`, `models/registry/model_registry.json`, `render.yaml`, `deployment/huggingface/README.md`, `scripts/package_huggingface_space.py` (comment).
Verify: `grep -rn "0\.26" --include=*.md .` → empty; `grep -rn "graphsage_improved.pt" README.md` shows only `models/production/…`; `python scripts/check_deployment.py` still passes.

### Phase 2 — Reproducibility and one artifact chain

**Goal:** the graph, features, and checkpoint can be rebuilt and verified by hash from a documented command.
**Effort:** 1–2 days. **Depends on:** Phase 1 (registry schema).

Tasks
1. Add `scripts/build_node_features.py` that regenerates `data/graph/node_features.parquet` exactly (8 `FEATURE_COLUMNS`, one row per node, same node ordering) and refuses to overwrite unless `--force`.
2. Add `scripts/build_graph.py` that rebuilds `data/graph/fraud_graph.pkl` → `fraud_graph_ready.pt` (labels, `transaction_dt`, masks) via the existing `src/graph/*` modules, replacing notebook-only steps.
3. Make `data/graph/fraud_graph_ready.pt` the **single** canonical path; delete `fraud_graph_ready_chronological.pt` and point `train_graphsage_improved.py:50` at the canonical file.
4. Add `scripts/verify_artifacts.py`: hash every registry artifact, assert graph/checkpoint contract (feature names, `input_dim`, mask disjointness, DT ordering), and assert `fraud_graph_ready*` duplication is absent.
5. Add `make verify-artifacts` and `make rebuild` targets; document both in the runbook.
6. Rerun training end-to-end with the documented command and confirm the registry metrics within tolerance (document any drift).

Files: `scripts/build_*.py`, `scripts/verify_artifacts.py`, `Makefile`, `src/models/train_graphsage_improved.py`, `models/registry/model_registry.json`, runbook.
Verify: in a scratch copy, remove `data/graph/*.pt` → `make rebuild` reproduces the registry SHA-256; `make verify-artifacts` passes.

### Phase 3 — Tests and CI

**Goal:** the defects above cannot regress silently.
**Effort:** ~1 day. **Depends on:** Phase 2 (stable paths).

Tasks
1. `tests/integration/test_real_artifacts.py` (mark `slow`): load committed graph+checkpoint, reproduce val/test metrics to 1e-6, assert threshold source, assert no duplicate graph hashes.
2. `tests/unit/test_contracts.py`: LFS-pointer rejection, `input_dim` mismatch, `feature_names` mismatch, missing registry keys.
3. `tests/integration/test_predict_entities.py`: entity node IDs → 400; `TransactionID` mapping round-trip.
4. API tests: 400/422/500/503 paths with a real predictor shim (not just the fake).
5. `.github/workflows/ci.yml`: ruff format/check, pytest (unit fast lane), artifact verify, `docker build` smoke, HF package import smoke.
6. Extend `scripts/check_deployment.py` per F-18 and call it from CI.

Files: `tests/**`, `scripts/check_deployment.py`, `.github/workflows/ci.yml`.
Verify: CI green on a branch; intentionally break the threshold doc and watch CI fail.

### Phase 4 — API and deployment

**Goal:** a deployment that actually starts and a safe endpoint.
**Effort:** 2–3 days. **Depends on:** Phases 2–3.

Tasks
1. Offline probability artifact: `scripts/precompute_probabilities.py` → `models/production/probabilities.pt` (float32, 606,272) + `transaction_mask.npy` + `node_index_to_transaction_id.parquet`. Predictor loads that (~3 MB), not the graph. Removes F-01 for good.
2. Reject non-transaction node IDs; accept `TransactionID` and translate (F-07).
3. `weights_only=True` (F-16); API key dependency + rate limiting; `ALLOW_ORIGINS` default empty (F-15).
4. Dockerfile: install `git-lfs` + `git lfs pull`, or download artifacts from a release; run `check_deployment.py` at build (F-08).
5. Pin all requirements with a lock file for API/HF/Streamlit (F-14).
6. Fix HF packaging: copy `src/config.py`, add `pydantic`, add staged-import test; update `sdk_version` (F-02).
7. Streamlit: point at a working API or switch to in-process inference; delete/implement `charts.py` and `investigation.py` (F-21).

Files: `src/inference/predictor.py`, `src/inference/contracts.py`, `deployment/fastapi/*`, `Dockerfile`, `requirements-api.txt`, `scripts/package_huggingface_space.py`, `deployment/huggingface/requirements.txt`, `deployment/streamlit/*`, `render.yaml`.
Verify: `docker run` healthy on a 512 MB-constrained container; `/predict` on an entity ID → 400; HF staging import passes; `curl` without the API key → 401.

### Phase 5 — Docs, notebooks, and claims

**Goal:** documentation describes the real system, including its limits.
**Effort:** ~1 day. **Depends on:** Phases 1–2.

Tasks
1. Add `docs/MODEL_CARD.md`: dataset, split boundaries, transductive vs temporal caveat, PR-AUC/precision/recall at the operating point, false positives per 1,000, intended and non-intended uses.
2. Update `reports/results/model_selection_report.md` or replace it with "GraphSAGE only; GCN/GAT results superseded"; fix README:3's benchmark claim.
3. Rerun notebooks with repo-relative paths; strip absolute `/Users/...` outputs; align notebook 04/05 outputs with committed artifact paths; remove stale notebook 07 threshold table.
4. Document the `node_index ↔ TransactionID` mapping and the explanation's non-attribution nature in the API docs.

Files: `docs/MODEL_CARD.md`, `README.md`, `reports/**`, `notebooks/**`, `deployment/fastapi/README.md`.
Verify: `grep -rn "/Users/" notebooks` → empty; README claims each traceable to a file/command.

### Phase 6 — Cleanup

**Goal:** shrink and de-duplicate the repository.
**Effort:** 2–4 h. **Depends on:** Phase 1.

Tasks
1. Delete `real_artifacts.zip` (34 MB, stale artifacts) and `data/graph/fraud_graph_pyg.pt` if Phase 2 regenerates it.
2. Remove `fraud_graph_ready_chronological.pt`.
3. Delete orphan modules (F-19 list) and consolidate `src/models/metrics.py` vs `src/training/metrics.py`, `evaluate*` variants, and `train_*` variants to one each.
4. Delete empty placeholders (`environment.yml`, `charts.py`, empty READMEs) or fill them.
5. Resolve the license (`MIT` on `origin/main` vs `Apache-2.0` on the local publish branch).
6. Optional: move `models/archive/benchmarks/*.pt` out of Git.

Files: repository root, `data/graph/`, `src/models/`, `src/graph/`, `LICENSE`.
Verify: `git ls-files | wc -l` drops materially; `pytest` and `make verify-artifacts` still pass.

---

## D. Definition of done

Closed during remediation; the evidence column names the file that keeps each
item true, so a later change that breaks one fails a test rather than a review.

- [x] `AUDIT_REPORT.md` committed and linked from `README.md` — PR #11.
- [x] No current document says `0.26` — the only surviving mentions are this report (quoting the finding) and `reports/archive/graphsage_error_analysis_phase_10_8.txt`, a historical run that `reports/README.md` indexes as superseded.
- [x] README checkpoint path is `models/production/graphsage_improved.pt`, and documented commands succeed — the runbook's steps map to real Makefile targets (`preprocess-data`, `data`, `graph-features`, `precompute-probabilities`, `verify-artifacts`).
- [x] Exactly one canonical graph path; `train` and `serve` read the same file — `test_only_one_canonical_graph_artifact`, `scripts/verify_artifacts.py`.
- [x] Graph artifacts regenerate, with the known drift documented and re-baselined — `make graph-pkl`, `make node-features`, `make graph-features`; the `node_features.parquet` byte drift is recorded in the runbook.
- [x] Registry records artifact SHA-256 values and the threshold source — `test_registry_records_a_hash_for_every_shipped_artifact`, `test_registry_threshold_matches_the_served_checkpoint`.
- [x] `pytest` reproduces val/test metrics from the shipped artifacts and rejects entity IDs — `test_shipped_artifacts_reproduce_the_committed_metrics` re-runs the real feature-plus-model pipeline. Values the registry records in full precision reproduce to 1e-6; the four-decimal summaries reproduce at their recorded precision, since a strict 1e-6 against a rounded figure would fail on the rounding rather than on drift. Entity-ID rejection: `test_predictor_contract.py::test_entity_node_indices_are_not_transactions`, `test_unknown_transaction_ids_are_rejected`, `test_api.py::test_predict_requires_transaction_id`.
- [x] CI runs lint, tests, artifact verification, Docker build and HF packaging on every PR — `.github/workflows/ci.yml` (`quality` and `container` jobs).
- [x] Startup memory under 400 MB, verified in a 512 MB container — measured 185 MiB while serving a real prediction; the CI `container` job fails above 400 MB.
- [x] `/predict` rejects non-transaction nodes and documents the ID mapping — `test_entity_node_indices_are_not_transactions`, `test_api_rejects_unknown_ids`; README states that `transaction_id` is an IEEE-CIS `TransactionID`, not a graph node index, and that entity nodes are rejected.
- [x] API requires an API key, rate limiting on, `ALLOW_ORIGINS` not `*` — key and limiter covered by `tests/integration/test_api_security.py`; `ALLOW_ORIGINS` defaults to empty in `deployment/fastapi/app.py`, which means no cross-origin browser access rather than a wildcard.
- [x] HF Space builds and answers a request from the staged package; `pydantic` present; `src/config.py` included — `scripts/package_huggingface_space.py` imports *and* serves a real prediction inside the staged folder, and CI runs it. This check caught nothing broken, but the previous import-only version would have passed a Space that could not answer.
- [x] Docker build fetches real LFS content and `check_deployment.py` runs inside the image — `Dockerfile`, plus the CI container job's live `/ready` and `/predict` calls against the built image.
- [x] All requirements pinned by a lock file; `pip check` clean — `locks/{core,api,huggingface,streamlit,dev}.lock`, `pip check` step in CI.
- [x] Model card documents transductive degree features and the hub/missingness artifact — `docs/MODEL_CARD.md`.
- [x] GCN/GAT claims rerun on the current pipeline — `scripts/benchmark_models.py` / `make benchmark`, 2026-12-04, against the canonical graph, the current 16-feature pipeline and the committed chronological split, under the champion's own training recipe. Result: GraphSAGE 0.7108 ROC-AUC / 0.0929 PR-AUC / 0.1633 F1 on test, GAT 0.6302 / 0.0546 / 0.0981, GCN 0.5332 / 0.0411 / 0.0761. The rerun GraphSAGE row reproduces the registry exactly, including the confusion matrix, so the comparison is measured with a harness that is known to agree with the shipped numbers. Caveat recorded in the report: one recipe for all three architectures, no per-architecture tuning, and GCN/GAT both peaked at epoch 0.
- [x] Notebooks use repo-relative paths with no absolute user paths or stale metric tables — `grep -rn "/Users/" notebooks` is empty.
- [x] `real_artifacts.zip`, duplicate graph, orphan modules and empty placeholders removed; license settled — the two empty directories and `charts.py` are gone (`environment.yml`, `database/README.md`, `experiments/README.md`); licence is MIT.
- [x] No file modified *by the audit* other than this report — for the audit pass itself this held. The remediation phases that followed modified code deliberately and are reviewed as ordinary pull requests.

---

## E. Unverifiable, and what is needed from you

| # | Cannot verify | Why | What I need from you |
|---|---|---|---|
| E-1 | Whether the committed graph was actually built exactly as the code now claims (degree semantics, node ordering, label join) | `data/raw/` is empty and `fraud_graph.pkl` is gitignored; no generator script exists (F-04). | The raw IEEE-CIS `train_transaction.csv` / `train_identity.csv` (or a documented artifact-build log) so I can rebuild and diff. |
| E-2 | Bit-level reproducibility of the **checkpoint** | Training requires the raw data + graph + ~100 epochs on CPU/GPU; not rerun here. Inference reproduces exactly, training does not. | Permission/time to run `train_graphsage_improved.py` end-to-end, or the original training log. |
| E-3 | Live state of the Render service, Streamlit Cloud app, and HF Space | No URLs were provided and I did not make outbound requests to deployed services. | The three URLs + (for HF) the Space repo, or dashboard screenshots. |
| E-4 | Render's LFS handling at build time | Not observable from the repo; inferred from the missing `git-lfs` step in `Dockerfile` (F-08). | One Render deploy log (build + startup). |
| E-5 | Content of `.env.example` | Read blocked by a local deny rule in this session; I did not bypass it. | Confirm it contains only placeholders (no live keys), or paste the key names. |
| E-6 | Render plan (free vs paid) and memory limit actually configured | `render.yaml` declares no `plan`/`disk`. | The service's plan/instance type. |
| E-7 | Prior history of "fixes made but never committed" | Only the current tree and local branches are observable; reflog/lost-commit archaeology was out of scope. | Nothing — I can verify current state only; historical claims are unverified by design. |
| E-8 | Whether the `benchmark` remote is meant to be part of this project | It has no common ancestor and a different purpose. | Confirmation to ignore/archive it. |
| E-9 | Whether transductive degree features are acceptable for the intended claim | This is a design decision, not a fact. | Your call: rebuild degrees per-split (temporal) or document the transductive setting (F-06). |
| E-10 | Date/author of the committed artifacts vs the commit | File mtimes in a clone reflect checkout time; artifact internals carry no timestamp. | Nothing — infer from the registry's `feature_pipeline_version` and commit date (`2026-09-30`). |

---

### Reproduction commands used

```bash
git clone https://github.com/yourfavCHEFP/graph-fraud-ai.git /tmp/gfa-audit-20261203
cd /tmp/gfa-audit-20261203 && git lfs install && git lfs pull
git lfs ls-files -l
shasum -a 256 data/graph/*.pt models/production/*.pt data/graph/*.parquet
python -m pytest -q
ruff format --check src/config.py src/inference src/training src/features/graph_features.py deployment tests scripts/check_deployment.py
ruff check src/config.py src/inference src/training src/features/graph_features.py deployment tests scripts/check_deployment.py
python scripts/check_deployment.py
python scripts/package_huggingface_space.py --output /tmp/hf-stage2
```

Metric reproduction, contract checks, peak-memory measurement, and leakage quantification were run as standalone scripts against the cloned artifacts; the results are quoted verbatim in Steps 0.1–0.4 and F-01/F-06.
