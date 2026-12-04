.PHONY: format lint test check preprocess-data features graph-pkl node-features graph-features data build-graph verify-artifacts precompute-probabilities benchmark

QUALITY_PATHS = src deployment tests scripts

# The two targets below refuse to clobber an existing artifact unless you pass
# FORCE=--force, e.g. `make node-features FORCE=--force`. A rebuilt
# node_features.parquet matches the committed one value-for-value but not
# byte-for-byte, so `make verify-artifacts` will flag the hash until the
# registry entry is refreshed.
FORCE ?=

format:
	ruff format $(QUALITY_PATHS)

lint:
	ruff check $(QUALITY_PATHS)

test:
	pytest -q

check:
	ruff format --check $(QUALITY_PATHS)
	ruff check $(QUALITY_PATHS)
	pytest -q

preprocess-data:
	python scripts/preprocess_data.py

features:
	python -m src.features.feature_pipeline

graph-pkl:
	python src/graph/graph_builder.py

node-features:
	python scripts/build_node_features.py $(FORCE)

graph-features:
	python scripts/build_graph_features.py $(FORCE)

data: preprocess-data features graph-pkl node-features graph-features

build-graph:
	python scripts/build_graph.py

precompute-probabilities:
	python scripts/precompute_probabilities.py

benchmark:
	python scripts/benchmark_models.py

verify-artifacts:
	python scripts/verify_artifacts.py
