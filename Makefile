.PHONY: format lint test check build-graph verify-artifacts precompute-probabilities

QUALITY_PATHS = src/config.py src/inference src/training src/features/graph_features.py deployment tests scripts/check_deployment.py scripts/verify_artifacts.py scripts/build_graph.py scripts/precompute_probabilities.py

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

build-graph:
	python scripts/build_graph.py

precompute-probabilities:
	python scripts/precompute_probabilities.py

verify-artifacts:
	python scripts/verify_artifacts.py
