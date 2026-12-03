.PHONY: format lint test check build-graph verify-artifacts

QUALITY_PATHS = src/config.py src/inference src/training src/features/graph_features.py deployment tests scripts/check_deployment.py scripts/verify_artifacts.py scripts/build_graph.py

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

verify-artifacts:
	python scripts/verify_artifacts.py
