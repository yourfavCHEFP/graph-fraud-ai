.PHONY: format lint test check preprocess-data build-graph verify-artifacts precompute-probabilities

QUALITY_PATHS = src deployment tests scripts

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

build-graph:
	python scripts/build_graph.py

precompute-probabilities:
	python scripts/precompute_probabilities.py

verify-artifacts:
	python scripts/verify_artifacts.py
