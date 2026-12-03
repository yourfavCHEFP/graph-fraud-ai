"""Fixtures for tests that read the real committed artifacts."""

import json
from pathlib import Path

import pytest

from src.config import Settings
from src.inference.contracts import RegistryDocument
from tests.integration.artifact_helpers import load_torch_artifact


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings.from_env()


@pytest.fixture(scope="session")
def registry_json(settings) -> dict:
    path = settings.model_registry_path
    if not path.exists():
        pytest.skip(f"model registry not present: {path}")
    return json.loads(path.read_text())


@pytest.fixture(scope="session")
def registry(registry_json) -> RegistryDocument:
    return RegistryDocument.model_validate(registry_json)


@pytest.fixture(scope="session")
def artifact_paths(settings, registry) -> dict[str, Path]:
    checkpoint = settings.model_checkpoint_path or settings.resolve_path(
        registry.production_model.checkpoint
    )
    return {
        "checkpoint": checkpoint,
        "graph": settings.graph_path,
        "node_features": settings.root_dir / "data/graph/node_features.parquet",
    }


@pytest.fixture(scope="session")
def checkpoint(artifact_paths):
    path = artifact_paths["checkpoint"]
    if not path.exists():
        pytest.skip(f"checkpoint not present: {path}")
    return load_torch_artifact(path)


@pytest.fixture(scope="session")
def graph(artifact_paths):
    path = artifact_paths["graph"]
    if not path.exists():
        pytest.skip(f"graph not present: {path}")
    return load_torch_artifact(path)
