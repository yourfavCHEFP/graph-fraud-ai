"""Resolve the paths of every artifact the registry records a hash for.

One source of truth: the deployment gate (``scripts/verify_artifacts.py``),
the runtime predictor, ``scripts/check_deployment.py`` and the integration
tests all resolve artifact locations here, so a new artifact cannot be
recorded in the registry without also getting a path in every consumer.

Two groups matter:

``RUNTIME_ARTIFACTS``
    Everything serving needs. Deliberately excludes the graph and the raw
    feature table: since the per-node probabilities are precomputed offline
    (``scripts/precompute_probabilities.py``), the service never loads the
    105 MB graph and never runs a startup forward pass.

``TRAINING_ARTIFACTS``
    Inputs to training, verification and the precompute step, shipped and
    hash-verified but not needed to answer a request.
"""

import hashlib
from pathlib import Path

from src.config import Settings
from src.inference.contracts import RegistryDocument

PROBABILITIES_RELATIVE = Path("models/production/probabilities.pt")
TRANSACTION_MASK_RELATIVE = Path("models/production/transaction_mask.npy")
NODE_INDEX_MAP_RELATIVE = Path("models/production/node_index_to_transaction_id.parquet")
NODE_FEATURES_RELATIVE = Path("data/graph/node_features.parquet")

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_lfs_pointer(path: Path) -> bool:
    if not path.exists():
        return False
    with path.open("rb") as handle:
        return handle.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX


RUNTIME_ARTIFACTS = (
    "checkpoint",
    "probabilities",
    "transaction_mask",
    "node_index_map",
)

TRAINING_ARTIFACTS = (
    "graph",
    "node_features",
)

ALL_ARTIFACTS = RUNTIME_ARTIFACTS + TRAINING_ARTIFACTS


def resolve_artifact_paths(settings: Settings, registry: RegistryDocument) -> dict[str, Path]:
    """Map every artifact name in ``RegistryDocument.artifact_hashes`` to a path.

    The checkpoint is the one artifact whose location can be overridden by the
    environment (``MODEL_CHECKPOINT_PATH``), matching how the predictor has
    always resolved it.
    """
    checkpoint = settings.model_checkpoint_path or settings.resolve_path(
        registry.production_model.checkpoint
    )
    return {
        "checkpoint": checkpoint,
        "probabilities": settings.root_dir / PROBABILITIES_RELATIVE,
        "transaction_mask": settings.root_dir / TRANSACTION_MASK_RELATIVE,
        "node_index_map": settings.root_dir / NODE_INDEX_MAP_RELATIVE,
        "graph": settings.graph_path,
        "node_features": settings.root_dir / NODE_FEATURES_RELATIVE,
    }
