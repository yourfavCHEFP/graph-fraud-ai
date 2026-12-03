"""Production inference service backed by precomputed probabilities.

Serving used to load the 105 MB graph and run one full-graph GraphSAGE forward
pass at startup -- a ~2.4 GB peak, more than a 512 MB instance has, so
``/ready`` never passed on Render's free tier. Freeing tensors *after* the pass
cannot lower the peak, so the pass moved offline
(``scripts/precompute_probabilities.py``); this module loads that ~20 MB
payload. Startup is two tensor loads plus contract checks, and no graph.

Two properties are enforced here rather than assumed:

- a request names an IEEE-CIS ``TransactionID``, translated through the
  shipped node-index mapping. An entity node (card, device, address, email)
  has no ``TransactionID`` in that mapping, so it cannot be scored as a
  transaction at all.
- the payload records the hash and feature contract of the graph and
  checkpoint it was computed from; both are checked at load, so a stale
  probabilities file cannot be served alongside a newer checkpoint.
"""

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from dotenv import load_dotenv

from src.config import Settings
from src.explainability.fraud_reasoner import build_fraud_explanation
from src.explainability.graph_explainer import neighbors_for_node
from src.inference.artifacts import is_lfs_pointer, resolve_artifact_paths, sha256_file
from src.inference.contracts import PredictionResponse, RegistryDocument
from src.inference.errors import (
    ArtifactMissingError,
    CheckpointContractError,
    InferenceConfigurationError,
    LFSPointerError,
    RegistryContractError,
)

load_dotenv()

logger = logging.getLogger("graph-fraud-api")

RUNTIME_SCHEMA_VERSION = 1
THRESHOLD_OVERRIDE_ENV = "FRAUD_THRESHOLD_OVERRIDE"

REQUIRED_PAYLOAD_FIELDS = frozenset(
    {
        "schema_version",
        "probabilities",
        "transaction_mask",
        "neighbor_index",
        "transaction_ids",
        "input_dim",
        "feature_names",
        "neighbor_limit",
        "validation_threshold",
        "checkpoint_sha256",
    }
)


def _require_readable(path: Path, label: str) -> None:
    """Fail fast, naming the file, when an artifact is absent or a stub.

    Git LFS-tracked files that were never pulled leave a ~130-byte text
    pointer in place of the binary. Loading that with ``torch.load`` yields a
    deep, unhelpful pickle error, so it is detected here instead.
    """
    if not path.exists():
        raise ArtifactMissingError(f"{label} not found: {path}")
    if is_lfs_pointer(path):
        raise LFSPointerError(
            f"{label} at {path} is a Git LFS pointer, not artifact content "
            "(run `git lfs pull`, or use an image built with real content)"
        )


def _load_checkpoint(path: Path) -> dict:
    """Load the checkpoint without unpickling arbitrary objects."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (RuntimeError, ValueError) as exc:
        raise CheckpointContractError(
            f"Checkpoint at {path} is not a weights-only payload: {exc}"
        ) from exc


def _load_payload(path: Path) -> dict:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (RuntimeError, ValueError) as exc:
        raise CheckpointContractError(
            f"Probabilities artifact at {path} is not a weights-only payload: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise CheckpointContractError(f"Probabilities artifact at {path} is not a mapping")

    missing = REQUIRED_PAYLOAD_FIELDS - payload.keys()
    if missing:
        raise CheckpointContractError(
            f"Probabilities artifact at {path} is missing {sorted(missing)}; "
            "regenerate it with scripts/precompute_probabilities.py"
        )

    if payload["schema_version"] != RUNTIME_SCHEMA_VERSION:
        raise CheckpointContractError(
            f"Probabilities schema_version {payload['schema_version']} != {RUNTIME_SCHEMA_VERSION}"
        )

    return payload


def _validate_payload(payload: dict, checkpoint: dict, checkpoint_path: Path) -> None:
    """Reject a payload that does not describe the checkpoint being served."""
    recorded = payload.get("checkpoint_sha256")
    actual = f"sha256:{sha256_file(checkpoint_path)}"
    if recorded != actual:
        raise CheckpointContractError(
            "Probabilities were computed from a different checkpoint "
            f"({recorded} != {actual}); rerun scripts/precompute_probabilities.py"
        )

    if int(checkpoint["input_dim"]) != int(payload["input_dim"]):
        raise CheckpointContractError(
            f"checkpoint input_dim {checkpoint['input_dim']} != "
            f"payload input_dim {payload['input_dim']}"
        )

    if list(checkpoint["feature_names"]) != list(payload["feature_names"]):
        raise CheckpointContractError(
            "checkpoint feature_names differ from the probabilities artifact"
        )

    if float(checkpoint["validation_threshold"]) != float(payload["validation_threshold"]):
        raise CheckpointContractError(
            "checkpoint validation_threshold differs from the probabilities artifact"
        )

    probabilities = payload["probabilities"]
    mask = payload["transaction_mask"]
    neighbors = payload["neighbor_index"]
    ids = payload["transaction_ids"]
    neighbor_limit = int(payload["neighbor_limit"])

    if probabilities.ndim != 1:
        raise CheckpointContractError("probabilities must be one-dimensional")
    num_nodes = int(probabilities.shape[0])

    if tuple(mask.shape) != (num_nodes,) or mask.dtype != torch.bool:
        raise CheckpointContractError(f"transaction_mask must be bool[{num_nodes}]")
    if tuple(neighbors.shape) != (num_nodes, neighbor_limit):
        raise CheckpointContractError(f"neighbor_index must be [{num_nodes}, {neighbor_limit}]")

    if not bool(torch.isfinite(probabilities).all()):
        raise CheckpointContractError("probabilities contain non-finite values")
    if float(probabilities.min()) < 0.0 or float(probabilities.max()) > 1.0:
        raise CheckpointContractError("probabilities fall outside [0, 1]")

    transaction_count = int(mask.sum())
    if not bool(mask[:transaction_count].all()) or bool(mask[transaction_count:].any()):
        raise CheckpointContractError(
            "transaction nodes are not a contiguous block at the start of the node space"
        )

    if tuple(ids.shape) != (transaction_count,):
        raise CheckpointContractError(
            f"transaction_ids must have {transaction_count} entries, got {tuple(ids.shape)}"
        )
    if transaction_count > 1 and not bool((ids[1:] > ids[:-1]).all()):
        raise CheckpointContractError(
            "transaction_ids must be strictly increasing (lookup assumes sorted order)"
        )


def _resolve_threshold(checkpoint: dict) -> float:
    """The checkpoint's tuned threshold, unless explicitly overridden.

    The checkpoint is authoritative by default. Overriding requires the
    explicitly named ``FRAUD_THRESHOLD_OVERRIDE``; an env var that silently
    wins over the checkpoint is an override with a misleading name, and that
    is exactly how production once ran at 0.5 while the evaluated metrics
    were computed at 0.198.
    """
    threshold = float(checkpoint["validation_threshold"])

    override = os.getenv(THRESHOLD_OVERRIDE_ENV)
    if override is None or override.strip() == "":
        return threshold

    try:
        value = float(override)
    except ValueError as exc:
        raise InferenceConfigurationError(
            f"{THRESHOLD_OVERRIDE_ENV}={override!r} is not a number"
        ) from exc

    if not 0.0 <= value <= 1.0:
        raise InferenceConfigurationError(
            f"{THRESHOLD_OVERRIDE_ENV}={value} must be between 0 and 1"
        )

    logger.warning(
        "Threshold overridden to %.4f by %s; the served threshold no longer "
        "matches the one the evaluated metrics were computed at (checkpoint: %.4f).",
        value,
        THRESHOLD_OVERRIDE_ENV,
        threshold,
    )
    return value


@dataclass(frozen=True)
class FraudPredictor:
    """Runtime state for transaction predictions."""

    probabilities: torch.Tensor
    neighbor_index: torch.Tensor
    transaction_ids: torch.Tensor
    threshold: float
    model_name: str
    feature_pipeline_version: str

    @property
    def transaction_count(self) -> int:
        return int(self.transaction_ids.shape[0])

    @property
    def node_count(self) -> int:
        return int(self.probabilities.shape[0])

    @classmethod
    def from_artifacts(
        cls,
        registry_path: Path | str | None = None,
        settings: Settings | None = None,
    ) -> "FraudPredictor":
        """Load the registry, checkpoint and precomputed probabilities."""
        settings = settings or Settings.from_env()
        registry_path = Path(registry_path or settings.model_registry_path)

        if not registry_path.exists():
            raise ArtifactMissingError(f"Model registry not found: {registry_path}")

        try:
            with registry_path.open() as file:
                registry = RegistryDocument.model_validate(json.load(file))
        except (json.JSONDecodeError, ValueError) as exc:
            raise RegistryContractError(f"Invalid model registry: {registry_path}") from exc

        paths = resolve_artifact_paths(settings, registry)
        checkpoint_path = paths["checkpoint"]
        payload_path = paths["probabilities"]

        _require_readable(checkpoint_path, "Model checkpoint")
        _require_readable(payload_path, "Probabilities artifact")

        logger.info("Loading model checkpoint from %s", checkpoint_path)
        checkpoint = _load_checkpoint(checkpoint_path)

        logger.info("Loading precomputed probabilities from %s", payload_path)
        payload = _load_payload(payload_path)
        _validate_payload(payload, checkpoint, checkpoint_path)

        threshold = _resolve_threshold(checkpoint)

        logger.info(
            "Predictor ready: %d nodes, %d transactions, threshold %.4f",
            int(payload["probabilities"].shape[0]),
            int(payload["transaction_ids"].shape[0]),
            threshold,
        )

        return cls(
            probabilities=payload["probabilities"],
            neighbor_index=payload["neighbor_index"],
            transaction_ids=payload["transaction_ids"],
            threshold=threshold,
            model_name=registry.production_model.name,
            feature_pipeline_version=str(payload.get("feature_pipeline_version", "unknown")),
        )

    def node_index_for(self, transaction_id: int) -> int:
        """Translate an IEEE-CIS ``TransactionID`` to its graph node index.

        Raises ``ValueError`` for any id that is not a transaction: entity
        nodes have no ``TransactionID``, so they are not merely out of range,
        they are absent from the mapping.
        """
        transaction_id = int(transaction_id)

        position = int(
            torch.searchsorted(
                self.transaction_ids,
                torch.tensor(transaction_id, dtype=torch.int64),
            )
        )

        known = (
            position < self.transaction_count
            and int(self.transaction_ids[position].item()) == transaction_id
        )
        if not known:
            raise ValueError(
                f"transaction_id {transaction_id} is not a transaction in this graph "
                f"({self.transaction_count:,} transactions, "
                f"{int(self.transaction_ids[0])}..{int(self.transaction_ids[-1])})"
            )

        return position

    def predict_transaction(self, transaction_id: int) -> PredictionResponse:
        node_index = self.node_index_for(transaction_id)
        probability = float(self.probabilities[node_index].item())
        prediction = "fraud" if probability >= self.threshold else "legitimate"

        explanation = build_fraud_explanation(
            neighbors_for_node(self.neighbor_index, node_index),
            transaction_id,
            probability,
            self.threshold,
        )

        return PredictionResponse(
            transaction_id=int(transaction_id),
            prediction=prediction,
            fraud_probability=probability,
            threshold=self.threshold,
            model=self.model_name,
            explanation=explanation,
        )
