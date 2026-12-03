"""Verify committed model artifacts against the registry and the model contract.

Checks performed:
- every artifact recorded in the registry's ``artifact_hashes`` exists, is real
  content (not a Git LFS pointer), and matches its recorded SHA-256;
- exactly one canonical ``fraud_graph_ready*.pt`` exists, so training and
  serving cannot drift onto two names for the same graph;
- the checkpoint and graph agree: engineered feature dimension, feature-name
  order, normalization shapes, and a chronological, disjoint, transaction-only
  train/validation/test split;
- the precomputed probabilities describe that same checkpoint and feature
  contract, with one entry per node, a contiguous transaction block, and a
  sorted, unique ``node_index -> TransactionID`` mapping that the ``.npy`` and
  ``.parquet`` copies agree with.

Exit code is non-zero when any check fails, so this can gate CI or a deploy.
Pass ``--skip-load`` to run only the hash and file checks (no torch loading).
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.features.graph_features import (  # noqa: E402
    build_graph_features,
    get_feature_names,
)
from src.inference.artifacts import (  # noqa: E402
    is_lfs_pointer,
    resolve_artifact_paths,
    sha256_file,
)
from src.inference.contracts import RegistryDocument  # noqa: E402

GRAPH_ALIAS_GLOB = "fraud_graph_ready*.pt"


def check_hashes(registry: RegistryDocument, paths: dict[str, Path]) -> list[str]:
    expected = registry.artifact_hashes
    if not expected:
        return ["registry has no artifact_hashes; cannot verify provenance"]

    failures = []
    for name, expected_digest in expected.items():
        path = paths.get(name)
        if path is None:
            failures.append(f"{name}: registry names an artifact with no known path")
            continue
        if not path.exists():
            failures.append(f"{name}: missing at {path}")
            continue
        if is_lfs_pointer(path):
            failures.append(f"{name}: {path} is an LFS pointer, not content")
            continue
        actual = f"sha256:{sha256_file(path)}"
        if actual != expected_digest:
            failures.append(f"{name}: hash mismatch ({actual} != {expected_digest})")
    return failures


def check_single_graph(settings: Settings) -> list[str]:
    candidates = sorted(settings.graph_path.parent.glob(GRAPH_ALIAS_GLOB))
    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)
        return [f"multiple canonical graph candidates: {names}"]
    if candidates and candidates[0].name != settings.graph_path.name:
        return [
            f"served graph {settings.graph_path.name} is not the only candidate "
            f"({candidates[0].name})"
        ]
    return []


def check_contract(paths: dict[str, Path]) -> list[str]:
    """The graph and the checkpoint must describe the same feature pipeline."""
    failures = []

    checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=True)
    graph = torch.load(paths["graph"], map_location="cpu", weights_only=False)

    features = build_graph_features(graph)
    input_dim = int(checkpoint["input_dim"])
    if features.shape[1] != input_dim:
        failures.append(
            f"graph feature dim {features.shape[1]} != checkpoint input_dim {input_dim}"
        )

    expected_names = list(get_feature_names())
    if list(checkpoint["feature_names"]) != expected_names:
        failures.append("checkpoint feature_names differ from graph_features.get_feature_names()")

    mean = checkpoint["normalization_mean"]
    std = checkpoint["normalization_std"]
    if tuple(mean.shape) != (1, input_dim):
        failures.append(f"normalization_mean shape {tuple(mean.shape)} != (1, {input_dim})")
    if tuple(std.shape) != (1, input_dim):
        failures.append(f"normalization_std shape {tuple(std.shape)} != (1, {input_dim})")
    elif bool((std <= 0).any()):
        failures.append("normalization_std contains non-positive values")

    masks = {name: getattr(graph, f"{name}_mask") for name in ("train", "val", "test")}
    for name, mask in masks.items():
        if mask.dtype != torch.bool:
            failures.append(f"{name}_mask dtype is {mask.dtype}, expected torch.bool")
        if int(mask.sum()) == 0:
            failures.append(f"{name}_mask selects no nodes")
        if bool((mask & ~graph.transaction_mask).any()):
            failures.append(f"{name}_mask selects non-transaction nodes")

    for left, right in combinations(masks, 2):
        if bool((masks[left] & masks[right]).any()):
            failures.append(f"{left}_mask overlaps {right}_mask")

    dt = graph.transaction_dt
    train_max = dt[masks["train"]].max()
    val_min = dt[masks["val"]].min()
    val_max = dt[masks["val"]].max()
    test_min = dt[masks["test"]].min()
    if not bool(train_max < val_min):
        failures.append("train period does not end before validation starts")
    if not bool(val_max < test_min):
        failures.append("validation period does not end before test starts")

    return failures


def check_probabilities(paths: dict[str, Path]) -> list[str]:
    """The precomputed payload, its ``.npy``/``.parquet`` copies and the checkpoint."""
    import numpy as np
    import pandas as pd

    failures = []
    payload = torch.load(paths["probabilities"], map_location="cpu", weights_only=True)
    checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=True)

    if payload.get("checkpoint_sha256") != f"sha256:{sha256_file(paths['checkpoint'])}":
        failures.append("probabilities were computed from a different checkpoint")

    if int(payload["input_dim"]) != int(checkpoint["input_dim"]):
        failures.append("probabilities input_dim differs from the checkpoint")

    if list(payload["feature_names"]) != list(get_feature_names()):
        failures.append("probabilities feature_names differ from the feature pipeline")

    probabilities = payload["probabilities"]
    mask = payload["transaction_mask"]
    ids = payload["transaction_ids"]

    if len(probabilities) != len(mask):
        failures.append("probabilities and transaction_mask have different lengths")
        return failures

    if not bool(torch.isfinite(probabilities).all()):
        failures.append("probabilities contain non-finite values")

    count = int(mask.sum())
    if not bool(mask[:count].all()) or bool(mask[count:].any()):
        failures.append("transaction nodes are not a contiguous block at the front")
    if len(ids) != count:
        failures.append(f"{len(ids)} transaction ids for {count} transaction nodes")
    if count and not bool((ids[1:] > ids[:-1]).all()):
        failures.append("transaction ids are not strictly increasing")

    stored_mask = np.load(paths["transaction_mask"])
    if not np.array_equal(stored_mask, mask.numpy()):
        failures.append("transaction_mask.npy differs from the probabilities payload")

    mapping = pd.read_parquet(paths["node_index_map"])
    if len(mapping) != count:
        failures.append(f"node_index_map has {len(mapping)} rows for {count} transactions")
    else:
        if not np.array_equal(mapping["node_index"].to_numpy(), np.arange(count)):
            failures.append("node_index_map node_index values are not 0..N-1")
        if not np.array_equal(mapping["TransactionID"].to_numpy(), ids.numpy()):
            failures.append("node_index_map TransactionID values differ from the payload")

    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-load",
        action="store_true",
        help="run only file/hash checks, without loading torch artifacts",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    registry = RegistryDocument.model_validate(json.loads(settings.model_registry_path.read_text()))
    paths = resolve_artifact_paths(settings, registry)

    print("Graph Fraud AI artifact verification")
    print("=" * 40)
    for name, path in paths.items():
        state = "present" if path.exists() else "MISSING"
        print(f"{name}: {path} ({state})")
    print()

    failures = []
    failures += check_hashes(registry, paths)
    failures += check_single_graph(settings)
    if not args.skip_load:
        failures += check_contract(paths)
        failures += check_probabilities(paths)

    if failures:
        print("Artifact verification FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("Artifact verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
