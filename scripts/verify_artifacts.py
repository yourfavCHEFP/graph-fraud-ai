"""Verify committed model artifacts against the registry and the model contract.

Checks performed:
- every artifact recorded in the registry's ``artifact_hashes`` exists, is real
  content (not a Git LFS pointer), and matches its recorded SHA-256;
- exactly one canonical ``fraud_graph_ready*.pt`` exists, so training and
  serving cannot drift onto two names for the same graph;
- the checkpoint and graph agree: engineered feature dimension, feature-name
  order, normalization shapes, and a chronological, disjoint, transaction-only
  train/validation/test split.

Exit code is non-zero when any check fails, so this can gate CI or a deploy.
Pass ``--skip-load`` to run only the hash and file checks (no torch loading).
"""

import argparse
import hashlib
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
from src.inference.contracts import RegistryDocument  # noqa: E402

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
NODE_FEATURES_PATH = Path("data/graph/node_features.parquet")
GRAPH_ALIAS_GLOB = "fraud_graph_ready*.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX


def artifact_paths(settings: Settings, registry: RegistryDocument) -> dict[str, Path]:
    checkpoint = settings.model_checkpoint_path
    if checkpoint is None:
        checkpoint = settings.resolve_path(registry.production_model.checkpoint)
    return {
        "checkpoint": checkpoint,
        "graph": settings.graph_path,
        "node_features": settings.root_dir / NODE_FEATURES_PATH,
    }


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
        actual = f"sha256:{sha256(path)}"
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
    failures = []

    checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)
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
    paths = artifact_paths(settings, registry)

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

    if failures:
        print("Artifact verification FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("Artifact verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
