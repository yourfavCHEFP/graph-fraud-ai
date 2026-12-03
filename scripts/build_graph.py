"""Rebuild data/graph/fraud_graph_ready.pt from the intermediate artifacts.

Orchestrates the existing pipeline rather than reimplementing it:

    fraud_graph.pkl + node_features.parquet
        -> pyg_converter.build_pyg_graph
        -> prepare_gnn_dataset.attach_labels
        -> prepare_gnn_dataset.create_masks
        -> fraud_graph_ready.pt

Inputs required (none of them are in a fresh clone):
- data/graph/fraud_graph.pkl            (gitignored intermediate)
- data/graph/node_features.parquet      (committed)
- data/processed/train_graph_features.parquet  (gitignored labels/TransactionDT)

Use --check-hash to compare the rebuilt file against the registry's recorded
graph hash, which is how the canonical artifact is validated.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.graph import prepare_gnn_dataset, pyg_converter  # noqa: E402
from src.inference.contracts import RegistryDocument  # noqa: E402

DEFAULT_OUTPUT = "data/graph/fraud_graph_ready.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_graph():
    nx_graph = pyg_converter.load_graph()
    feature_df = pyg_converter.load_features()
    pyg_graph = pyg_converter.build_pyg_graph(nx_graph, feature_df)

    labels = prepare_gnn_dataset.load_labels()
    label_mapping, dt_mapping = prepare_gnn_dataset.create_label_mapping(labels)
    pyg_graph = prepare_gnn_dataset.attach_labels(pyg_graph, nx_graph, label_mapping, dt_mapping)
    return prepare_gnn_dataset.create_masks(pyg_graph)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="overwrite an existing output file")
    parser.add_argument(
        "--check-hash",
        action="store_true",
        help="compare the rebuilt file with the registry's graph hash",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    # The converter and preparation modules use repo-relative input paths.
    os.chdir(settings.root_dir)

    output = Path(args.output)
    if not output.is_absolute():
        output = settings.root_dir / output
    if output.exists() and not args.force:
        print(f"Refusing to overwrite {output} (pass --force)")
        return 2

    graph = build_graph()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graph, output)
    print(f"\nSaved: {output}")

    if not args.check_hash:
        return 0

    registry = RegistryDocument.model_validate(json.loads(settings.model_registry_path.read_text()))
    expected = (registry.artifact_hashes or {}).get("graph")
    if expected is None:
        print("Registry has no recorded graph hash; cannot compare.")
        return 1

    actual = f"sha256:{sha256(output)}"
    if actual != expected:
        print(f"Graph hash mismatch:\n  rebuilt   {actual}\n  registry  {expected}")
        return 1

    print("Graph hash matches the registry.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
