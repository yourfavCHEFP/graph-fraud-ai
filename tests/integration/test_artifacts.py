"""Real-artifact contract tests.

These read the checkpoint, graph, and registry actually committed to this
repository, so they catch drift that synthetic unit tests cannot:

* a registry hash that no longer matches the file it claims to describe;
* a checkpoint trained against a different feature contract than the graph
  currently committed under ``data/graph/``;
* a decision threshold recorded in the registry that no longer matches the
  checkpoint being served;
* a second ``fraud_graph_ready*.pt`` appearing, which would let training and
  serving silently diverge onto two names for the same graph.

``scripts/verify_artifacts.py`` enforces the same invariants as a deploy gate
(``make verify-artifacts``); these tests exist so a pull request fails before
that gate ever runs.

Everything here skips when the artifacts are absent -- a fresh clone without
Git LFS content genuinely cannot check them.
"""

import subprocess
import sys
from itertools import combinations

import pytest
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.features.graph_features import build_graph_features, get_feature_names
from src.models.gnn_model import FraudGraphSAGE
from src.training.metrics import calculate_split_metrics
from src.training.normalization import normalize_features
from src.training.thresholds import find_best_threshold
from tests.integration.artifact_helpers import ROOT, is_lfs_pointer, sha256

GRAPH_GLOB = "fraud_graph_ready*.pt"

# The registry commits most metrics rounded to four decimals; fields it records
# in full are held to this tolerance instead.
REPRODUCTION_TOLERANCE = 1e-6
RECORDED_DECIMALS = 4


def test_registry_records_a_hash_for_every_shipped_artifact(registry, artifact_paths):
    assert registry.artifact_hashes, "registry must record artifact_hashes"

    unnamed = set(registry.artifact_hashes) - set(artifact_paths)
    assert not unnamed, f"registry names artifacts with no known path: {sorted(unnamed)}"

    missing = set(artifact_paths) - set(registry.artifact_hashes)
    assert not missing, f"shipped artifacts with no recorded hash: {sorted(missing)}"


@pytest.mark.parametrize(
    "name",
    [
        "checkpoint",
        "probabilities",
        "transaction_mask",
        "node_index_map",
        "graph",
        "node_features",
    ],
)
def test_artifact_hash_matches_committed_file(name, registry, artifact_paths):
    path = artifact_paths[name]

    if not path.exists():
        pytest.skip(f"{name} artifact not present: {path}")

    assert not is_lfs_pointer(path), f"{name} at {path} is a Git LFS pointer, not content"
    assert registry.artifact_hashes[name] == f"sha256:{sha256(path)}"


def test_only_one_canonical_graph_artifact(settings):
    served = settings.graph_path
    if not served.exists():
        pytest.skip(f"served graph not present: {served}")

    candidates = sorted(path.name for path in served.parent.glob(GRAPH_GLOB))
    assert candidates == [served.name], (
        "training and serving must resolve to exactly one graph file; found "
        f"{candidates} while serving {served.name}"
    )


def test_registry_threshold_matches_the_served_checkpoint(checkpoint, registry):
    assert registry.decision_threshold == pytest.approx(float(checkpoint["validation_threshold"]))
    assert registry.decision_threshold_source == "checkpoint.validation_threshold"


def test_registry_feature_names_match_the_feature_pipeline(registry_json):
    assert registry_json["feature_names"] == get_feature_names()


def test_checkpoint_matches_the_graph_feature_contract(checkpoint, graph):
    features = build_graph_features(graph)

    assert features.shape[1] == checkpoint["input_dim"] == len(get_feature_names())
    assert list(checkpoint["feature_names"]) == get_feature_names()
    assert checkpoint["feature_pipeline_version"]


def test_normalization_matches_the_checkpoint_input_dim(checkpoint):
    input_dim = checkpoint["input_dim"]
    mean = checkpoint["normalization_mean"]
    std = checkpoint["normalization_std"]

    assert tuple(mean.shape) == (1, input_dim)
    assert tuple(std.shape) == (1, input_dim)
    assert bool((std > 0).all()), "normalization_std contains non-positive values"


def test_splits_are_transaction_only_disjoint_and_chronological(graph):
    masks = {name: getattr(graph, f"{name}_mask") for name in ("train", "val", "test")}

    for name, mask in masks.items():
        assert mask.dtype == torch.bool
        assert int(mask.sum()) > 0, f"{name}_mask selects no nodes"
        assert not bool((mask & ~graph.transaction_mask).any()), (
            f"{name}_mask selects non-transaction (entity) nodes"
        )

    for left, right in combinations(masks, 2):
        assert not bool((masks[left] & masks[right]).any()), f"{left}_mask overlaps {right}_mask"

    transaction_dt = graph.transaction_dt
    assert bool(transaction_dt[masks["train"]].max() < transaction_dt[masks["val"]].min())
    assert bool(transaction_dt[masks["val"]].max() < transaction_dt[masks["test"]].min())


def test_verify_artifacts_script_passes(artifact_paths, monkeypatch):
    absent = [str(path) for path in artifact_paths.values() if not path.exists()]
    if absent:
        pytest.skip(f"artifacts not present: {absent}")

    for variable in (
        "MODEL_REGISTRY_PATH",
        "GRAPH_PATH",
        "MODEL_CHECKPOINT_PATH",
        "FRAUD_THRESHOLD_OVERRIDE",
    ):
        monkeypatch.delenv(variable, raising=False)

    result = subprocess.run(
        [sys.executable, "scripts/verify_artifacts.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def _recompute_probabilities(checkpoint, graph):
    """Re-run the production forward pass over the committed graph.

    Training feeds the model neither ``graph.x`` (8 raw columns) nor the raw
    engineered features: it builds the 16 graph features, normalizes them over
    the train transaction mask, and only then runs the model. Reproducing the
    published metrics means reproducing those three steps in that order.
    """
    features = build_graph_features(graph)
    normalized, mean, std = normalize_features(
        features,
        graph.transaction_mask & graph.train_mask,
        unbiased=False,
    )

    assert mean.cpu().numpy() == pytest.approx(
        checkpoint["normalization_mean"].cpu().numpy(), abs=REPRODUCTION_TOLERANCE
    )
    assert std.cpu().numpy() == pytest.approx(
        checkpoint["normalization_std"].cpu().numpy(), abs=REPRODUCTION_TOLERANCE
    )

    model = FraudGraphSAGE(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        output_dim=2,
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(normalized, graph.edge_index)

    return torch.softmax(logits, dim=1)[:, 1]


def _assert_reproduces(recorded: float, recomputed: float, label: str) -> None:
    """Compare at the precision the registry actually commits.

    Most values are committed rounded to four decimals, so a strict 1e-6 check
    against them would fail on rounding rather than on drift. Values committed
    in full precision are held to ``REPRODUCTION_TOLERANCE``; rounded ones must
    reproduce at their recorded number of places.
    """
    if round(recorded, RECORDED_DECIMALS) == recorded:
        assert round(recomputed, RECORDED_DECIMALS) == recorded, (
            f"{label} does not reproduce: artifacts give {recomputed!r}, "
            f"registry records {recorded!r}"
        )
    else:
        assert recomputed == pytest.approx(recorded, abs=REPRODUCTION_TOLERANCE), (
            f"{label} drifted from the committed value: artifacts give "
            f"{recomputed!r}, registry records {recorded!r}"
        )


def test_shipped_artifacts_reproduce_the_committed_metrics(checkpoint, graph, registry_json):
    """The registry's published metrics must come out of the shipped artifacts.

    This is the check that makes every number in the README, runbook and model
    card falsifiable: if the checkpoint, the graph or the feature pipeline
    moves without re-baselining, the committed metrics stop reproducing here.
    """
    probabilities = _recompute_probabilities(checkpoint, graph)

    validation = calculate_split_metrics(
        graph.y[graph.val_mask].cpu().numpy(),
        probabilities[graph.val_mask].cpu().numpy(),
    )
    test = calculate_split_metrics(
        graph.y[graph.test_mask].cpu().numpy(),
        probabilities[graph.test_mask].cpu().numpy(),
    )

    recorded_validation = registry_json["validation_metrics"]
    recorded_test = registry_json["test_metrics"]

    threshold, validation_f1 = find_best_threshold(validation.y_true, validation.y_prob)

    assert threshold == pytest.approx(
        checkpoint["validation_threshold"], abs=REPRODUCTION_TOLERANCE
    )
    assert validation_f1 == pytest.approx(checkpoint["validation_f1"], abs=REPRODUCTION_TOLERANCE)
    assert threshold == pytest.approx(recorded_validation["threshold"], abs=REPRODUCTION_TOLERANCE)

    _assert_reproduces(recorded_validation["roc_auc"], validation.roc_auc, "validation roc_auc")
    _assert_reproduces(recorded_validation["pr_auc"], validation.pr_auc, "validation pr_auc")
    _assert_reproduces(recorded_validation["f1"], validation_f1, "validation f1")

    predictions = (test.y_prob >= threshold).astype(int)

    _assert_reproduces(recorded_test["roc_auc"], test.roc_auc, "test roc_auc")
    _assert_reproduces(recorded_test["pr_auc"], test.pr_auc, "test pr_auc")
    _assert_reproduces(
        recorded_test["precision"],
        float(precision_score(test.y_true, predictions, zero_division=0)),
        "test precision",
    )
    _assert_reproduces(
        recorded_test["recall"],
        float(recall_score(test.y_true, predictions, zero_division=0)),
        "test recall",
    )
    _assert_reproduces(
        recorded_test["f1"],
        float(f1_score(test.y_true, predictions, zero_division=0)),
        "test f1",
    )

    matrix = confusion_matrix(test.y_true, predictions)
    assert recorded_test["confusion_matrix"] == {
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
    }, "the committed confusion matrix no longer comes out of the artifacts"

    assert recorded_test["test_transaction_count"] == int(graph.test_mask.sum())
