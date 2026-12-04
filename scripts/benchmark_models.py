"""Benchmark GCN, GAT and GraphSAGE on the current feature pipeline.

The model-selection report under `reports/` was produced before the
column-alignment fix and the chronological `TransactionDT` split, so its
GCN/GAT rows were never comparable to the shipped GraphSAGE checkpoint. This
script retrains the architectures on the *current* pipeline under one protocol
and writes the comparison the report should be quoting.

Protocol, copied from `src/models/train_graphsage_improved.py` so the numbers
land in the same space as the registry:

* features: `build_graph_features`, then `normalize_features` over the train
  transaction mask;
* Adam(lr=5e-4, weight_decay=5e-4), CrossEntropyLoss with the fraud class
  weighted 5.0, full-batch training on the train mask;
* early stopping on validation PR-AUC, patience 15, at most 100 epochs;
* the decision threshold is chosen on validation and applied unchanged to test.

Each architecture keeps the hidden size its class defines (GraphSAGE and GCN
64, GAT 32 with two heads), so this compares the models as the repository
defines them rather than three copies of one shape.

`GraphSAGE` is included as the reference: its retrained numbers should land
close to the registry's, which is what makes the GCN/GAT rows credible.

Usage:
    python scripts/benchmark_models.py --probe          # seconds per epoch only
    python scripts/benchmark_models.py                  # full benchmark
    python scripts/benchmark_models.py --models GCN GAT # a subset
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings  # noqa: E402
from src.features.graph_features import build_graph_features  # noqa: E402
from src.models.gnn_model import FraudGAT, FraudGCN, FraudGraphSAGE  # noqa: E402
from src.models.train_graphsage_improved import (  # noqa: E402
    FEATURE_PIPELINE_VERSION,
)
from src.training.metrics import calculate_split_metrics  # noqa: E402
from src.training.normalization import normalize_features  # noqa: E402
from src.training.reproducibility import set_seed  # noqa: E402
from src.training.thresholds import find_best_threshold  # noqa: E402

SEED = 42
DROPOUT = 0.3
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0005
FRAUD_CLASS_WEIGHT = 5.0
EPOCHS = 100
PATIENCE = 15
SPLIT_STRATEGY = "chronological-transactiondt-70-15-15"

MODELS = {
    "GraphSAGE": FraudGraphSAGE,
    "GCN": FraudGCN,
    "GAT": FraudGAT,
}

CSV_COLUMNS = [
    "model",
    "roc_auc",
    "pr_auc",
    "precision",
    "recall",
    "f1",
    "threshold",
    "best_epoch",
    "split_strategy",
    "feature_pipeline_version",
]


def load_benchmark_graph():
    """Load the canonical graph with the features training actually feeds."""
    settings = Settings.from_env()
    graph_path = settings.graph_path
    if not graph_path.exists():
        raise SystemExit(f"Graph not found: {graph_path} -- run `make graph-pkl` first.")

    graph = torch.load(graph_path, map_location="cpu", weights_only=False)

    features = build_graph_features(graph)
    normalized, _, _ = normalize_features(
        features,
        graph.transaction_mask & graph.train_mask,
        unbiased=False,
    )
    graph.x = normalized
    return graph


def evaluate_split(model, graph, mask):
    model.eval()
    with torch.no_grad():
        logits = model(graph.x, graph.edge_index)
        probabilities = torch.softmax(logits, dim=1)[:, 1]
    return calculate_split_metrics(
        graph.y[mask].cpu().numpy(),
        probabilities[mask].cpu().numpy(),
    )


def train_architecture(name, graph, epochs, patience, probe=False):
    """Train one architecture under the shared protocol and score it on test."""
    set_seed(SEED, deterministic=True)

    model = MODELS[name](input_dim=graph.x.shape[1], dropout=DROPOUT)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, FRAUD_CLASS_WEIGHT], dtype=torch.float)
    )

    best_pr_auc = -1.0
    best_epoch = 0
    best_state = None
    patience_counter = 0
    seconds_per_epoch = []

    for epoch in range(epochs):
        started = time.perf_counter()

        model.train()
        optimizer.zero_grad()
        output = model(graph.x, graph.edge_index)
        loss = criterion(output[graph.train_mask], graph.y[graph.train_mask])
        loss.backward()
        optimizer.step()

        validation = evaluate_split(model, graph, graph.val_mask)

        seconds_per_epoch.append(time.perf_counter() - started)

        if validation.pr_auc > best_pr_auc:
            best_pr_auc = validation.pr_auc
            best_epoch = epoch
            patience_counter = 0
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == epochs - 1:
            print(
                f"[{name}] epoch {epoch:03d} | loss {loss.item():.4f} | "
                f"val PR {validation.pr_auc:.4f} | "
                f"patience {patience_counter}/{patience} | "
                f"{seconds_per_epoch[-1]:.1f}s",
                flush=True,
            )

        if probe and epoch >= 1:
            return {"model": name, "seconds_per_epoch": sum(seconds_per_epoch) / 2}

        if patience_counter >= patience:
            print(f"[{name}] early stop at epoch {epoch}", flush=True)
            break

    if best_state is None:
        raise RuntimeError(f"{name} produced no checkpoint")

    model.load_state_dict(best_state)

    validation = evaluate_split(model, graph, graph.val_mask)
    threshold, validation_f1 = find_best_threshold(validation.y_true, validation.y_prob)

    test = evaluate_split(model, graph, graph.test_mask)
    predictions = (test.y_prob >= threshold).astype(int)
    matrix = confusion_matrix(test.y_true, predictions)

    return {
        "model": name,
        "roc_auc": test.roc_auc,
        "pr_auc": test.pr_auc,
        "precision": float(precision_score(test.y_true, predictions, zero_division=0)),
        "recall": float(recall_score(test.y_true, predictions, zero_division=0)),
        "f1": float(f1_score(test.y_true, predictions, zero_division=0)),
        "threshold": threshold,
        "best_epoch": best_epoch,
        "validation_roc_auc": validation.roc_auc,
        "validation_pr_auc": validation.pr_auc,
        "validation_f1": validation_f1,
        "confusion_matrix": {
            "tn": int(matrix[0, 0]),
            "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]),
            "tp": int(matrix[1, 1]),
        },
        "seconds_per_epoch": sum(seconds_per_epoch) / len(seconds_per_epoch),
        "epochs_run": len(seconds_per_epoch),
        "split_strategy": SPLIT_STRATEGY,
        "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
    }


def _format_value(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_csv(results, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(CSV_COLUMNS)]
    for result in results:
        lines.append(",".join(_format_value(result[column]) for column in CSV_COLUMNS))
    destination.write_text("\n".join(lines) + "\n")


def format_table(results) -> str:
    header = (
        "| Model | Test ROC-AUC | Test PR-AUC | Precision | Recall | F1 | "
        "Val PR-AUC | Test threshold | Best epoch |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    rows = [
        f"| {r['model']} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | "
        f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
        f"{r['validation_pr_auc']:.4f} | {r['threshold']:.3f} | "
        f"{r['best_epoch']} |"
        for r in results
    ]
    return header + "\n".join(rows) + "\n"


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODELS),
        default=sorted(MODELS),
        help="Architectures to train (default: all three).",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Run two epochs per model and report seconds per epoch.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports" / "gnn_benchmark_results.csv",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()

    graph = load_benchmark_graph()
    print(f"Graph: {graph.num_nodes:,} nodes, {graph.edge_index.shape[1]:,} edges")
    print(f"Features: {graph.x.shape[1]} columns")

    results = []
    for name in args.models:
        print(f"\n=== {name} ===", flush=True)
        results.append(
            train_architecture(
                name,
                graph,
                epochs=args.epochs,
                patience=args.patience,
                probe=args.probe,
            )
        )

    if args.probe:
        for result in results:
            print(f"{result['model']}: {result['seconds_per_epoch']:.2f}s/epoch")
        return

    print("\n" + format_table(results))

    write_csv(results, args.output)
    print(f"Wrote {args.output}")

    for result in results:
        print(
            f"{result['model']}: {result['epochs_run']} epochs, "
            f"{result['seconds_per_epoch']:.1f}s/epoch, "
            f"confusion {result['confusion_matrix']}"
        )


if __name__ == "__main__":
    main()
