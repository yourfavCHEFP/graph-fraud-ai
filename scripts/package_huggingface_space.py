"""
scripts/package_huggingface_space.py

Assembles a self-contained Hugging Face Space folder from the single
authoritative `src/` package at deploy time, instead of keeping a
hand-maintained duplicate in git that silently drifts from the real one.

Phase 4 fixes (audit F-02):

* `src/config.py` is a MODULE, not a subpackage, so copying only the
  subpackage directories left the staged Space without the `Settings`
  import that `src/inference/artifacts.py` needs. It is now copied
  explicitly.
* The staged folder is import-checked by actually importing the packaged
  predictor from inside it, and then asked for one real prediction, so a
  missing module *or* a missing runtime artifact fails here rather than on
  the Space's first request.
* The closing note now lists the real runtime artifacts. Serving needs the
  precomputed probability payload, not the graph.
* The README front matter is checked for `sdk_version`, which the Space
  build requires and which is easy to lose when the README is rewritten.

Usage:
    python scripts/package_huggingface_space.py --output /tmp/hf-space-staging

Then push /tmp/hf-space-staging's contents to the HF Space git remote.
CI runs this script in the `quality` job, so a packaging break fails the PR.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.artifacts import (  # noqa: E402
    NODE_INDEX_MAP_RELATIVE,
    PROBABILITIES_RELATIVE,
    TRANSACTION_MASK_RELATIVE,
    is_lfs_pointer,
)

# Authoritative source directories this Space needs, copied verbatim --
# no hand-editing happens on the copies, so there's nothing to drift.
REQUIRED_SRC_SUBPACKAGES = [
    "src/graph",
    "src/models",
    "src/inference",
    "src/features",
    "src/explainability",
]

# Modules that live directly under src/ and are therefore not covered by the
# subpackage copies above. src/config.py defines Settings, which
# src/inference/artifacts.py imports.
REQUIRED_SRC_MODULES = [
    "src/config.py",
]

# Space-specific files that are NOT duplicates of anything -- these
# genuinely only make sense for this deployment target and stay
# hand-maintained in deployment/huggingface/.
SPACE_OWNED_FILES = [
    "deployment/huggingface/app.py",
    "deployment/huggingface/requirements.txt",
    "deployment/huggingface/README.md",
]

# The model registry is a build artifact, owned by models/registry/ at the
# repo root -- never by the Space folder.
REGISTRY_FILE = "models/registry/model_registry.json"

# What the Space must have pushed to it via git-lfs. The checkpoint path comes
# from the registry; these three are the precomputed serving payload.
SHIPPED_RUNTIME_ARTIFACTS = [
    PROBABILITIES_RELATIVE,
    TRANSACTION_MASK_RELATIVE,
    NODE_INDEX_MAP_RELATIVE,
]


# Artifacts the Space serves with but does not carry inside this folder: they
# reach the Space over git-lfs. The request smoke links them in for the length
# of the check and removes the links again, so the package stays free of them
# while the predictor is still exercised for real.
STAGED_SMOKE_LINKS = [
    "models/production/graphsage_improved.pt",
    *SHIPPED_RUNTIME_ARTIFACTS,
]

# The transaction the CI container job and the integration tests use: node 0 of
# the served mapping, so a broken mapping fails the check rather than a lucky id.
SMOKE_TRANSACTION_ID = 2987000

_STAGED_REQUEST = f"""
from src.inference.predictor import FraudPredictor

prediction = FraudPredictor.from_artifacts().predict_transaction({SMOKE_TRANSACTION_ID})
assert 0.0 <= prediction.fraud_probability <= 1.0, prediction
print(f"{{prediction.fraud_probability:.6f}} at threshold {{prediction.threshold}}")
"""


def _check_shipped_artifacts() -> None:
    """Refuse to package a Space that would start without usable artifacts."""
    for relative in SHIPPED_RUNTIME_ARTIFACTS:
        path = PROJECT_ROOT / relative
        if not path.exists():
            raise SystemExit(f"Missing runtime artifact: {relative}")
        if is_lfs_pointer(path):
            raise SystemExit(
                f"{relative} is a Git LFS pointer, not the real binary -- "
                f"run `git lfs pull` before packaging."
            )


def _check_staged_import(output_dir: Path) -> None:
    """Import the packaged predictor the way the Space will.

    The Space is a self-contained folder, so an import that resolves in the
    repo can still fail there. This runs inside the staging directory, where
    only packaged modules exist.
    """
    result = subprocess.run(
        [sys.executable, "-c", "from src.inference.predictor import FraudPredictor"],
        cwd=output_dir,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(
            "Packaged Space cannot import its own predictor -- a module was "
            "not copied:\n" + (result.stderr or "")[-2000:]
        )
    print("Staged import check: OK")


def _check_staged_serves_a_request(output_dir: Path) -> None:
    """Answer one real request from inside the staged package.

    The import check proves the folder can import its own code; it does not
    prove the Space can serve. Serving needs the runtime payload the Space
    receives over git-lfs, which is not part of the package, so those files are
    linked in for the duration of the check and removed afterwards.
    """
    linked: list[Path] = []
    try:
        for relative in STAGED_SMOKE_LINKS:
            source = PROJECT_ROOT / relative
            if not source.exists():
                raise SystemExit(f"Missing artifact for the staged request check: {relative}")
            link = output_dir / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(source)
            linked.append(link)

        result = subprocess.run(
            [sys.executable, "-c", _STAGED_REQUEST],
            cwd=output_dir,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise SystemExit(
                "Packaged Space cannot answer a request -- a module, the "
                "registry, or the runtime payload is missing from the staged "
                "folder:\n" + (result.stderr or "")[-2000:]
            )
        print(
            f"Staged request check: OK (transaction {SMOKE_TRANSACTION_ID} -> "
            f"{result.stdout.strip()})"
        )
    finally:
        for link in linked:
            link.unlink(missing_ok=True)
            for parent in link.parents:
                if parent == output_dir or not parent.is_dir() or any(parent.iterdir()):
                    break
                parent.rmdir()


def _check_readme(output_dir: Path) -> None:
    readme = output_dir / "README.md"
    text = readme.read_text()
    if "sdk_version:" not in text:
        print(
            "[WARNING] README.md front matter has no `sdk_version:` -- the "
            "Space build needs one (e.g. `sdk_version: 1.64.0` to match the "
            "pinned streamlit in requirements.txt)."
        )


def package(output_dir: Path):
    _check_shipped_artifacts()

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    for subpackage in REQUIRED_SRC_SUBPACKAGES:
        src = PROJECT_ROOT / subpackage
        if not src.exists():
            raise FileNotFoundError(f"Required source package missing: {src}")
        dst = output_dir / subpackage
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        print(f"Copied {subpackage}")

    # src/ needs its own __init__.py for the copied subpackages to import
    # as `src.models`, `src.inference`, etc. inside the staged Space.
    (output_dir / "src" / "__init__.py").touch()

    for module in REQUIRED_SRC_MODULES:
        src = PROJECT_ROOT / module
        if not src.exists():
            raise FileNotFoundError(f"Required source module missing: {src}")
        shutil.copy2(src, output_dir / module)
        print(f"Copied {module}")

    for space_file in SPACE_OWNED_FILES:
        src = PROJECT_ROOT / space_file
        if not src.exists():
            raise FileNotFoundError(f"Required Space file missing: {src}")
        dst = output_dir / src.name
        shutil.copy2(src, dst)
        print(f"Copied {space_file} -> {dst.relative_to(output_dir)}")

    registry_src = PROJECT_ROOT / REGISTRY_FILE
    if not registry_src.exists():
        raise SystemExit(
            f"{REGISTRY_FILE} not found -- the packaged Space will fail at "
            f"startup until the registry exists (regenerate it after retraining)."
        )
    registry_dst = output_dir / "models" / "registry" / "model_registry.json"
    registry_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(registry_src, registry_dst)
    print(f"Copied {REGISTRY_FILE}")

    _check_staged_import(output_dir)
    _check_staged_serves_a_request(output_dir)
    _check_readme(output_dir)

    print(f"\nHF Space package assembled at: {output_dir}")
    print(
        "NOTE: this does NOT include the checkpoint or the precomputed serving "
        "payload -- push these to the Space repo separately (git-lfs):\n"
        "  models/production/graphsage_improved.pt\n"
        + "\n".join(f"  {artifact}" for artifact in SHIPPED_RUNTIME_ARTIFACTS)
        + "\nThe graph (data/graph/*.pt) is NOT needed: the Space reads the "
        "precomputed probabilities, so it never loads or aggregates the graph."
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Directory to assemble the self-contained Space package into.",
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    package(args.output)
