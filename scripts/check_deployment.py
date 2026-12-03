"""Validate production deployment prerequisites.

This exits non-zero on a missing SOURCE FILE, a missing artifact, or an
artifact that is only a Git LFS pointer -- so it can gate a CI job or a
`docker build` instead of printing a warning nobody reads.

It checks exactly what the service loads: the checkpoint plus the
precomputed probability payload (see `RUNTIME_ARTIFACTS` in
`src/inference/artifacts.py`). The graph is a training and verification
input -- serving never reads it -- so it is deliberately absent here, and
an image can be built from a clone that never ran `git lfs pull`.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.inference.artifacts import RUNTIME_ARTIFACTS, resolve_artifact_paths  # noqa: E402
from src.inference.contracts import RegistryDocument  # noqa: E402

REQUIRED_SOURCE_FILES = [
    "README.md",
    "Dockerfile",
    "docker-compose.yml",
    "requirements.txt",
    ".env.example",
    "deployment/fastapi/app.py",
    "deployment/fastapi/routes/predict.py",
    "deployment/fastapi/security.py",
    "src/inference/predictor.py",
    "models/registry/model_registry.json",
]

_LFS_POINTER_SIGNATURE = b"version https://git-lfs.github.com/spec/v1"


def _artifact_status(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    with open(path, "rb") as f:
        header = f.read(len(_LFS_POINTER_SIGNATURE))
    if header == _LFS_POINTER_SIGNATURE:
        return "LFS_POINTER"
    return "PRESENT"


def main():
    ok = True

    print("Graph Fraud AI deployment audit")
    print("=" * 40)

    missing_source = [p for p in REQUIRED_SOURCE_FILES if not (ROOT / p).exists()]
    print(f"Required source files: {'OK' if not missing_source else 'MISSING'}")
    if missing_source:
        ok = False
        for item in missing_source:
            print(f"  - {item}")

    settings = Settings.from_env(base_dir=ROOT)
    registry_path = settings.model_registry_path
    if not registry_path.exists():
        print("Registry: MISSING -- cannot check artifact paths.")
        raise SystemExit(1)

    registry = RegistryDocument.model_validate_json(registry_path.read_text())

    # Same resolution as src/inference/predictor.py: one map, no drift.
    paths = resolve_artifact_paths(settings, registry)

    print(f"Champion: {registry.production_model.name}")

    for label in RUNTIME_ARTIFACTS:
        artifact_path = paths[label]
        status = _artifact_status(artifact_path)
        print(f"{label} artifact ({artifact_path}): {status}")
        if status == "MISSING":
            print(f"  [FAIL] {label} artifact is missing.")
            ok = False
        elif status == "LFS_POINTER":
            print(
                f"  [FAIL] {label} artifact is a Git LFS POINTER FILE, not the real "
                f"binary -- git-lfs did not fetch real content in this environment."
            )
            ok = False

    if registry.deployment_ready is False:
        print(
            "  [WARNING] Registry declares deployment_ready=false: "
            f"{registry.deployment_note or '(no note)'}"
        )

    if not ok:
        print("\nDeployment audit FAILED.")
        raise SystemExit(1)

    print("\nDeployment audit passed.")


if __name__ == "__main__":
    main()
