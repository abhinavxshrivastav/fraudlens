"""Fail if the deployed image would be missing something it needs.

The failure this prevents
-------------------------
A deployed instance is built from the repository, not from this working tree.
Anything the service reads at runtime but nobody committed is simply absent
there -- and the absence is quiet. The image still builds, the container still
starts, ``/health`` still answers. It just boots with no model, no rule set and
no demo data, so the first visitor sees an empty dashboard rather than an error.

``artifacts/`` and ``data/`` are heavily git-ignored by design, which is exactly
the condition that makes this easy to get wrong.

What it checks
--------------
1. Every path the Dockerfile copies out of the build context is committed. The
   list is parsed from the Dockerfile's own ``COPY`` lines, so adding a ``COPY``
   extends this check automatically instead of silently escaping it.
2. Every runtime artefact below is committed. These are read by the service but
   never named in the Dockerfile -- it copies whole directories -- so they need
   stating explicitly.

Run locally, or in CI before the image is built::

    python scripts/check_deployable.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = "Dockerfile"

#: Needed to build the image, but not copied by the Dockerfile into itself.
BUILD_FILES = (DOCKERFILE, ".dockerignore")

#: Read at runtime, inside directories the Dockerfile copies wholesale. Without
#: these the service starts and serves nothing worth looking at.
RUNTIME_ARTEFACTS = (
    "config/rules.yaml",
    "artifacts/models/champion/model.joblib",
    "artifacts/models/champion/metadata.json",
    "artifacts/demo/test_scores.parquet",
    "artifacts/demo/replay.parquet",
    "artifacts/demo/warmup.parquet",
    "artifacts/demo/drift_reference.parquet",
)


def build_context_sources(dockerfile: Path) -> list[str]:
    """Paths the Dockerfile copies from the build context.

    ``COPY --from=<stage>`` reads from an earlier build stage rather than from
    the context, so those lines are skipped. The last argument of a ``COPY`` is
    the destination.
    """
    sources: list[str] = []
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0].upper() != "COPY":
            continue
        if any(part.startswith("--from") for part in parts[1:]):
            continue
        args = [part for part in parts[1:] if not part.startswith("--")]
        sources.extend(arg.rstrip("/") for arg in args[:-1])
    return sources


def tracked_files(paths: list[str]) -> list[str]:
    """Git-tracked files under ``paths``, as repository-relative POSIX paths."""
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell, no user input
        ["git", "ls-files", "-z", "--", *paths],  # noqa: S607 - git from PATH is intended
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return sorted(path for path in result.stdout.decode("utf-8").split("\0") if path)


def main() -> int:
    sources = build_context_sources(ROOT / DOCKERFILE)
    required = (*sources, *BUILD_FILES, *RUNTIME_ARTEFACTS)
    tracked = tracked_files([*sources, *BUILD_FILES])

    def covered(path: str) -> bool:
        return any(f == path or f.startswith(f"{path}/") for f in tracked)

    missing = [path for path in required if not covered(path)]
    if missing:
        print("Not committed, so a deployed instance would be broken:")
        for path in missing:
            exists = "exists locally but is untracked" if (ROOT / path).exists() else "missing"
            print(f"  {path}  ({exists})")
        return 1

    total = sum((ROOT / path).stat().st_size for path in tracked)
    print(f"Deployable: {len(tracked)} files committed, {total / 1e6:.2f} MB in the build context")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
