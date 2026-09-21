"""Publish the demo to a Hugging Face Space.

Why not ``git push``
--------------------
The usual way to deploy a Space from CI is to add it as a git remote and push.
That push is refused for this repository. Hugging Face rejects any push that
contains binary files not stored through its large-file backend, and it checks
every commit in the push, not just the latest one. The committed model and demo
bundle are binaries, so the history can never be pushed.

What this does instead
----------------------
It uploads a **snapshot** through the Hub API, which stores binaries correctly
on its own:

* Only the files the Docker build reads, taken from the Dockerfile's own
  ``COPY`` lines. There is one list of build inputs, so a new ``COPY`` cannot be
  missed here and break the Space build.
* Only files tracked by git, so a local run cannot publish scratch files.
* ``deploy/huggingface/README.md`` uploaded as the README, because Spaces reads
  its settings (SDK, port) from the README frontmatter.
* Stale files deleted in the same commit, so the Space stays an exact copy of
  the repository.

Usage::

    python scripts/deploy_space.py --dry-run
    HF_TOKEN=hf_... python scripts/deploy_space.py --space <user>/<space>

The token comes from the environment only. A command-line flag would leave it
in shell history and in the process list.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = "Dockerfile"
SPACE_CARD = "deploy/huggingface/README.md"

#: Needed by the Space but not copied by the Dockerfile itself.
BUILD_FILES = (DOCKERFILE, ".dockerignore")

#: Files the service reads at runtime without the Dockerfile naming them. If one
#: is missing the image still builds, then boots degraded: no model, no stream,
#: no simulator. Refusing to publish is better than a Space that starts but shows
#: nothing.
RUNTIME_ARTEFACTS = (
    "config/rules.yaml",
    "artifacts/models/champion/model.joblib",
    "artifacts/models/champion/metadata.json",
    "artifacts/demo/test_scores.parquet",
    "artifacts/demo/replay.parquet",
    "artifacts/demo/warmup.parquet",
    "artifacts/demo/drift_reference.parquet",
)

#: Remote files the Hub manages itself. `.gitattributes` holds the storage rules
#: the Hub applies to binaries, so the mirror must never delete it.
PRESERVED_REMOTE = frozenset({".gitattributes"})


def build_context_sources(dockerfile: Path) -> list[str]:
    """Paths the Dockerfile copies from the build context.

    ``COPY --from=<stage>`` reads from an earlier build stage, not from the
    context, so those lines are skipped. The last argument of a ``COPY`` is the
    destination.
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


def collect() -> dict[str, Path]:
    """Map each path in the Space to the local file it comes from.

    Raises ``SystemExit`` if a build input or runtime artefact is not committed.
    Publishing anyway would give a Space that fails to build or boots empty.
    """
    sources = build_context_sources(ROOT / DOCKERFILE)
    tracked = tracked_files([*sources, *BUILD_FILES])

    def covered(path: str) -> bool:
        return any(f == path or f.startswith(f"{path}/") for f in tracked)

    missing = [p for p in (*sources, *BUILD_FILES, *RUNTIME_ARTEFACTS) if not covered(p)]
    if missing:
        listed = "\n  ".join(missing)
        sys.exit(f"Not committed, so the Space would be broken:\n  {listed}")

    files = {path: ROOT / path for path in tracked}
    # The Space card goes in as the README; the repository README stays on GitHub.
    files["README.md"] = ROOT / SPACE_CARD
    return files


def publish(space_id: str, files: dict[str, Path], token: str, message: str) -> str:
    """Upload ``files`` as one commit and delete anything stale. Returns the commit URL."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi(token=token)
    # Creates the Space on the first deploy; does nothing after that.
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)

    remote = set(api.list_repo_files(space_id, repo_type="space"))
    stale = sorted(remote - files.keys() - PRESERVED_REMOTE)

    adds = [
        CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(src))
        for dest, src in sorted(files.items())
    ]
    deletes = [CommitOperationDelete(path_in_repo=path) for path in stale]
    commit = api.create_commit(
        repo_id=space_id,
        repo_type="space",
        operations=[*adds, *deletes],
        commit_message=message,
    )
    if stale:
        print(f"Removed {len(stale)} stale file(s): {', '.join(stale)}")
    return str(commit.commit_url)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--space", help="Space id, e.g. <user>/fraudlens")
    parser.add_argument("--message", default="Deploy from GitHub", help="Hub commit message")
    parser.add_argument(
        "--dry-run", action="store_true", help="list what would be published and exit"
    )
    args = parser.parse_args(argv)

    files = collect()
    total = sum(path.stat().st_size for path in files.values())
    print(f"{len(files)} files, {total / 1e6:.2f} MB")

    if args.dry_run:
        for dest, src in sorted(files.items()):
            print(f"  {src.stat().st_size / 1e6:8.3f} MB  {dest}")
        return 0

    if not args.space:
        parser.error("--space is required unless --dry-run is given")
    token = os.environ.get("HF_TOKEN")
    if not token:
        parser.error("set HF_TOKEN in the environment (a token with write access)")

    url = publish(args.space, files, token, args.message)
    print(f"Published {args.space}: {url}")
    print(f"The Space rebuilds now: https://huggingface.co/spaces/{args.space}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
