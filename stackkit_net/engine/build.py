"""The pinned StackRabbit build: commit, engine dir, and the stamp check binaries go through.

Engine dir: $STACKKIT_ENGINE_DIR, else <repo>/.engine. Built by scripts/build_engine.py.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENGINE_COMMIT = "e173f46ef022223f0314264302db43cdb9a31763"
ENGINE_REPO = "https://github.com/GregoryCannon/StackRabbit.git"
EXE = ".exe" if sys.platform == "win32" else ""


class EngineError(RuntimeError):
    pass


def engine_dir() -> Path:
    env = os.environ.get("STACKKIT_ENGINE_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[2] / ".engine"


def stamp_path(root: Path | None = None) -> Path:
    return (root or engine_dir()) / "build" / "stackkit_stamp.txt"


def binary(name: str, root: Path | None = None) -> Path:
    """Path to a built engine binary, after checking the stamp matches the pin."""
    root = root or engine_dir()
    stamp = stamp_path(root)
    if not stamp.exists():
        raise EngineError(f"no engine build at {root}; run scripts/build_engine.py")
    built = stamp.read_text().strip()
    if built != ENGINE_COMMIT:
        raise EngineError(
            f"engine at {root} was built from {built}, pinned commit is {ENGINE_COMMIT}"
        )
    path = root / "build" / (name + EXE)
    if not path.exists():
        raise EngineError(f"missing engine binary {path}; run scripts/build_engine.py")
    return path
