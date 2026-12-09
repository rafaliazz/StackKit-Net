"""Clone StackRabbit at the pinned commit and build it with g++ (MinGW on Windows).

Engine dir: $STACKKIT_ENGINE_DIR, else <repo>/.engine. Builds into <engine>/build/:
live_game_server, speed_benchmark, generate_oracle, label_batch, afterstates, teacher_game,
student_game, oracle_reseed, hybrid_lookup and own_search (from engine_drivers/), the physics
library (physics.dll / libphysics.so, loaded by stackkit_net.physics), then writes
build/stackkit_stamp.txt with the commit.

Usage: uv run python scripts/build_engine.py [target ...]   (default: all targets)
Naming targets rebuilds only those (e.g. while other binaries are running and locked).
"""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stackkit_net.engine import ENGINE_COMMIT, ENGINE_REPO, EXE, engine_dir, stamp_path
from stackkit_net.physics import LIB

REPO = Path(__file__).resolve().parent.parent
SCOOP_MINGW = Path.home() / "scoop" / "apps" / "mingw" / "current" / "bin"


def run(*cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def find_gpp() -> str:
    gpp = shutil.which("g++") or shutil.which("g++", path=str(SCOOP_MINGW))
    if not gpp:
        sys.exit("g++ not found on PATH or in ~/scoop/apps/mingw/current/bin (scoop install mingw)")
    return gpp


def main():
    root = engine_dir()
    if not (root / ".git").exists():
        run("git", "clone", ENGINE_REPO, root)
    head = subprocess.run(
        ["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != ENGINE_COMMIT:
        run("git", "-C", root, "fetch", "origin")
        run("git", "-C", root, "checkout", "--detach", ENGINE_COMMIT)
    if subprocess.run(
        ["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip():
        sys.exit(f"{root} has local changes to tracked files; refusing to build")

    gpp = find_gpp()
    env = dict(os.environ, PATH=str(Path(gpp).parent) + os.pathsep + os.environ["PATH"])
    build = root / "build"
    build.mkdir(exist_ok=True)
    only = sys.argv[1:]
    if not only:
        stamp_path(root).unlink(missing_ok=True)  # no stamp while binaries are half-built

    flags = ["-O2", "-std=c++17", "-pthread"]
    win_sockets = []
    if sys.platform == "win32":
        # Windows' default 1 MB stack overflows generate_oracle's depth-2 search (segfault on
        # the first position); 16 MB per thread is enough (Linux defaults to 8 MB).
        flags.append("-Wl,--stack,16777216")
        win_sockets = ["-lws2_32"]
    targets = {
        "live_game_server": [root / "src/backend/live_game_server.cpp", *win_sockets],
        "speed_benchmark": [root / "src/benchmark/speed_benchmark.cpp"],
        "generate_oracle": [root / "src/benchmark/generate_oracle.cpp"],
        "label_batch": [
            f"-I{root / 'src'}",
            f'-DENGINE_COMMIT="{ENGINE_COMMIT}"',
            REPO / "engine_drivers/label_batch.cpp",
        ],
        "afterstates": [f"-I{root / 'src'}", REPO / "engine_drivers/afterstates.cpp"],
        "student_game": [f"-I{root / 'src'}", REPO / "engine_drivers/student_game.cpp"],
        "oracle_reseed": [f"-I{root / 'src'}", REPO / "engine_drivers/oracle_reseed.cpp"],
        "hybrid_lookup": [f"-I{root / 'src'}", REPO / "engine_drivers/hybrid_lookup.cpp"],
        "own_search": [f"-I{root / 'src'}", REPO / "engine_drivers/own_search.cpp"],
        # loaded into Python: everything static, so it cannot pick up another libstdc++
        "physics": [
            "-shared",
            "-static",
            "-fPIC",
            f"-I{root / 'src'}",
            REPO / "engine_drivers/physics.cpp",
        ],
        "teacher_game": [
            f"-I{root / 'src'}",
            f'-DENGINE_COMMIT="{ENGINE_COMMIT}"',
            REPO / "engine_drivers/teacher_game.cpp",
        ],
    }
    if unknown := set(only) - set(targets):
        sys.exit(f"unknown targets {sorted(unknown)}; choose from {sorted(targets)}")
    targets = {k: v for k, v in targets.items() if not only or k in only}
    with ThreadPoolExecutor() as pool:
        jobs = [
            pool.submit(
                run,
                gpp,
                *flags,
                "-o",
                build / (LIB if name == "physics" else name + EXE),
                *args,
                env=env,
            )
            for name, args in targets.items()
        ]
        for job in jobs:
            job.result()
    stamp_path(root).write_text(ENGINE_COMMIT + "\n")
    print(f"built StackRabbit {ENGINE_COMMIT} in {build}")


if __name__ == "__main__":
    main()
