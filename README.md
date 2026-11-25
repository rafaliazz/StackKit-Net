# StackKit-Net

A small neural network distilled from [StackRabbit](https://github.com/GregoryCannon/StackRabbit), the search-based classic Tetris AI: how much of a 160 ms playout search fits into a ~1 ms network, and can AlphaZero-style self-improvement push past it?

Status: pre-alpha. Not affiliated with StackRabbit or The Tetris Company.

## Development

Needs Python ≥ 3.11, [uv](https://docs.astral.sh/uv/), git and `g++` (C++17; on Windows MinGW via
`scoop install mingw`; the build script also looks in `~/scoop/apps/mingw/current/bin`).

```sh
uv sync
export STACKKIT_ENGINE_DIR=/c/Users/you/projects/stackkit-net/stackrabbit  # absolute path
uv run python scripts/build_engine.py   # clones StackRabbit at the pinned commit, builds it
uv run ruff check . && uv run pytest
```

The engine lives outside the repo. `STACKKIT_ENGINE_DIR` points at a StackRabbit clone, which
lets several worktrees share one build. If it is unset, the engine goes in `<repo>/.engine/`
(gitignored). `build_engine.py` clones the repo if missing, checks out the pinned commit, builds
`live_game_server`, `speed_benchmark`, `generate_oracle` and `label_batch` (from `engine_patches/`)
into `<engine>/build/`, and writes `build/stackkit_stamp.txt`. `stackkit_net.engine` refuses to
run if the stamp does not match the pinned commit. Tests marked `engine` are skipped when no build
exists; CI never builds the engine.

See [LICENSING.md](LICENSING.md) for StackRabbit's licence status.

## Oracle benchmark

```sh
uv run python -m stackkit_net.bench --agent depth0 --set standard   # or --set hard / both
uv run python -m stackkit_net.bench --agent mypkg.policy:agent --set both
```

Scores an agent (see `stackkit_net/bench/agent.py` for the interface) against StackRabbit's
published oracle positions, with the depth-0 and live StackRabbit baselines on the same
positions, and writes a JSON report to `runs/bench/`. The published oracle ratings come from
StackRabbit `677afdf`, not the pinned engine; every report says so. Equal-precision re-rating
of under-sampled choices is not available yet (`--rerate` is a no-op): such choices are
counted in `n_undersampled`.
