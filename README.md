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

## Training data (teacher games + labels)

`stackkit_net.generate` plays seeded games with StackRabbit as the teacher
(`engine_patches/teacher_game.cpp`, built by `build_engine.py`; live config 400 × 6, breadth 12)
and labels every 8th position, plus each topped-out position, with `GET_LOCK_VALUE_LOOKUP` at
400 × 6 and full breadth 1156, so every legal placement gets a playout rating. Pieces come from
StackRabbit's NES transition table drawn from `mt19937(seed)`, so a seed replays the same game.

```sh
uv run python -m stackkit_net.generate ../data/v1 --workers 11   # start, or resume
uv run python -m stackkit_net.generate ../data/v1 --status       # positions per level/timeline
```

The first run writes `config.json` (target, level and timeline shares, spacing, game cap, seed
base, teacher and label search, engine commit) from `DEFAULT_CONFIG`; later runs read it and
refuse a different engine commit. To change the config, use a new directory.

- **Resume:** rerun the same command after a kill or reboot. Finished games (`games-*.jsonl`)
  are skipped; an unfinished game replays and labels only moves after its last written record,
  so no position is written twice. Stop with `taskkill /PID <pid> /T /F` (kills the engine
  children too).
- **Files:** each run writes its own `labels-<session>-w<NN>.jsonl.gz` per worker, gzip-flushed
  after every record, so all files are readable while the run is going.
  `stackkit_net.generate.read_records(dir)` reads them all and skips a record cut off by a kill.
- **Records:** game seed, start level, move index, board, level, lines, current and next piece,
  timeline, the teacher's move, engine commit, request type, search params, `terminal`
  (no legal placement, empty ratings), `hard` (lookup failed; only the teacher move is known)
  and `ratings` keyed `rot|x|y`.
- **Shares:** games go to the (start level, timeline) cell furthest below its share of
  positions, so a prefix of the run already has the configured mix.
- A crashing engine is logged and the game retried from its last record, up to 3 times.
