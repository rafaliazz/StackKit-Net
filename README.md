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
`live_game_server`, `speed_benchmark`, `generate_oracle` and `label_batch` (from `engine_drivers/`)
into `<engine>/build/`, and writes `build/stackkit_stamp.txt`. `stackkit_net.engine` refuses to
run if the stamp does not match the pinned commit. Tests marked `engine` are skipped when no build
exists; CI never builds the engine.

### Oracle in Docker

The MinGW build of `generate_oracle` segfaults at random, so oracle ratings come from a Linux
build in Docker. The image clones StackRabbit at the pinned commit and builds `generate_oracle`
with `scripts/build_engine.py` inside the container. Nothing is written to the shared clone.

```sh
docker build -f docker/oracle.Dockerfile -t stackkit-oracle .
uv run python -m stackkit_net.engine.oracle positions.jsonl oracle.jsonl --workers 12
```

The input uses StackRabbit's benchmark format: a header line, then one line per position with an
explicit `index`. The output follows StackRabbit's `src/benchmark/oracle_format.md`, and its header
records the full pinned commit. Each position runs in its own container, so one job uses one
core. `--workers` defaults to all cores. Position lines are appended in completion order. If you
re-run with the same output, positions already done are skipped, so an interrupted run resumes.
The run refuses output from another engine commit. A failed or timed-out job (`--timeout`,
default 3600 s) is retried once. If it fails again it is logged to `oracle.jsonl.failed.jsonl`,
the run exits 1, and the next run tries it again. Tests marked `docker` are skipped unless the
`stackkit-oracle` image exists. The comparison test also needs `STACKKIT_ENGINE_DIR`.

A position line may carry its own `timeline` (overrides the header's); input fields the engine
does not echo (our `source`, `seed`, `move` tags) are appended to its oracle line.
`--sequence-seed S` rates on independent playout sequences instead of the canonical batches
(`engine_drivers/oracle_reseed.cpp`: `generate_oracle` unchanged, with fresh sequence batches
drawn from StackRabbit's transition table by `mt19937(S)`), for the oracle self-agreement ceiling.

### Extended oracle set

`stackkit_net.bench.extended sample` draws held-out positions (2/3 from new teacher games, 1/3
from student games), checks their game seeds against every training dataset, and writes them
once, in a fixed random order, as `positions.jsonl` (+ `.sha256`) and batches of 200.
`scripts/oracle_ext_chain.ps1` runs the whole build detached and resumably: positions, pilot
batch, ceiling run and report (`extended ceiling`), batches 2..10, and StackRabbit's 400
published positions re-rated at the pin. `python -m stackkit_net.bench --set all --published DIR
--extended DIR` scores against those files.

See [LICENSING.md](LICENSING.md) for StackRabbit's licence status.

## Training data (teacher games + labels)

`stackkit_net.data.generate` plays seeded games with StackRabbit as the teacher
(`engine_drivers/teacher_game.cpp`, built by `build_engine.py`; live config 400 × 6, breadth 12)
and labels every 8th position, plus each topped-out position, with `GET_LOCK_VALUE_LOOKUP` at
400 × 6 and full breadth 1156, so every legal placement gets a playout rating. Pieces come from
StackRabbit's NES transition table drawn from `mt19937(seed)`, so a seed replays the same game.

```sh
uv run python -m stackkit_net.data.generate ../data/v1 --workers 11   # start, or resume
uv run python -m stackkit_net.data.generate ../data/v1 --status       # positions per level/timeline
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
  `stackkit_net.data.generate.read_records(dir)` reads them all and skips a record cut off by a kill.
- **Records:** game seed, start level, move index, board, level, lines, current and next piece,
  timeline, the teacher's move, engine commit, request type, search params, `terminal`
  (no legal placement, empty ratings), `hard` (lookup failed; only the teacher move is known)
  and `ratings` keyed `rot|x|y`.
- **Shares:** games go to the (start level, timeline) cell furthest below its share of
  positions, so a prefix of the run already has the configured mix.
- A crashing engine is logged and the game retried from its last record, up to 3 times.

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

## Stage 2 (expert iteration with a Gumbel search)

`python -m stackkit_net.stage2 {gate,init,selfplay,train,eval,promote,table}` (see its `--help`).
`gate` checks the self-improvement entry gate on a `--set all` bench report plus paired games
and exits 1 when it is not met (`--waive regret` is explicit and recorded). `init` turns a stage-1
checkpoint into a stage-2 net: a reward head (lines cleared by a placement, scored in NES points)
and a value head on h-rescaled discounted NES points. The search (`stage2/gumbel.py`) has decision,
afterstate and chance nodes (StackRabbit's piece-transition table), backs up `r + gamma V`, and
improves the policy with Gumbel top-m sampling, sequential halving and completed Q. Self-play
games run through `student_game`, many at once, with one batched network call per search step.
A new network replaces the best only if it is non-inferior, 1-ply and with search, on the
extended set's paired regret and on the 150 held-out games (`stage2/gate.py`).

### Asynchronous pipeline (actors, learner, evaluator)

`python -m stackkit_net.stage2.pipeline start runs/stage2-async` starts a detached supervisor
(WMI `Win32_Process.Create`, so it survives the shell) that runs self-play actors, one
continuous learner and a background evaluator, all on one GPU with capped CUDA memory. The
configuration is `ROOT/config.json` (created from `DEFAULTS` on the first start; `--set key=json`
changes a value). Actors reload the newest learner checkpoint before every new game and write
games to `ROOT/replay`; the learner trains on the newest `window_games` games plus the decaying
Kickstarting term and saves `ROOT/ckpt/step-N.pt` every `ckpt_every` steps; the evaluator
evaluates the newest checkpoint on the oracle sets and 300 held-out seeds and promotes it only
when it is non-inferior to the best **with search** (1-ply is reported, not decisive).
`ROOT/progress.md` and `progress.jsonl` record throughput and every evaluation;
`python -m stackkit_net.stage2.pipeline status ROOT` prints the current state.
Stop: create `ROOT/STOP`. Resume (also after a reboot): the same `start` command.

## StackRabbit + network hybrid

`stackkit_net.hybrid.Hybrid(checkpoint, leaf_mix=1.0)` is live StackRabbit (400 × 6, breadth 12)
with one change: the final board of each normal playout is scored by the network's stage-1 value
head (on StackRabbit's rating scale) instead of StackRabbit's fast eval. The search runs in
`engine_drivers/hybrid_lookup.cpp` against the unmodified engine and emits the leaves; Python
scores all leaves of a move in one batch and redoes StackRabbit's aggregation in float32. Moves
inside a playout, deaths, killscreen early evaluations and unplayed pairs are StackRabbit's own.
Leaf score = `leaf_mix` × V + (1 − `leaf_mix`) × fast eval; with `leaf_mix=0` the ratings equal
`label_batch`'s exactly (`tests/test_hybrid.py`, golden test). The object is a benchmark agent
(callable) and a game agent (`evaluate`), and `stats` holds the cost split (C++ search, pipe and
parse, network). A CPU network is too slow for games (about 3 s per move for 4,800 leaves);
use CUDA.

## Own search (every judgement learned)

`stackkit_net.own_search.OwnSearch(checkpoint, rollout)` is an AlphaGo-style replacement for
StackRabbit's search harness. The owner prefers learned judgements to hand-made ones. StackRabbit
supplies only the rules: legal placements, line clears and levels (`engine_drivers/own_search.cpp`
against the unmodified engine).

- **Shortlist:** the policy head picks the 12 (current, next) pairs by joint log-probability.
  The second placement's logits are averaged over the unknown following piece (NES transition
  table). At most 3 pairs share a first placement.
- **Sequences:** 400 sequences of 6 pieces are sampled from StackRabbit's transition table by our
  own sampler, seeded per position, so a position always gets the same ratings.
- **Playout moves:** a fast learned rollout policy in C++. Rollout (A) is linear, per gravity
  band, on the 9 Dellacherie–Thiery features plus lines cleared. The features are fixed
  (hand-picked); the weights are learned (listwise KL to the teacher,
  `python -m stackkit_net.own_search train-rollout OUT.txt --packed DIR ...`). Rollout (B)
  (`--kind nnue`) has no hand-picked features: a tiny network, 200 afterstate cells plus lines
  cleared and band, then 64 ReLU units, then a score; its first layer is updated incrementally. It is trained the same way, and the
  driver reads either kind from the weights file's header. Version 2 (`own-rollout nnue 2`) adds
  per-column heights and hole counts (input descriptions the owner approved; weights stay
  learned) and the next piece, a wide incrementally updated accumulator and an optional middle
  layer. `python -m stackkit_net.rollout train/table` trains on all teacher data, streamed one
  chunk at a time, distilling the big networks' policy (`--ens`), and compares rollouts on one
  validation set.
- **Leaves:** the value head, batched, as in the hybrid. No fast-eval mix.

Two things still come from StackRabbit:
- Rewards are StackRabbit's line-clear factors (with its death value): they define the rating
  scale the value head was trained on. Learned rewards need a value head on another scale, such
  as stage 2's NES points.
- There are no killscreen early evaluations; every playout runs to its full length or a death.

Test switches (`rollout="sr"`, `shortlist="sr"`, `sequences="canonical"`) put StackRabbit's
judgements back in. With all three, the driver reproduces `hybrid_lookup`
(`tests/test_own_search.py`). The only exception is playouts that StackRabbit stops early at a
killscreen transition.
