"""Improving the StackRabbit + network hybrid: leaf DAgger and hybrid expert iteration
(openspec change hybrid-improve).

  python -m stackkit_net.hybrid_improve selfplay OUT --checkpoint CKPT --mode leaves|ratings
         --seed-base S --target N --round R [--every K] [--top 3] [--random 1] [--threads 6]
         [--max-moves 1500]
      Hybrid games on fresh seeds: one thread per game, all sharing one network (GPU). Start cells
      cycle by seed (stage2.play.start_cell). A game's records are written when it ends, after
      its games-*.jsonl line; a rerun skips finished games, so nothing is written twice.
      leaves:  every K-th move, the `top` playout leaves whose value disagrees most with
               StackRabbit's fast eval (|residual| of a linear fit of value on fast eval within
               that search) plus `random` others, as stackkit_net.data.dagger queries
               (queries-*.jsonl.gz): the board before the leaf's last placement, its piece as the
               current piece, the sequence's next piece. `dagger label OUT` labels them.
      ratings: every K-th position, labelled with the hybrid's ratings of the placements it
               played out (labels-*.jsonl.gz in generate.py's record format; pack it directly).
  ... games OUT.jsonl --checkpoint CKPT [--n 60] [--threads 6] [--max-moves 3000] [--budget-h 8]
      The first n held-out seeds (stage2.play.HELD_OUT), resumable by seed, with lines29/moves29.
  ... value-check OUT.json --packed DIR [--packed DIR] --checkpoint NAME=CKPT [...]
  ... gate-positions OUT.json NEW_BENCH.json REF_BENCH.json --ref-spec SPEC
  ... gate-games OUT.json NEW.jsonl REF.jsonl [LIVE.jsonl]
  ... promote ROOT NAME        iteration NAME vs ROOT/best.json (updates it on a pass)
  ... leaf ROOT                step 1, every sub-step
  ... iterate ROOT K           step 2, iteration K
  ... report ROOT              ROOT/report.md

leaf / iterate run their sub-steps as child processes, skip steps with a ROOT/done/<step> marker,
check exit codes and expected outputs, and log to ROOT/logs/<step>.log. Paths in
ROOT/config.json (written from DEFAULTS on the first run) are relative to the orchestrator dir,
ROOT/../.. . The hybrid's bench agent is `stackkit_net.hybrid_improve:bench_agent()` with the
checkpoint in $STACKKIT_HYBRID_CKPT.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from stackkit_net import engine
from stackkit_net.bench import stats
from stackkit_net.data.generate import DEFAULT_CONFIG, hold, read_jsonl, read_records
from stackkit_net.hybrid import Hybrid, played_keys

MODULE = "stackkit_net.hybrid_improve"  # subprocess entry point; __name__ is "__main__" under -m

AGENT = "stackkit_net.hybrid_improve:bench_agent()"
SEED_SPAN = 100_000  # seeds per self-play run: [seed_base, seed_base + SEED_SPAN)
ALPHA = 0.05
NEVER = {
    "dagger_round": 0,
    "query_rule": {"every": 10**9, "margin_below": -1, "height_at_least": 99},
}
DEFAULTS = {
    "init": "runs/full1m/distill-a10-s0/best.pt",
    "ens": "data/packed/ens-targets/full1m-ens3.npz",
    "teacher": ["data/packed/v1-1m", "data/packed/dagger-r1", "data/packed/dagger-r2"],
    "anchor": ["data/packed/v1-sub120k"],
    "ref_bench": "runs/hybrid/bench-a1.json",
    "ref_spec": "hybrid_agents:a1()",
    "ref_games": "runs/hybrid/games-hybrid-3000.jsonl",
    "live_games": "runs/hybrid/games-live-3000.jsonl",
    "published": "data/oracle-ext/published-e173f46",
    "extended": "data/oracle-ext/oracle",
    # Fresh seeds, unused by any data or evaluation: teacher 1M+, DAgger and held-out 2.0-2.2M,
    # extended set 5M/6M, stage 2 7M, 8M and 9.1M+, c128-search 9.5M.
    "leaf": {"seed_base": 9_700_000, "round": 11, "target": 50_000, "every": 4, "top": 3,
             "random": 1, "max_moves": 1500, "label_workers": 12},
    "xit": {"seed_base": 9_800_000, "round": 20, "target": 32_000, "every": 2,
            "max_moves": 1500, "iterations": 2},
    "train": {"epochs": 3, "lr": 5e-4, "batch": 192},
    "threads": 6,
    "games": {"n": 60, "max_moves": 3000, "budget_h": 8},
}  # fmt: skip


def np_item(o):
    """json.dumps default for numpy scalars (np.bool_ is not JSON serializable)."""
    return o.item()


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


# --- leaves ------------------------------------------------------------------------------------


def shape(rows) -> frozenset:
    """Cells of a piece (10-bit rows, bit 9 = column 0), shifted to its top-left corner."""
    cells = [(r, c) for r, row in enumerate(rows) for c in range(10) if row >> (9 - c) & 1]
    r0, c0 = min(r for r, _ in cells), min(c for _, c in cells)
    return frozenset((r - r0, c - c0) for r, c in cells)


def piece_shapes() -> dict:
    """shape -> StackRabbit piece index, from every placement of each piece on an empty board."""
    table = {}
    with engine.Afterstates() as af:
        for p in range(7):
            for c in af("0" * 200, 18, 0, p, "X....."):
                if table.setdefault(shape(c[3]), p) != p:
                    raise engine.EngineError("two pieces share a shape")
    return table


def select_leaves(fe, v, rng, top: int, rand: int) -> list[tuple[int, str, float]]:
    """[(leaf index, "top" | "random", |residual|)]: the `top` leaves with the largest |v - fit|
    (least-squares line of v on fe over this search's leaves, so offset and scale differences do
    not count as disagreement), then `rand` uniform draws among the others."""
    if not len(v):
        return []
    fe, v = np.asarray(fe, np.float64), np.asarray(v, np.float64)
    fit = np.polyval(np.polyfit(fe, v, 1), fe) if np.ptp(fe) > 0 else np.full(len(v), v.mean())
    gap = np.abs(v - fit)
    order = np.argsort(-gap, kind="stable")
    rest = order[top:]
    pick = rng.choice(rest, min(rand, len(rest)), replace=False) if len(rest) else []
    top_ = [(int(i), "top", float(gap[i])) for i in order[:top]]
    return top_ + [(int(i), "random", float(gap[i])) for i in pick]


def leaf_position(rec: dict, i: int, shapes: dict) -> dict:
    """Leaf i of a hybrid_lookup record as a position: the board before its last placement, that
    placement's piece as current, the sequence's next piece, level and lines before the move."""
    level, lines, nxt, _, _ = rec["meta"][5 * i : 5 * i + 5]
    rows = rec["rows"][44 * i : 44 * i + 44]
    board = "".join(f"{r:010b}" for r in rows[:20])
    return {"board": board, "level": level, "lines": lines,
            "curPiece": shapes[shape(rows[40:44])], "nextPiece": nxt}  # fmt: skip


def leaf_records(last, g: dict, move: int, rng, cfg: dict, shapes: dict, seen: set) -> list:
    """dagger.py queries for the selected leaves of one search (hybrid.last), new ones only."""
    rec, leaf, _ = last
    fe = np.asarray(rec["fe"], np.float32)
    q, out = cfg["query_rule"], []
    for j, (i, why, gap) in enumerate(select_leaves(fe, leaf, rng, q["top"], q["random"])):
        p = leaf_position(rec, i, shapes)
        if (key := tuple(p.values())) in seen:
            continue
        seen.add(key)
        out.append({"seed": g["seed"], "startLevel": g["level"], "move": move * 100 + j,
                    "gameMove": move, **p, "timeline": g["timeline"], "query": [why],
                    "leafGap": round(gap, 3), "leafValue": round(float(leaf[i]), 3),
                    "leafFastEval": round(float(fe[i]), 3), "dagger_round": cfg["dagger_round"],
                    "query_rule": q})  # fmt: skip
    return out


def rating_record(last, pos: dict, g: dict, move: int, cfg: dict) -> dict:
    """A game position labelled with the hybrid's ratings of the placements it played out."""
    rec, _, ratings = last
    played = played_keys(rec)
    return {"seed": g["seed"], "startLevel": g["level"], "move": move, "board": pos["board"],
            "level": pos["level"], "lines": pos["lines"], "curPiece": pos["cur_piece"],
            "nextPiece": pos["next_piece"], "timeline": g["timeline"],
            "ratings": {k: v for k, v in ratings.items() if k in played},
            "engineCommit": engine.ENGINE_COMMIT, "terminal": False, "hard": False,
            "source": "hybrid", "dagger_round": cfg["dagger_round"]}  # fmt: skip


# --- games -------------------------------------------------------------------------------------


class Shared(Hybrid):
    """A Hybrid scoring its leaves on a network shared by every game thread, behind a lock."""

    def __init__(self, net, lock):
        super().__init__(None)
        self.net, self.gpu_lock = net, lock
        self.device = next(net.parameters()).device.type

    def values(self, *x):
        with self.gpu_lock:
            return super().values(*x)


class Recorder:
    """Game agent around a Hybrid: notes the first level-29 position and calls on_move(move, pos)
    after every searched move (the search is then in hybrid.last)."""

    def __init__(self, hy: Hybrid, on_move=None):
        self.hy, self.on_move, self.move, self.at29 = hy, on_move, 0, None

    def evaluate(self, pos: dict, placements: list, d0=None):
        if self.at29 is None and pos["level"] >= 29:
            self.at29 = (pos["lines"], self.move)
        out = self.hy.evaluate(pos, placements)
        if placements and self.on_move:
            self.on_move(self.move, pos)
        self.move += 1
        return out


def play(hy: Hybrid, g: dict, max_moves: int, on_move=None) -> dict:
    """One student game with the hybrid -> game-end record + lines29/moves29, time and cost."""
    from stackkit_net.data.dagger import play_game

    hy.stats = dict.fromkeys(hy.stats, 0)
    t, agent = time.monotonic(), Recorder(hy, on_move)
    _, end = play_game(agent, engine.binary("student_game"), {"max_moves": max_moves} | NEVER, g)
    at = agent.at29 or ((end["lines"], end["moves"]) if end["level"] >= 29 else (None, None))
    cost = {k: round(v, 3) for k, v in hy.stats.items()}
    return end | {"lines29": at[0], "moves29": at[1], "seconds": round(time.monotonic() - t, 1),
                  "cost": cost}  # fmt: skip


def threaded(ckpt: Path, device: str, threads: int, next_game, play_one, finish) -> None:
    """`threads` game threads, each with its own search and game processes, sharing one net.
    next_game() -> game or None, and finish(game, *play_one(hybrid, game)), run under one lock.
    A thread's exception stops the others after their current game and is re-raised."""
    import torch

    from stackkit_net.nn import model as M

    torch.set_num_threads(1)
    net, gpu_lock, lock, errors = M.load(ckpt, device), threading.Lock(), threading.Lock(), []

    def run():
        hy = Shared(net, gpu_lock)
        try:
            while not errors:
                with lock:
                    g = next_game()
                if g is None:
                    return
                result = play_one(hy, g)
                with lock:
                    finish(g, *result)
        except BaseException as e:  # re-raised in the main thread
            errors.append(e)
        finally:
            hy.close()

    th = [threading.Thread(target=run, daemon=True) for _ in range(threads)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if errors:
        raise errors[0]


def selfplay_config(a) -> dict:
    rule = {"every": a.every} | ({"top": a.top, "random": a.random} if a.mode == "leaves" else {})
    cfg = {"mode": a.mode, "dagger_round": a.round, "beta": 0,
           "checkpoint": str(a.checkpoint.resolve()),
           "checkpoint_sha256": hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
           "target": a.target, "seed_base": a.seed_base, "seed_limit": a.seed_base + SEED_SPAN,
           "max_moves": a.max_moves, "search": {"playouts": 400, "length": 6, "breadth": 12},
           "query_rule": rule, "label": DEFAULT_CONFIG["label"],
           "engine_commit": engine.ENGINE_COMMIT}  # fmt: skip
    path = a.out / "config.json"
    if path.exists():
        old = json.loads(path.read_text())
        for k in ("mode", "checkpoint_sha256", "seed_base", "query_rule", "engine_commit"):
            if old[k] != cfg[k]:
                sys.exit(f"{path} has {k} {old[k]!r}, this run {cfg[k]!r}")
        return old
    a.out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    return cfg


def selfplay(a) -> None:
    from stackkit_net.data.dagger import load_games
    from stackkit_net.stage2.play import start_cell

    cfg = selfplay_config(a)
    hold(a.out)
    leaves, every = cfg["mode"] == "leaves", cfg["query_rule"]["every"]
    finished = {r["seed"] for p in a.out.glob("games-*.jsonl") for r in read_jsonl(p)}
    have = len(load_games(a.out)[1]) if leaves else sum(1 for _ in read_records(a.out))
    shapes = piece_shapes() if leaves else None
    session = f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    st = {"k": 0, "n": have, "games": 0, "t0": time.monotonic()}
    log(f"selfplay {cfg['mode']}: {have:,}/{cfg['target']:,} records, {len(finished)} games done")

    def next_game():
        if st["n"] >= cfg["target"]:
            return None
        while (s := cfg["seed_base"] + st["k"]) in finished:
            st["k"] += 1
        st["k"] += 1
        if s >= cfg["seed_limit"]:
            raise RuntimeError(f"seed {s} past the run's range")
        lv, tl = start_cell(s, None)
        return {"seed": s, "level": lv, "timeline": tl}

    def play_one(hy, g):
        rng, recs, seen = np.random.default_rng(g["seed"]), [], set()

        def on_move(move, pos):
            if move % every:
                return
            if leaves:
                recs.extend(leaf_records(hy.last, g, move, rng, cfg, shapes, seen))
            else:
                recs.append(rating_record(hy.last, pos, g, move, cfg))

        return recs, play(hy, g, cfg["max_moves"], on_move)

    name = "queries" if leaves else "labels"
    with (
        gzip.open(a.out / f"{name}-{session}.jsonl.gz", "ab") as rf,
        open(a.out / f"games-{session}.jsonl", "a") as gf,
    ):

        def finish(g, recs, end):
            # games line first: a kill before the records loses this game's records but the game
            # never replays, so no record is written twice
            gf.write(json.dumps(end | {"records": len(recs)}) + "\n")
            gf.flush()
            for r in recs:
                rf.write(json.dumps(r).encode() + b"\n")
            rf.flush()  # Z_SYNC_FLUSH: readable up to here even if killed next
            st["n"] += len(recs)
            st["games"] += 1
            h = (time.monotonic() - st["t0"]) / 3600
            log(f"seed {g['seed']} L{g['level']} {g['timeline']} {end['moves']} moves "
                f"{end['reason']}: {len(recs)} records, {st['n']:,}/{cfg['target']:,} "
                f"({st['games']} games, {h:.2f} h)")  # fmt: skip

        threaded(Path(cfg["checkpoint"]), a.device, a.threads, next_game, play_one, finish)
    log(f"selfplay done: {st['n']:,} records")


def held_out_games(a) -> None:
    from stackkit_net.stage2.play import HELD_OUT

    done = {r["seed"] for r in read_jsonl(a.out)} if a.out.exists() else set()
    todo = [g for g in HELD_OUT[: a.n] if g["seed"] not in done]
    # long games first, as runs/scratch/hybrid_games.py, so a budget cut drops the same seeds
    todo.sort(key=lambda g: (g["level"] == 29, len(g["timeline"]) > 4, g["level"]))
    t0 = time.monotonic()
    log(f"games: {len(done)} done, {len(todo)} to play, {a.threads} threads")

    def next_game():
        if not todo or time.monotonic() - t0 > a.budget_h * 3600:
            return None
        return todo.pop(0)

    def finish(g, end):
        with open(a.out, "a") as f:
            f.write(json.dumps(end) + "\n")
        c = end["cost"]
        log(f"seed {g['seed']} L{g['level']} {g['timeline']} lines {end['lines']} "
            f"{end['reason']} | s/move {c['total_s'] / max(c['moves'], 1):.3f}")  # fmt: skip

    def play_one(hy, g):
        return (play(hy, g, a.max_moves),)

    threaded(a.checkpoint, a.device, a.threads, next_game, play_one, finish)
    log(f"games done: {a.n - len(todo)} of {a.n} ({len(todo)} left out by the budget)")


def bench_agent() -> Hybrid:
    """Oracle-benchmark factory: the hybrid with the net in $STACKKIT_HYBRID_CKPT."""
    return Hybrid(os.environ["STACKKIT_HYBRID_CKPT"])


# --- value check -------------------------------------------------------------------------------


def corr(x, y) -> float:
    return round(float(np.corrcoef(x, y)[0, 1]), 4)


def value_stats(x, y, pos) -> dict:
    """Value x vs StackRabbit rating y per candidate (pos = each candidate's position index),
    as runs/scratch/value_check.py."""
    tr, te = pos % 2 == 0, pos % 2 == 1  # linear map fitted on even positions, scored on odd
    a, b = np.polyfit(x[tr], y[tr], 1)
    cx = x - np.bincount(pos, x)[pos] / np.bincount(pos)[pos]  # within-position deviations
    cy = y - np.bincount(pos, y)[pos] / np.bincount(pos)[pos]
    best = np.full(pos.max() + 1, -1)  # each position's best candidate (by the teacher)
    for i in np.argsort(y):
        best[pos[i]] = i
    best = best[best >= 0]
    return {"pearson": corr(x, y), "spearman": corr(x.argsort().argsort(), y.argsort().argsort()),
            "mae_after_linear_fit": round(float(np.abs(a * x[te] + b - y[te]).mean()), 2),
            "raw_mae": round(float(np.abs(x - y).mean()), 2),
            "within_position_pearson": corr(cx, cy),
            "across_boards_pearson": corr(x[best], y[best])}  # fmt: skip


def value_check(packed: list[Path], nets: dict, n: int = 3000, max_chunks: int = 10) -> dict:
    """Value head vs StackRabbit's rating on held-out (validation-seed) positions of each packed
    dir: up to n positions from at most max_chunks evenly spread chunks."""
    import torch

    from stackkit_net.data.pack import _array, is_val
    from stackkit_net.nn import model as M
    from stackkit_net.nn.train import Data

    keys = ("seed", "level", "lines", "next", "tlen", "ncand", "bits", "cleared", "dt", "rating")
    models = {name: M.load(ck) for name, ck in nets.items()}
    out = {}
    for p in packed:
        chunks = sorted(Path(p).glob("chunk-*.npz"))
        chunks = chunks[:: max(1, math.ceil(len(chunks) / max_chunks))]
        d = {k: np.concatenate([_array(c, k) for c in chunks]) for k in keys}
        d["off"] = np.concatenate([[0], np.cumsum(d["ncand"], dtype=np.int64)[:-1]])
        val = np.flatnonzero(is_val(d["seed"]))
        if not len(val):
            out[str(p)] = {"positions": 0}
            continue
        idx = np.sort(np.random.default_rng(0).choice(val, min(n, len(val)), replace=False))
        data = Data(d, idx, "cpu")
        rating = data.rating.double().numpy()
        pos = np.repeat(np.arange(len(idx)), d["ncand"][idx])
        ok = rating > -400  # deaths / near-deaths are outside the value head's range
        block = {"positions": len(idx), "candidates": len(rating),
                 "share_death_like": round(float((~ok).mean()), 4)}  # fmt: skip
        for name, net in models.items():
            vs = []
            with torch.no_grad():
                for s in range(0, data.n, 256):
                    boards, feats, dt, *_ = data.batch(torch.arange(s, min(s + 256, data.n)))
                    _, vout, _ = net(boards, feats, dt)
                    vs.append(net.expected_value(vout).double())
            v = torch.cat(vs).numpy()
            block[name] = value_stats(v[ok], rating[ok], pos[ok])
        out[str(p)] = block
    return out


# --- gates -------------------------------------------------------------------------------------


def compare(a: list[dict], b: list[dict]) -> dict:
    """Paired oracle results a (subject) vs b: regret difference with its bootstrap interval, and
    exact McNemar one-sided p values for "a blunders more" and "b matches more"."""
    from stackkit_net.stage2.gate import regret_diff

    if [r.get("index") for r in a] != [r.get("index") for r in b]:
        raise ValueError("results are not paired position by position")

    def col(rs, k):
        return np.array([r[k] for r in rs], bool)

    bl = stats.mcnemar(col(a, "blunder"), col(b, "blunder"))
    m = stats.mcnemar(col(b, "match"), col(a, "match"))
    return {
        "n": len(a),
        "regret": regret_diff(a, b),
        "blunders": {
            "a": float(col(a, "blunder").mean()),
            "b": float(col(b, "blunder").mean()),
            "p_a_more": bl["p_greater"],
            "only_a": bl["only_a"],
            "only_b": bl["only_b"],
        },
        "match": {
            "a": float(col(a, "match").mean()),
            "b": float(col(b, "match").mean()),
            "p_b_more": m["p_greater"],
            "only_a": m["only_b"],
            "only_b": m["only_a"],
        },
    }


def gate_positions(new: dict, ref: dict, ref_spec: str, new_spec: str = AGENT) -> dict:
    """Per set: the new hybrid vs the current one and vs live (both from ref). Passes on the
    extended set: regret interval below 0, blunders and match not significantly worse."""
    from stackkit_net.stage2.gate import positions

    out = {"sets": {}}
    for s in new["sets"]:
        a = positions(new, new_spec, s)
        out["sets"][s] = compare(a, positions(ref, ref_spec, s))
        out["sets"][s]["vs_live"] = compare(a, positions(ref, "live", s))
    e = out["sets"]["extended"]
    out["checks"] = {"regret": e["regret"]["ci"][1] < 0,
                     "blunders": e["blunders"]["p_a_more"] >= ALPHA,
                     "match": e["match"]["p_b_more"] >= ALPHA}  # fmt: skip
    out["pass"] = all(out["checks"].values())
    return out


def game_summary(games: dict) -> dict:
    at = [g for g in games.values() if g.get("lines29") is not None]
    return {"n": len(games), "mean_lines": float(np.mean([g["lines"] for g in games.values()])),
            "capped": sum(g["reason"] == "cap" for g in games.values()), "at_risk": len(at),
            "topouts29": sum(g["reason"] == "topout" for g in at)}  # fmt: skip


def gate_games(new: dict, ref: dict, live: dict | None = None) -> dict:
    """Paired by seed. Passes if new is not significantly worse than ref in level-29 top-out
    hazard per 100 lines: the 95% interval's lower bound is at most 0."""
    from stackkit_net.stage2.gate import hazard_diff, lines_diff

    h = hazard_diff(new, ref)
    h["pass"] = h["ci"] is not None and h["ci"][0] <= 0
    out = {"hazard": h, "lines": lines_diff(new, ref), "pass": h["pass"],
           "summary": {"new": game_summary(new), "ref": game_summary(ref)}}  # fmt: skip
    if live:
        out["vs_live"] = {"hazard": hazard_diff(new, live), "lines": lines_diff(new, live)}
        out["summary"]["live"] = game_summary(live)
    return out


def promote(root: Path, name: str) -> dict:
    """Iteration `name` vs ROOT/best.json by stage2.gate.promote_survival with a hazard
    non-inferiority margin (gate.MARGIN); a pass makes it the best."""
    from stackkit_net.stage2.gate import MARGIN, games, positions, promote_survival

    best = json.loads((root / "best.json").read_text())
    x = root / name
    new = {"extended": positions(x / "bench.json", AGENT), "games": games(x / "games.jsonl")}
    old = {"extended": positions(Path(best["bench"]), best["spec"]),
           "games": games(Path(best["games"]))}  # fmt: skip
    res = promote_survival(new, old, MARGIN, hazard_margin=MARGIN) | {"best_before": best}
    (x / "promote.json").write_text(json.dumps(res, indent=1, default=np_item))
    if res["pass"]:
        write_best(root, name, x / "net" / "best.pt", x)
    return res


def write_best(root: Path, name: str, ckpt: Path, d: Path) -> None:
    best = {
        "name": name,
        "checkpoint": str(ckpt),
        "games": str(d / "games.jsonl"),
        "bench": str(d / "bench.json"),
        "spec": AGENT,
        "at": time.strftime("%F %T"),
    }
    tmp = root / "best.json.tmp"
    tmp.write_text(json.dumps(best, indent=1) + "\n")
    tmp.replace(root / "best.json")


# --- step loops --------------------------------------------------------------------------------


def config(root: Path) -> dict:
    path = root / "config.json"
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(DEFAULTS, indent=1) + "\n")
    return json.loads(path.read_text())


def cli(*parts, **opts) -> list:
    """argv: parts, then `--flag value` per option (_ -> -; a list value repeats the flag)."""
    out = list(parts)
    for k, v in opts.items():
        for x in v if isinstance(v, list) else [v]:
            out += [f"--{k.replace('_', '-')}", x]
    return out


def labelled_all(out: Path) -> str | None:
    from stackkit_net.data.dagger import load_games

    n, q = sum(1 for _ in read_records(out)), len(load_games(out)[1])
    return None if q and n >= q else f"{n} of {q} queries labelled"


def run_steps(root: Path, steps: list, env: dict | None = None) -> None:
    """steps: (name, argv for `python`, expected output path or a check() -> error | None)."""
    (root / "done").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    for name, argv, expect in steps:
        if (root / "done" / name).exists():
            continue
        log(f"[{name}] run: {' '.join(map(str, argv))}")
        t = time.monotonic()
        with open(root / "logs" / f"{name}.log", "a", encoding="utf-8") as f:
            cmd = [sys.executable, *map(str, argv)]
            code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=root)
        if code:
            raise SystemExit(f"[{name}] exit {code} (see logs/{name}.log)")
        if callable(expect):
            err = expect()
        else:
            err = None if Path(expect).exists() else f"missing {expect}"
        if err:
            raise SystemExit(f"[{name}] {err}")
        h = (time.monotonic() - t) / 3600
        (root / "done" / name).write_text(json.dumps({"at": time.strftime("%F %T"), "h": h}))
        log(f"[{name}] done in {h:.2f} h")


def evaluate_steps(name: str, root: Path, cfg: dict, d: Path, ckpt: Path) -> None:
    """Oracle bench (all sets) and the held-out games of the hybrid with `ckpt`."""
    at, g = lambda rel: root.resolve().parents[1] / rel, cfg["games"]
    bench = cli(
        "-m",
        "stackkit_net.bench",
        agent=AGENT,
        set="all",
        published=at(cfg["published"]),
        extended=at(cfg["extended"]),
        out=d / "bench.json",
    ) + ["--no-baselines"]
    env = dict(os.environ, STACKKIT_HYBRID_CKPT=str(ckpt), PYTHONUNBUFFERED="1")
    run_steps(root, [(f"{name}-bench", bench, d / "bench.json")], env)
    return [(f"{name}-games", cli("-m", MODULE, "games", d / "games.jsonl", checkpoint=ckpt,
                                  n=g["n"], threads=cfg["threads"], max_moves=g["max_moves"],
                                  budget_h=g["budget_h"]), d / "games.jsonl")]  # fmt: skip


def train_argv(cfg: dict, dirs: list, run: Path, init: Path, **extra) -> list:
    t = cfg["train"]
    return cli("-m", "stackkit_net.nn.train", *dirs, run, init=init, epochs=t["epochs"],
               lr=t["lr"], batch=t["batch"], **extra)  # fmt: skip


def leaf(root: Path) -> dict:
    """Step 1: collect, label, pack, fine-tune, value check, bench and positions gate, then (on a
    pass) games and the games gate. Writes ROOT/leaf/result.json and, on a pass, best.json."""
    cfg = config(root)
    orch = root.resolve().parents[1]
    L, d, at = cfg["leaf"], root / "leaf", lambda rel: orch / rel
    raw, packed, init = orch / "data/leaf-r1", orch / "data/packed/leaf-r1", at(cfg["init"])
    new, me, env = d / "net" / "best.pt", ("-m", MODULE), dict(os.environ, PYTHONUNBUFFERED="1")
    d.mkdir(parents=True, exist_ok=True)
    collect = cli(*me, "selfplay", raw, checkpoint=init, mode="leaves", seed_base=L["seed_base"],
                  target=L["target"], round=L["round"], every=L["every"], top=L["top"],
                  random=L["random"], threads=cfg["threads"], max_moves=L["max_moves"])  # fmt: skip
    run_steps(root, [
        ("leaf-collect", collect, raw / "config.json"),
        ("leaf-label", cli("-m", "stackkit_net.data.dagger", "label", raw,
                           workers=L["label_workers"]), lambda: labelled_all(raw)),
        ("leaf-pack", cli("-m", "stackkit_net.data.pack", raw, packed), packed / "manifest.json"),
        ("leaf-train", train_argv(cfg, [*map(at, cfg["teacher"]), packed], d / "net", init,
                                  soft_target=at(cfg["ens"]), soft_weight=1.0), new),
        ("leaf-value", cli(*me, "value-check", d / "value-check.json",
                           packed=[packed, at(cfg["teacher"][0])],
                           checkpoint=[f"before={init}", f"after={new}"]), d / "value-check.json"),
    ], env)  # fmt: skip
    games = evaluate_steps("leaf", root, cfg, d, new)
    gate = cli(*me, "gate-positions", d / "gate-positions.json", d / "bench.json",
               at(cfg["ref_bench"]), ref_spec=cfg["ref_spec"])  # fmt: skip
    run_steps(root, [("leaf-gate-positions", gate, d / "gate-positions.json")], env)
    pos = json.loads((d / "gate-positions.json").read_text())
    result = {"positions": pos["pass"], "checks": pos["checks"]}
    if pos["pass"]:
        gate = cli(*me, "gate-games", d / "gate-games.json", d / "games.jsonl",
                   at(cfg["ref_games"]), at(cfg["live_games"]))  # fmt: skip
        run_steps(root, [*games, ("leaf-gate-games", gate, d / "gate-games.json")], env)
        result["games"] = json.loads((d / "gate-games.json").read_text())["pass"]
    result["pass"] = bool(result["positions"] and result.get("games"))
    if result["pass"] and not (root / "best.json").exists():
        write_best(root, "leaf", new, d)
    (d / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    log(f"leaf DAgger: {'PASS' if result['pass'] else 'FAIL'} {result}")
    return result


def iterate(root: Path, k: int) -> dict:
    """Step 2, iteration k: the best hybrid plays and rates fresh-seed positions; the best net is
    fine-tuned on them + earlier iterations + leaf-r1 + the StackRabbit anchor; bench, games and
    promotion vs the best."""
    cfg = config(root)
    orch = root.resolve().parents[1]
    X, d = cfg["xit"], root / f"xit-{k}"
    if not 1 <= k <= min(X["iterations"], 3):
        raise SystemExit(f"iteration {k} outside 1..{min(X['iterations'], 3)}")
    best = json.loads((root / "best.json").read_text())  # exists only if step 1 passed
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "init.txt").exists():  # the net this iteration starts from, fixed on its first run
        (d / "init.txt").write_text(best["checkpoint"])
    init = Path((d / "init.txt").read_text())
    raw, packed, new = orch / f"data/xit-{k}", orch / f"data/packed/xit-{k}", d / "net" / "best.pt"
    dirs = [*(orch / a for a in cfg["anchor"]), orch / "data/packed/leaf-r1",
            *(orch / f"data/packed/xit-{j}" for j in range(1, k + 1))]  # fmt: skip
    me, env = ("-m", MODULE), dict(os.environ, PYTHONUNBUFFERED="1")
    collect = cli(*me, "selfplay", raw, checkpoint=init, mode="ratings",
                  seed_base=X["seed_base"] + (k - 1) * SEED_SPAN, target=X["target"],
                  round=X["round"] + k, every=X["every"], threads=cfg["threads"],
                  max_moves=X["max_moves"])  # fmt: skip
    run_steps(root, [
        (f"xit-{k}-selfplay", collect, raw / "config.json"),
        (f"xit-{k}-pack", cli("-m", "stackkit_net.data.pack", raw, packed),
         packed / "manifest.json"),
        (f"xit-{k}-train", train_argv(cfg, dirs, d / "net", init), new),
    ], env)  # fmt: skip
    games = evaluate_steps(f"xit-{k}", root, cfg, d, new)
    promo = (f"xit-{k}-promote", cli(*me, "promote", root, d.name), d / "promote.json")
    run_steps(root, [*games, promo], env)
    res = json.loads((d / "promote.json").read_text())
    hours = sum(json.loads(p.read_text())["h"] for p in (root / "done").glob(f"xit-{k}-*"))
    out = {"iteration": k, "promoted": res["pass"], "hours": round(hours, 2), "init": str(init)}
    (d / "result.json").write_text(json.dumps(out, indent=1) + "\n")
    log(f"iteration {k}: {'promoted' if res['pass'] else 'not promoted'}, {hours:.1f} h")
    return out


# --- report ------------------------------------------------------------------------------------


def ci2(ci) -> str:
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "-"


def num(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def positions_table(g: dict) -> list[str]:
    rows = ["| set | vs | n | match new / ref | regret new / ref (diff, 95% CI) | blunders |",
            "|---|---|---|---|---|---|"]  # fmt: skip
    for s, c in g["sets"].items():
        for vs, x in (("current", c), ("live", c["vs_live"])):
            r, m, b = x["regret"], x["match"], x["blunders"]
            rows.append(f"| {s} | {vs} | {x['n']} | {m['a']:.1%} / {m['b']:.1%} | "
                        f"{r['a']:.2f} / {r['b']:.2f} ({r['diff']:+.2f} {ci2(r['ci'])}) | "
                        f"{b['a']:.1%} / {b['b']:.1%} |")  # fmt: skip
    return rows + ["", f"Checks (extended): {g['checks']} -> {'PASS' if g['pass'] else 'FAIL'}"]


def games_lines(g: dict) -> list[str]:
    h = g["hazard"]
    rows = [f"Level-29 hazard per 100 lines: new {num(h['a'])} vs current {num(h['b'])}, diff "
            f"95% CI {ci2(h['ci'])}, {h['n']} paired seeds -> {'PASS' if g['pass'] else 'FAIL'}",
            "", f"Summary: {json.dumps(g['summary'])}"]  # fmt: skip
    if "vs_live" in g:
        hl = g["vs_live"]["hazard"]
        rows.append(f"vs live: hazard {num(hl['a'])} vs {num(hl['b'])}, 95% CI {ci2(hl['ci'])}")
    return rows


def report(root: Path) -> str:
    """ROOT/report.md from whatever results exist."""

    def rd(p):
        return json.loads(p.read_text()) if p.exists() else None

    out = [f"# Hybrid improvement ({time.strftime('%F %T')})", "", "## Step times", "",
           "| step | hours | finished |", "|---|---|---|"]  # fmt: skip
    for p in sorted((root / "done").glob("*")):
        v = json.loads(p.read_text())
        out.append(f"| {p.name} | {v['h']:.2f} | {v['at']} |")
    d = root / "leaf"
    out += ["", "## Step 1: leaf DAgger", ""]
    if v := rd(d / "value-check.json"):
        out += ["Value head vs StackRabbit's rating on held-out positions:", "", "```",
                json.dumps(v, indent=1), "```", ""]  # fmt: skip
    if g := rd(d / "gate-positions.json"):
        out += [*positions_table(g), ""]
    if g := rd(d / "gate-games.json"):
        out += [*games_lines(g), ""]
    if r := rd(d / "result.json"):
        out += [f"Result: {'PASS' if r['pass'] else 'FAIL'} {json.dumps(r)}", ""]
    for x in sorted(root.glob("xit-*"), key=lambda p: int(p.name.split("-")[1])):
        out += [f"## Step 2: iteration {x.name.split('-')[1]}", ""]
        if g := rd(x / "gate-positions.json"):
            out += [*positions_table(g), ""]
        if p := rd(x / "promote.json"):
            h, r = p["hazard"], p["regret"]
            out += [f"Promotion: {'PASS' if p['pass'] else 'FAIL'}. Level-29 hazard {num(h['a'])} "
                    f"vs best {num(h['b'])}, diff 95% CI {ci2(h['ci'])} (must be below "
                    f"{h['threshold']:+.3f}); regret {r['a']:.2f} vs {r['b']:.2f}, diff CI "
                    f"{ci2(r['ci'])} (lower bound must be below {r['threshold']:+.2f})",
                    ""]  # fmt: skip
        if r := rd(x / "result.json"):
            out += [f"Result: {json.dumps(r)}", ""]
    if b := rd(root / "best.json"):
        out += [f"Best: {b['name']} ({b['checkpoint']})", ""]
    text = "\n".join(out)
    (root / "report.md").write_text(text, encoding="utf-8")
    return text


# --- CLI ---------------------------------------------------------------------------------------


def main(argv=None) -> None:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selfplay")
    s.add_argument("out", type=Path)
    s.add_argument("--checkpoint", type=Path, required=True)
    s.add_argument("--mode", choices=("leaves", "ratings"), required=True)
    s.add_argument("--seed-base", type=int, required=True)
    s.add_argument("--target", type=int, required=True, help="records (queries or positions)")
    s.add_argument("--round", type=int, required=True, help="dagger_round tag of the records")
    s.add_argument("--every", type=int, default=4, help="sample every K-th move")
    s.add_argument("--top", type=int, default=3, help="leaves: most-disagreeing leaves per move")
    s.add_argument("--random", type=int, default=1, help="leaves: random leaves per move")
    s.add_argument("--threads", type=int, default=6)
    s.add_argument("--max-moves", type=int, default=1500)
    s.add_argument("--device", default=dev)
    g = sub.add_parser("games")
    g.add_argument("out", type=Path)
    g.add_argument("--checkpoint", type=Path, required=True)
    g.add_argument("--n", type=int, default=60)
    g.add_argument("--threads", type=int, default=6)
    g.add_argument("--max-moves", type=int, default=3000)
    g.add_argument("--budget-h", type=float, default=8.0)
    g.add_argument("--device", default=dev)
    v = sub.add_parser("value-check")
    v.add_argument("out", type=Path)
    v.add_argument("--packed", type=Path, action="append", required=True)
    v.add_argument("--checkpoint", action="append", required=True, help="NAME=CKPT")
    v.add_argument("--n", type=int, default=3000)
    v.add_argument("--max-chunks", type=int, default=10)
    p = sub.add_parser("gate-positions")
    for k in ("out", "new", "ref"):
        p.add_argument(k, type=Path)
    p.add_argument("--ref-spec", required=True)
    q = sub.add_parser("gate-games")
    for k in ("out", "new", "ref"):
        q.add_argument(k, type=Path)
    q.add_argument("live", type=Path, nargs="?")
    r = sub.add_parser("promote")
    r.add_argument("root", type=Path)
    r.add_argument("name")
    for name in ("leaf", "report"):
        sub.add_parser(name).add_argument("root", type=Path)
    it = sub.add_parser("iterate")
    it.add_argument("root", type=Path)
    it.add_argument("k", type=int)
    a = ap.parse_args(argv)

    def dump(obj: dict) -> None:
        a.out.write_text(json.dumps(obj, indent=1, default=np_item) + "\n")
        print(f"wrote {a.out}" + (f": pass {obj['pass']}" if "pass" in obj else ""))

    if a.cmd == "selfplay":
        selfplay(a)
    elif a.cmd == "games":
        held_out_games(a)
    elif a.cmd == "value-check":
        dump(value_check(a.packed, dict(c.split("=", 1) for c in a.checkpoint), a.n, a.max_chunks))
    elif a.cmd == "gate-positions":
        dump(gate_positions(*(json.loads(x.read_text()) for x in (a.new, a.ref)), a.ref_spec))
    elif a.cmd == "gate-games":
        from stackkit_net.stage2.gate import games

        dump(gate_games(games(a.new), games(a.ref), games(a.live) if a.live else None))
    elif a.cmd == "promote":
        print(f"promote {a.name}: {promote(a.root, a.name)['pass']}")
    elif a.cmd == "leaf":
        leaf(a.root)
    elif a.cmd == "iterate":
        iterate(a.root, a.k)
    else:
        report(a.root)


if __name__ == "__main__":
    main()
