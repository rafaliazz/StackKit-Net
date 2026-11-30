"""DAgger rounds (task 3.4): the student plays, the teacher labels the positions it reaches.

play:   seeded games where the student (an Agent checkpoint) chooses every move (beta = 0), through
        engine_drivers/student_game (StackRabbit's rules, RNG and level progression). Positions
        that pass the query rule are kept, until the round's budget of queries is met, spread
        over the same start-level/timeline mix as the teacher data (generate.Plan).
label:  GET_LOCK_VALUE_LOOKUP at the dataset's label config for every kept position, through
        long-lived label_batch processes (one per worker). Resumable.

Output dir (one round per dir, frozen in config.json):
  queries-<session>.jsonl.gz       kept positions, written per finished game
  games-<session>.jsonl            one line per finished game (seed, moves, lines, top-out)
  labels-<session>-w<NN>.jsonl.gz  labelled records (generate.py's format, so pack.py reads
                                   them) plus dagger_round, query_rule, query reasons
Rerunning a command resumes it: finished games and labelled positions are skipped. play and
label refuse to start while another live process writes OUT (generate.hold).

Usage: python -m stackkit_net.data.dagger play OUT --checkpoint CKPT [--round 1] [--budget N]
                                       [--height-at-least H] [--every K] [--margin-below M]
                                       [--seed-base S] [--device cpu]
       python -m stackkit_net.data.dagger label OUT [--workers 2]
       python -m stackkit_net.data.dagger status OUT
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
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from stackkit_net import engine
from stackkit_net.data.generate import DEFAULT_CONFIG, Plan, hold, log, read_jsonl, read_records
from stackkit_net.data.pack import board_rows, cells, max_height

SEED_BASE = 2_000_000  # DAgger seeds: [2M + (round-1) * 100k, +100k); teacher data starts at 1M
ROUND_SEEDS = 100_000
QUERY_RULE = {"every": 4, "margin_below": 0.25, "height_at_least": 10}  # ~40% of moves
LABEL_FIELDS = (
    "engineCommit", "requestType", "playoutCount", "playoutLength", "pruningBreadth",
    "aggression", "dasCharge", "terminal", "ratings", "ms",
)  # fmt: skip


def round_config(rnd: int, checkpoint: Path, budget: int, rule: dict) -> dict:
    return {
        "dagger_round": rnd,
        "beta": 0,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "target": budget,  # queries (labelled positions) this round
        "levels": DEFAULT_CONFIG["levels"],
        "timelines": DEFAULT_CONFIG["timelines"],
        "max_moves": DEFAULT_CONFIG["max_moves"],
        "seed_base": SEED_BASE + (rnd - 1) * ROUND_SEEDS,
        "seed_limit": SEED_BASE + rnd * ROUND_SEEDS,
        "query_rule": rule,
        "label": DEFAULT_CONFIG["label"],
        "engine_commit": engine.ENGINE_COMMIT,
    }


def query_reasons(seed: int, move: int, margin: float, height: int, rule: dict) -> list[str]:
    """Why a student position goes to the teacher (empty: it does not)."""
    why = []
    if (move - seed) % rule["every"] == 0:
        why.append("every")
    if margin < rule["margin_below"]:
        why.append("margin")
    if height >= rule["height_at_least"]:
        why.append("height")
    return why


def top2_margin(logits: np.ndarray) -> float:
    """Top-1 minus top-2 policy logit (inf with a single legal placement)."""
    if len(logits) < 2:
        return math.inf
    a, b = np.partition(logits, -2)[-2:]
    return float(b - a)


def play_game(agent, exe: Path, cfg: dict, g: dict) -> tuple[list[dict], dict]:
    """One student game -> (kept query records, game-end record)."""
    tl = g["timeline"]
    cmd = [str(exe), str(g["seed"]), str(g["level"]), tl, str(cfg["max_moves"])]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    kept = []
    try:
        for line in proc.stdout:
            r = json.loads(line)
            if r.get("gameEnd") or "error" in r:
                break
            pos = {k: r[k] for k in ("board", "level", "lines")}
            pos |= {"cur_piece": r["curPiece"], "next_piece": r["nextPiece"], "timeline": tl}
            keys, logits, _ = agent.evaluate(pos, r["c"])
            choice = keys[int(np.argmax(logits))]
            proc.stdin.write(choice + "\n")
            proc.stdin.flush()
            margin = top2_margin(logits)
            height = int(max_height(cells(board_rows(r["board"]))[None])[0])
            why = query_reasons(g["seed"], r["move"], margin, height, cfg["query_rule"])
            if why:
                rec = {"seed": g["seed"], "startLevel": g["level"]}
                rec |= {k: r[k] for k in ("move", "board", "level", "lines", "curPiece")}
                rec |= {"nextPiece": r["nextPiece"], "timeline": tl, "studentMove": choice}
                rec |= {"margin": None if math.isinf(margin) else round(margin, 4)}
                rec |= {"height": height, "query": why, "dagger_round": cfg["dagger_round"]}
                rec["query_rule"] = cfg["query_rule"]
                kept.append(rec)
    finally:
        proc.stdin.close()
        code = proc.wait()
    if "error" in r or not r.get("gameEnd") or code:
        raise engine.EngineError(f"student_game {g['seed']}: exit {code}, last line {r}")
    end = r | {"startLevel": g["level"], "timeline": tl, "queries": len(kept)}
    return kept, end


def load_config(out: Path) -> dict:
    cfg = json.loads((out / "config.json").read_text())
    if cfg["engine_commit"] != engine.ENGINE_COMMIT:
        sys.exit(f"round is from engine {cfg['engine_commit']}, pinned is {engine.ENGINE_COMMIT}")
    return cfg


def load_games(out: Path) -> tuple[dict, list]:
    """(seed -> game-end record, queries of finished games)."""
    games = {r["seed"]: r for p in sorted(out.glob("games-*.jsonl")) for r in read_jsonl(p)}
    shards = sorted(out.glob("queries-*.jsonl.gz"))
    # a game killed before its games line replays from scratch
    queries = [r for p in shards for r in read_jsonl(p) if r["seed"] in games]
    return games, queries


def play(out: Path, cfg: dict, device: str) -> None:
    from stackkit_net.nn.model import Agent

    ck = Path(cfg["checkpoint"])
    if hashlib.sha256(ck.read_bytes()).hexdigest() != cfg["checkpoint_sha256"]:
        sys.exit(f"{ck} changed since the round started")
    exe = engine.binary("student_game")
    games, queries = load_games(out)
    plan = Plan(cfg, queries, games)
    session = f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    log(f"play {session}: {plan.total():,}/{cfg['target']:,} queries, {len(games)} games so far")
    agent = Agent(ck, device)
    try:
        with (
            gzip.open(out / f"queries-{session}.jsonl.gz", "ab") as qf,
            open(out / f"games-{session}.jsonl", "a") as gf,
        ):
            while g := plan.next_game():
                if g["seed"] >= cfg["seed_limit"]:
                    sys.exit(f"seed {g['seed']} past the round's range")
                kept, end = play_game(agent, exe, cfg, g)
                for rec in kept:
                    qf.write(json.dumps(rec).encode() + b"\n")
                    plan.record(rec)
                qf.flush()
                gf.write(json.dumps(end) + "\n")
                gf.flush()
                plan.done(g["seed"], True)
                if len(plan.finished) % 25 == 0:
                    log(f"{len(plan.finished)} games, {plan.total():,} queries")
    finally:
        agent.close()
    log(f"play done: {plan.total():,} queries from {len(plan.finished)} games")


def label_record(query: dict, label: dict) -> dict:
    """Query record + label_batch output, in generate.py's record format."""
    rec = query | {k: label[k] for k in LABEL_FIELDS if k in label}
    rec["hard"] = "error" in label
    if rec["hard"]:
        rec |= {"engineCommit": label["engineCommit"], "ratings": {}, "terminal": False}
        rec["labelError"] = label["error"]
    return rec


def label_worker(wid: int, cfg: dict, todo: deque, out: Path, session: str, progress) -> None:
    lab = cfg["label"]
    exe = str(engine.binary("label_batch"))
    proc = None
    with gzip.open(out / f"labels-{session}-w{wid:02d}.jsonl.gz", "xb") as shard:
        while True:
            try:
                q = todo.popleft()
            except IndexError:
                break
            pipe = engine.encode_request(
                q["board"], q["level"], q["lines"], q["curPiece"], q["nextPiece"], q["timeline"],
                lab["playouts"], lab["length"], lab["breadth"],
            )  # fmt: skip
            for attempt in range(3):
                if proc is None or proc.poll() is not None:
                    proc = subprocess.Popen(
                        [exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
                    )
                proc.stdin.write(pipe + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if line.endswith("\n"):
                    break
                log(f"w{wid:02d} label_batch died on seed {q['seed']} move {q['move']} ({attempt})")
                proc = None
            else:
                line = json.dumps({"engineCommit": engine.ENGINE_COMMIT, "error": "crashed 3x"})
            label = json.loads(line)
            if label["engineCommit"] != cfg["engine_commit"]:
                raise engine.EngineError(f"label from {label['engineCommit']}")
            shard.write(json.dumps(label_record(q, label)).encode() + b"\n")
            shard.flush()  # Z_SYNC_FLUSH: readable up to here even if killed next
            progress()
    if proc:
        proc.stdin.close()
        proc.wait()


def label(out: Path, cfg: dict, workers: int) -> None:
    _, queries = load_games(out)
    done = {(r["seed"], r["move"]) for r in read_records(out)}
    todo = deque(q for q in queries if (q["seed"], q["move"]) not in done)
    session = f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    log(f"label {session}: {len(done):,} done, {len(todo):,} to label, {workers} workers")
    lock, t0, n = threading.Lock(), time.monotonic(), [0]

    def progress():
        with lock:
            n[0] += 1
            if n[0] % 50 == 0:
                rate = n[0] / (time.monotonic() - t0) * 3600
                left = len(todo) / rate if rate else math.inf
                log(f"{len(done) + n[0]:,} labelled, {rate:,.0f}/h, {left:.1f} h left")

    threads = [
        threading.Thread(target=label_worker, args=(w, cfg, todo, out, session, progress))
        for w in range(workers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    log(f"label done: {len(done) + n[0]:,} labelled")


def game_stats(games) -> dict:
    """Per (start level, timeline): games, mean moves, mean lines, top-out rate."""
    by = defaultdict(list)
    for g in games:
        if not g.get("failed"):
            by[f"{g['startLevel']} {g['timeline']}"].append(g)
    return {
        k: {
            "games": len(v),
            "mean_moves": round(sum(g["moves"] for g in v) / len(v), 1),
            "mean_lines": round(sum(g["lines"] for g in v) / len(v), 1),
            "topout_rate": round(sum(g["reason"] == "topout" for g in v) / len(v), 3),
        }
        for k, v in sorted(by.items())
    }


def status(out: Path) -> None:
    cfg = load_config(out)
    games, queries = load_games(out)
    labelled = list(read_records(out))
    why = defaultdict(int)
    for q in queries:
        for w in q["query"]:
            why[w] += 1
    print(f"round {cfg['dagger_round']}, rule {cfg['query_rule']}")
    print(f"{len(games):,} student games, {len(queries):,}/{cfg['target']:,} queries {dict(why)}")
    hard = sum(r["hard"] for r in labelled)
    print(f"{len(labelled):,} labelled ({hard} label errors)")
    print(json.dumps(game_stats(games.values()), indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("play", "label", "status"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--checkpoint", type=Path, help="play, new round only")
    ap.add_argument("--round", type=int, default=1, help="play, new round only")
    ap.add_argument("--budget", type=int, default=30_000, help="play, new round only")
    ap.add_argument(
        "--height-at-least", type=int, default=QUERY_RULE["height_at_least"], help="play, new round"
    )
    ap.add_argument("--every", type=int, default=QUERY_RULE["every"], help="play, new round")
    ap.add_argument(
        "--margin-below", type=float, default=QUERY_RULE["margin_below"], help="play, new round"
    )
    ap.add_argument("--seed-base", type=int, help="play, new round: overrides the round's seeds")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if a.cmd == "play" and not (a.out / "config.json").exists():
        if not a.checkpoint:
            sys.exit("a new round needs --checkpoint")
        a.out.mkdir(parents=True, exist_ok=True)
        rule = {"every": a.every, "margin_below": a.margin_below}
        rule["height_at_least"] = a.height_at_least
        cfg = round_config(a.round, a.checkpoint, a.budget, rule)
        if a.seed_base is not None:
            cfg |= {"seed_base": a.seed_base, "seed_limit": a.seed_base + ROUND_SEEDS}
        (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if a.cmd == "status":
        return status(a.out)
    cfg = load_config(a.out)
    hold(a.out)
    if a.cmd == "play":
        play(a.out, cfg, a.device)
    else:
        label(a.out, cfg, a.workers)


if __name__ == "__main__":
    main()
