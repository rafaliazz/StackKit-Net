"""Extended oracle set (task 2.5): held-out positions in a pre-registered order, and the ceiling.

sample:   draws held-out positions from new teacher games (a generate.py dir) and student games
          (a dagger.py play dir, every-k rule), checks their game seeds are disjoint from every
          --exclude dataset, fixes a random order with --order-seed, and writes it ONCE (refuses
          to overwrite) as StackRabbit benchmark-format JSONL plus consecutive batches of 200:
            OUT/positions.jsonl          header (seeds, sources, counts) + all positions in order
            OUT/positions.jsonl.sha256   its hash, the pre-registration record
            OUT/positions/batch-NN.jsonl  batch NN = indices 200(NN-1)+1 .. 200 NN
          Lines carry index, board (formatBoard), level, lines, curPiece, nextPiece, timeline,
          aiMode (-1: not recorded at capture; shallowEval is not recorded either, so the engine
          echoes 0) and our tags source/seed/startLevel/move.
ceiling:  oracle self-agreement between a canonical run and a run on independent playout
          sequences (oracle.py --sequence-seed) of the same positions: each run's best first
          placement scored in the other's ratings (exact = rank 1, match = within margin), plus
          exact best-pair agreement, with Wilson 95% intervals.

Usage: python -m stackkit_net.bench.extended sample OUT --teacher DIR --student DIR
           --exclude DIR [DIR ...] [--n 5000] [--order-seed S]
       python -m stackkit_net.bench.extended ceiling CANONICAL.jsonl RESEED.jsonl REPORT.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from stackkit_net.bench import oracle, stats
from stackkit_net.data.generate import read_jsonl, read_records
from stackkit_net.engine import encode_board

BATCH = 200


def used_seeds(dirs: list[Path]) -> set[int]:
    """Game seeds of every game, label and query record in these dataset dirs."""
    seeds = set()
    for d in dirs:
        for pattern in ("games-*.jsonl", "labels-*.jsonl.gz", "queries-*.jsonl.gz"):
            for p in d.glob(pattern):
                seeds.update(r["seed"] for r in read_jsonl(p) if "seed" in r)
    return seeds


def position_line(r: dict, source: str) -> dict:
    return {
        "index": None,
        "board": encode_board(r["board"]),
        "level": r["level"],
        "lines": r["lines"],
        "curPiece": r["curPiece"],
        "nextPiece": r["nextPiece"],
        "aiMode": -1,
        "timeline": r["timeline"],
        "source": source,
        "seed": r["seed"],
        "startLevel": r["startLevel"],
        "move": r["move"],
    }


def check_spacing(pool: list[dict], spacing: int = 8) -> None:
    moves: dict[int, list[int]] = {}
    for r in pool:
        moves.setdefault(r["seed"], []).append(r["move"])
    for seed, ms in moves.items():
        ms.sort()
        if any(b - a < spacing for a, b in zip(ms, ms[1:], strict=False)):
            sys.exit(f"game {seed}: positions closer than {spacing} moves")


def sample(out: Path, teacher: Path, student: Path, exclude: list[Path], n: int, seed: int):
    path = out / "positions.jsonl"
    if path.exists():
        sys.exit(f"{path} exists: the order is pre-registered and is never rewritten")
    from stackkit_net.data.dagger import load_games

    t_pool = [r for r in read_records(teacher) if not r["terminal"]]
    s_pool = load_games(student)[1]  # queries of finished games; student positions are live
    for pool in (t_pool, s_pool):
        check_spacing(pool)
    ours = {r["seed"] for r in t_pool} | {r["seed"] for r in s_pool}
    if clash := ours & used_seeds(exclude):
        sys.exit(f"{len(clash)} game seeds also in {exclude}: {sorted(clash)[:5]}")
    n_student = n // 3
    n_teacher = n - n_student
    if len(t_pool) < n_teacher or len(s_pool) < n_student:
        sys.exit(f"need {n_teacher} teacher / {n_student} student positions, have "
                 f"{len(t_pool)} / {len(s_pool)}")  # fmt: skip
    rng = random.Random(seed)
    chosen = [position_line(r, "teacher") for r in rng.sample(t_pool, n_teacher)]
    chosen += [position_line(r, "student") for r in rng.sample(s_pool, n_student)]
    rng.shuffle(chosen)
    for i, p in enumerate(chosen, 1):
        p["index"] = i
    tcfg = json.loads((teacher / "config.json").read_text())
    scfg = json.loads((student / "config.json").read_text())
    header = {
        "type": "header",
        "timeline": "per-position",
        "orderSeed": seed,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n": n,
        "batch": BATCH,
        "counts": {"teacher": n_teacher, "student": n_student},
        "teacher": {"dir": str(teacher), "seed_base": tcfg["seed_base"], "pool": len(t_pool),
                    "seeds": [min(r["seed"] for r in t_pool), max(r["seed"] for r in t_pool)]},
        "student": {"dir": str(student), "checkpoint": scfg["checkpoint"],
                    "checkpoint_sha256": scfg["checkpoint_sha256"],
                    "query_rule": scfg["query_rule"], "pool": len(s_pool),
                    "seeds": [min(r["seed"] for r in s_pool), max(r["seed"] for r in s_pool)]},
        "disjointFrom": [str(d) for d in exclude],
        "engineCommit": tcfg["engine_commit"],
    }  # fmt: skip
    lines = [json.dumps(header)] + [json.dumps(p, separators=(",", ":")) for p in chosen]
    (out / "positions").mkdir(parents=True, exist_ok=True)
    for b in range(0, n, BATCH):
        batch = out / "positions" / f"batch-{b // BATCH + 1:02d}.jsonl"
        batch.write_text("\n".join([lines[0], *lines[1 + b : 1 + b + BATCH]]) + "\n")
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (out / "positions.jsonl.sha256").write_text(f"{digest}  positions.jsonl\n")
    print(f"wrote {path} ({n_teacher} teacher, {n_student} student), sha256 {digest}")


def ceiling(a_path: Path, b_path: Path) -> dict:
    """Self-agreement of two oracle runs of the same positions."""
    _, a = oracle.load(a_path)
    _, b = oracle.load(b_path)
    b_by = {r["index"]: r for r in b}
    pairs = [(r, b_by[r["index"]]) for r in a if r["index"] in b_by]

    def rate(k: int, n: int) -> dict:
        return {"k": k, "n": n, "rate": k / n if n else None, "wilson95": stats.wilson(k, n)}

    out = {"canonical": str(a_path), "reseeded": str(b_path), "n": len(pairs)}
    directions = {"reseed_best_in_canonical": (0, 1), "canonical_best_in_reseed": (1, 0)}
    for name, (x, y) in directions.items():
        scored = [oracle.score(p[x], p[y]["best"]) for p in pairs]
        out[name] = {
            "match": rate(sum(s["match"] for s in scored), len(scored)),
            "exact_first": rate(sum(s["rank1"] for s in scored), len(scored)),
            "mean_regret": sum(s["regret"] for s in scored) / max(len(scored), 1),
        }
    same_pair = sum(x["best_pair"] == y["best_pair"] for x, y in pairs)
    out["exact_pair"] = rate(same_pair, len(pairs))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("out", type=Path)
    s.add_argument("--teacher", type=Path, required=True)
    s.add_argument("--student", type=Path, required=True)
    s.add_argument("--exclude", type=Path, nargs="+", required=True)
    s.add_argument("--n", type=int, default=5000)
    s.add_argument("--order-seed", type=int, required=True)
    c = sub.add_parser("ceiling")
    c.add_argument("canonical", type=Path)
    c.add_argument("reseeded", type=Path)
    c.add_argument("report", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "sample":
        for d in a.exclude:
            if not d.is_dir():
                sys.exit(f"--exclude {d} is not a directory")
        sample(a.out, a.teacher, a.student, a.exclude, a.n, a.order_seed)
    else:
        rep = ceiling(a.canonical, a.reseeded)
        a.report.write_text(json.dumps(rep, indent=1) + "\n")
        print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
