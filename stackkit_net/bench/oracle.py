"""StackRabbit's published oracle positions, per-first-placement targets, and scoring.

The oracle rates (first, second) placement pairs. Since the next piece is known, a first
placement's target is the max over its second placements, carrying that pair's standard
error and playout count (as StackRabbit's run_agent.cpp collapses them). Regret and match are
measured against these ratings, which come from the engine commit in the oracle header (the
published files: 677afdf), not necessarily the engine the agents run on.

Sets: StackRabbit's published files (or re-rated copies at our pin, `published_dir`) and the
extended set (bench/extended.py), loaded from its complete oracle batch files in order.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from math import inf, sqrt
from pathlib import Path

import numpy as np

from stackkit_net import engine
from stackkit_net.bench import stats
from stackkit_net.bench.agent import choose

SETS = {
    "standard": "src/benchmark/data/oracle_positions.jsonl",
    "hard": "src/benchmark/data/hard_oracle_positions.jsonl",
}
MARGIN_SE = 2.0  # match if within 2x combined SE of the best (run_agent.cpp)
BLUNDER = 15.0  # regret at or above this is a blunder (run_agent.cpp's top severity bucket)
QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99)

# rerate(position, first_key, playouts) -> (rating, standard_error): the chosen placement
# re-rated to `playouts` on the same playout sequences as the oracle best.
Rerate = Callable[[dict, str, int], tuple[float, float]]


def load(path: str | Path) -> tuple[dict, list[dict]]:
    """Oracle file -> (header, records). Each record has `position` (the agent-facing dict),
    `targets` {first_key: (rating, se, n)} best-first, `best` (first key of the best pair),
    `gap`/`gap_se` (top-1 vs top-2 first placement), and `index`."""
    lines = Path(path).read_text().splitlines()
    header = json.loads(lines[0])
    records = []
    header["unrated"] = 0  # no legal (first, second) pair: nothing to score, so skipped
    for line in lines[1:]:
        r = json.loads(line)
        if not r["ratings"]:
            header["unrated"] += 1
            continue
        targets: dict[str, tuple[float, float, int]] = {}
        for first, _second, rating, se, n in r["ratings"]:  # sorted best-first
            targets.setdefault(first, (rating, se, n))
        top = list(targets.values())[:2]
        gap, gap_se = (
            (top[0][0] - top[1][0], sqrt(top[0][1] ** 2 + top[1][1] ** 2))
            if len(top) > 1
            else (inf, 0.0)
        )
        position = {
            "board": engine.decode_board(r["board"]),
            "level": r["level"],
            "lines": r["lines"],
            "cur_piece": r["curPiece"],
            "next_piece": r["nextPiece"],
            "timeline": r.get("timeline", header["timeline"]),  # extended: per position
            "index": r["index"],
            "ai_mode": r["aiMode"],
            "source": r.get("source", "teacher"),  # published sets come from StackRabbit games
        }
        records.append(
            {
                "index": r["index"],
                "position": position,
                "targets": targets,
                "best": r["best"][0],
                "best_pair": r["best"],
                "gap": gap,
                "gap_se": gap_se,
            }
        )
    records.sort(key=lambda r: r["index"])  # oracle.py writes in completion order
    return header, records


def load_set(name: str, published_dir: Path | None = None) -> tuple[dict, list[dict]]:
    """A published set, or its copy in `published_dir` (e.g. re-rated at the pin)."""
    if published_dir:
        return load(Path(published_dir) / Path(SETS[name]).name)
    return load(engine.engine_dir() / SETS[name])


def load_extended(oracle_dir: Path, batch: int = 200) -> tuple[dict, list[dict]]:
    """Extended set: oracle_dir/batch-NN.jsonl in pre-registered order, up to the first batch
    that is missing or incomplete (later batches are never used out of order)."""
    header, records = None, []
    for k in range(1, 100):
        path = Path(oracle_dir) / f"batch-{k:02d}.jsonl"
        if not path.exists():
            break
        h, recs = load(path)
        if len(recs) + h["unrated"] < batch:  # unrated positions still count towards a batch
            break
        header = header or h | {"batches": 0, "unrated": 0}
        header["batches"] += 1
        header["unrated"] += h["unrated"]
        records += recs
    if not records:
        raise FileNotFoundError(f"no complete oracle batch in {oracle_dir}")
    return header, records


def score(record: dict, key: str | None, rerate: Rerate | None = None) -> dict:
    """Score one chosen first placement against the oracle record."""
    targets = record["targets"]
    best_rating, best_se, best_n = targets[record["best"]]
    out = {"index": record["index"], "key": key, "rated": key in targets, "undersampled": False}
    if key not in targets:
        # No rated continuation (or no move): a blunder, with regret imputed as the worst
        # rated placement's so paired means stay defined.
        worst = min(t[0] for t in targets.values())
        return out | {
            "rank": None,
            "regret": round(best_rating - worst, 2),
            "rank1": False,
            "within_margin": False,
            "match": False,
            "blunder": True,
        }
    rating, se, n = targets[key]
    if n < best_n:
        out["undersampled"] = True
        if rerate:
            rating, se = rerate(record["position"], key, best_n)
            out["rerated"] = [rating, se]
    regret = round(best_rating - rating, 2) if key != record["best"] else 0.0
    rank = 1 + sum(t[0] > rating for k, t in targets.items() if k != key)
    within = regret <= MARGIN_SE * sqrt(best_se**2 + se**2)
    return out | {
        "rank": rank,
        "regret": regret,
        "rank1": rank == 1,
        "within_margin": within and rank != 1,
        "match": rank == 1 or within,
        "blunder": regret >= BLUNDER,
    }


def run(agent, records: list[dict], rerate: Rerate | None = None) -> list[dict]:
    positions = [r["position"] for r in records]
    many = getattr(agent, "score_many", None)
    scores = many(positions) if many else [agent(p) for p in positions]
    return [score(r, choose(s), rerate) for r, s in zip(records, scores, strict=True)]


def strata(records: list[dict]) -> dict[str, list[str]]:
    """Stratum labels per record: level band, source, decision-difficulty tercile (by the
    oracle's top-1 vs top-2 first-placement gap within this set; smallest gaps = hard)."""
    gaps = np.array([r["gap"] for r in records])
    finite = gaps[np.isfinite(gaps)]
    lo, hi = np.quantile(finite, [1 / 3, 2 / 3]) if len(finite) else (inf, inf)
    levels = [r["position"]["level"] for r in records]
    return {
        "level": ["18" if lv <= 18 else "19-28" if lv <= 28 else "29+" for lv in levels],
        "source": [r["position"]["source"] for r in records],
        "difficulty": ["hard" if g <= lo else "medium" if g <= hi else "easy" for g in gaps],
    }


def summarize(records: list[dict], results: list[dict]) -> dict:
    """Every metric with a 95% bootstrap interval over positions."""
    col = {
        k: np.array([r[k] for r in results], float)
        for k in ("match", "rank1", "within_margin", "regret", "blunder", "undersampled")
    }
    ranks = [r["rank"] for r in results]
    col["top3"] = np.array([r is not None and r <= 3 for r in ranks], float)
    col["rr"] = np.array([1 / r if r else 0.0 for r in ranks])
    decisive = np.array([r["gap"] > MARGIN_SE * r["gap_se"] for r in records])
    col["decisive_match"] = col["match"][decisive]

    def metric(x):
        return {"mean": float(x.mean()) if len(x) else None, "ci": stats.ci(x)}

    out = {
        "n": len(results),
        "n_decisive": int(decisive.sum()),
        "n_unrated": sum(not r["rated"] for r in results),
        "n_undersampled": int(col["undersampled"].sum()),
    }
    for name, key in [
        ("match", "match"),
        ("rank1", "rank1"),
        ("within_margin", "within_margin"),
        ("decisive_match", "decisive_match"),
        ("regret", "regret"),
        ("blunder_rate", "blunder"),
        ("top3", "top3"),
        ("mrr", "rr"),
    ]:
        out[name] = metric(col[key])
    out["regret"]["quantiles"] = dict(
        zip(
            map(str, QUANTILES),
            np.quantile(col["regret"], QUANTILES).round(2).tolist(),
            strict=True,
        )
    )
    return out


def compare(a: list[dict], b: list[dict]) -> dict:
    """Paired difference of subject `a` minus baseline `b` on the same positions."""
    match_a = np.array([r["match"] for r in a])
    match_b = np.array([r["match"] for r in b])
    d = np.array([x["regret"] - y["regret"] for x, y in zip(a, b, strict=True)])
    boot = stats.bootstrap_means(d)
    return {
        "match_diff": float(match_a.mean() - match_b.mean()),
        "match_diff_ci": stats.ci(match_a.astype(float) - match_b),
        "mcnemar": stats.mcnemar(match_a, match_b),
        "regret_diff": float(d.mean()),
        "regret_diff_ci": stats.ci(d),
        # one-sided bootstrap p for "a has lower regret than b"
        "regret_p_lower": float((boot >= 0).mean()),
    }
