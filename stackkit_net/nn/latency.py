"""CPU latency benchmark (task 3.5, move-policy spec): median and p95 policy time per move over
N positions, with the engine's legal-move enumeration timed separately.

Policy time = featurizing the engine's placements + the network forward + choosing the argmax.
For models with a depth-0 input, the depth-0 lookup (an engine call) is timed separately too.
--search K times the search-wrapper mode (nn/search.py) instead, labelled "search-kK"; its
policy time includes the engine enumerations of the next piece for the K kept placements.

Usage: python -m stackkit_net.nn.latency CHECKPOINT DATASET [--n 1000] [--threads 1] [--search K]
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from stackkit_net.data.generate import read_records
from stackkit_net.nn.model import Agent
from stackkit_net.nn.search import Search


def positions(dataset: Path, n: int):
    recs = (r for r in read_records(dataset) if r["ratings"])
    return [
        {
            "board": r["board"],
            "level": r["level"],
            "lines": r["lines"],
            "cur_piece": r["curPiece"],
            "next_piece": r["nextPiece"],
            "timeline": r["timeline"],
        }
        for r in islice(recs, n)
    ]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--search", type=int, default=0, help="search-wrapper mode with this k")
    ap.add_argument("--reward", action="store_true", help="search with the root reward")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    agent = (
        Search(a.checkpoint, a.search, reward=a.reward) if a.search else Agent(a.checkpoint, "cpu")
    )
    pos = positions(a.dataset, a.n)
    for p in pos[:20]:  # warm-up
        agent.evaluate(p, agent.placements(p))
    enum_ms, policy_ms, ncand, d0_ms = [], [], [], []
    for p in pos:
        t0 = time.perf_counter()
        placements = agent.placements(p)
        enum_ms.append((time.perf_counter() - t0) * 1e3)
        d0 = None
        if agent.lookup and placements:
            t = time.perf_counter()
            d0 = agent.depth0(p, [pl[0] for pl in placements])
            d0_ms.append((time.perf_counter() - t) * 1e3)
        t1 = time.perf_counter()
        keys, logits, _ = agent.evaluate(p, placements, d0)
        _ = keys[int(np.argmax(logits))]
        t2 = time.perf_counter()
        policy_ms.append((t2 - t1) * 1e3)
        ncand.append(len(placements))
    agent.close()

    def stats(x):
        return {
            "median": round(float(np.median(x)), 3),
            "p95": round(float(np.quantile(x, 0.95)), 3),
        }

    print(
        json.dumps(
            {
                "mode": f"search-{'reward-' * a.reward}k{a.search}" if a.search else "policy",
                "positions": len(pos),
                "threads": a.threads,
                "mean_candidates": round(float(np.mean(ncand)), 1),
                "policy_ms": stats(policy_ms),
                "engine_enumeration_ms": stats(enum_ms),
                **({"engine_depth0_ms": stats(d0_ms)} if d0_ms else {}),
                "params": sum(p.numel() for p in agent.model.parameters()),
            }
        )
    )


if __name__ == "__main__":
    main()
