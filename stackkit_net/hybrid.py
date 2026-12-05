"""StackRabbit + network hybrid: StackRabbit's live search with the network's value head as the
playout leaf.

The engine_drivers/hybrid_lookup driver runs GET_LOCK_VALUE_LOOKUP's search (pairs, breadth,
repeat cap, canonical playouts; moves inside a playout use StackRabbit's fast eval as always)
and emits the final board of every normal playout end instead of scoring it. This module scores
all leaves of a request in one network call and redoes StackRabbit's aggregation in float32, in
the engine's order: playout reward + leaf, mean over playouts, + the pair's immediate reward,
max over second placements. Deaths, killscreen early evaluations and unplayed pairs keep the
engine's own scores.

Leaf score = leaf_mix * V + (1 - leaf_mix) * fastEval, where V is the stage-1 value head on the
leaf as a candidate placement: afterstate board, the next piece of the playout sequence, level
and lines before the last move, lines it cleared, tap speed and D-T features (the inputs of
nn.train.Data.batch). leaf_mix = 0 is live StackRabbit exactly (same ratings as label_batch,
rounded to 0.01 the same way).

Hybrid(...) is an agent for the oracle benchmark (callable) and for student games (evaluate()).
After each search, `last` holds (record, leaf scores, ratings) for callers that learn from it
(stackkit_net.hybrid_improve).
"""

from __future__ import annotations

import json
import subprocess
import time

import numpy as np
import torch

from stackkit_net.data.pack import cells, dt_features
from stackkit_net.engine import EngineError, binary, encode_request
from stackkit_net.nn import model as M


class HybridLookup:
    """A long-lived hybrid_lookup process: call with one pipe string, get its raw record.
    Use as a context manager. Not thread-safe."""

    def __enter__(self) -> HybridLookup:
        exe = str(binary("hybrid_lookup"))
        self.proc = subprocess.Popen(exe, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        return self

    def __exit__(self, *exc) -> None:
        self.proc.stdin.close()
        self.proc.wait()

    def __call__(self, pipe: str) -> dict:
        self.proc.stdin.write(pipe + "\n")
        self.proc.stdin.flush()
        r = json.loads(self.proc.stdout.readline() or '{"error":"hybrid_lookup exited"}')
        if "error" in r:
            raise EngineError(f"hybrid_lookup: {r['error']}")
        return r


def leaf_inputs(rec: dict, tlen: int):
    """A record's leaves -> (boards [L,1,20,10], feats [L,N_FEAT], dt [L,N_DT]) tensors."""
    meta = np.array(rec["meta"], dtype=np.int64).reshape(-1, 5)
    rows = np.array(rec["rows"], dtype=np.int64).reshape(-1, 44)
    before, after, piece = rows[:, :20], rows[:, 20:40], rows[:, 40:]
    level, lines, nxt, cleared, y = (torch.as_tensor(c) for c in meta.T)
    feats = M.candidate_features(nxt, level, lines, torch.full_like(level, tlen), cleared)
    boards = torch.as_tensor(cells(after)).float()[:, None]
    dt = torch.as_tensor(dt_features(after, piece, y.numpy(), before))
    return boards, feats, dt


def aggregate(rec: dict, leaf: np.ndarray) -> dict[str, float]:
    """StackRabbit's lookup math on a record, with `leaf` (float32, one per leaf) as the final
    evaluations. -> {key: rating rounded to 0.01} in the engine's map order."""
    f32 = np.float32
    s = np.array([np.nan if x is None else x for x in rec["s"]], dtype=f32)
    holes = np.isnan(s)
    s[holes] = np.array(rec["reward"], dtype=f32) + leaf.astype(f32)
    n, ratings, k = rec["n"], {}, 0
    for key, value, played in rec["pairs"]:
        if played:  # float32 running sum as getPlayoutScore, then / n and + immediateReward
            mean = np.cumsum(s[k : k + n], dtype=f32)[-1] / f32(n)
            value, k = f32(value) + mean, k + n
        if key not in ratings or f32(value) > ratings[key]:
            ratings[key] = f32(value)
    assert k == len(s), "playouts left over"
    return {key: float(f"{float(ratings[key]):.2f}") for key in rec["order"]}  # as %.2f


def played_keys(rec: dict) -> set[str]:
    """First placements with at least one played-out pair (the others carry only deathCoef)."""
    return {key for key, _, played in rec["pairs"] if played}


class Hybrid:
    """StackRabbit's live search (400 x 6, breadth 12 by default) with network leaves."""

    def __init__(self, checkpoint, leaf_mix: float = 1.0, device: str | None = None,
                 playouts: int = 400, length: int = 6, breadth: int = 12):  # fmt: skip
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = M.load(checkpoint, self.device) if leaf_mix and checkpoint else None
        self.leaf_mix, self.params = leaf_mix, (playouts, length, breadth)
        self.last = None  # (record, leaf scores, ratings) of the latest search
        self.lookup = HybridLookup().__enter__()
        self.stats = dict.fromkeys(
            ("moves", "leaves", "search_s", "lookup_s", "net_s", "total_s"), 0
        )

    def close(self) -> None:
        self.lookup.__exit__()

    def leaf_values(self, rec: dict, tlen: int) -> np.ndarray:
        """Leaf scores (float32) of a record: leaf_mix * V + (1 - leaf_mix) * fastEval."""
        fe = np.array(rec["fe"], dtype=np.float32)
        if not self.leaf_mix or not len(fe):
            return fe
        v = self.values(*leaf_inputs(rec, tlen)).astype(np.float32)
        a = np.float32(self.leaf_mix)
        return v if a == 1 else a * v + (np.float32(1) - a) * fe

    @torch.inference_mode()
    def values(self, boards, feats, dt) -> np.ndarray:
        """Value head on leaf inputs, in chunks (override to score elsewhere, e.g. a GPU
        server process)."""
        v = []
        for i in range(0, len(boards), 2048):
            x = (t[i : i + 2048].to(self.device) for t in (boards, feats, dt))
            _, vout, _ = self.net(*x)
            v.append(self.net.expected_value(vout).float().cpu())
        return torch.cat(v).numpy()

    def score(self, p: dict) -> dict[str, float]:
        t0 = time.perf_counter()
        rec = self.lookup(encode_request(p["board"], p["level"], p["lines"], p["cur_piece"],
                                         p["next_piece"], p["timeline"], *self.params))  # fmt: skip
        t1 = time.perf_counter()
        leaf = self.leaf_values(rec, len(p["timeline"]))
        ratings = aggregate(rec, leaf)
        self.last = rec, leaf, ratings
        t2 = time.perf_counter()
        st = self.stats
        st["moves"] += 1
        st["leaves"] += len(rec["fe"])
        st["search_s"] += rec["ms"] / 1000  # C++ search alone
        st["lookup_s"] += t1 - t0  # + pipe and JSON parse
        st["net_s"] += t2 - t1  # parse of the leaves + network + aggregation
        st["total_s"] += t2 - t0
        return ratings

    __call__ = score

    def evaluate(self, pos: dict, placements: list, d0=None):
        """Game agent (data.dagger.play_game): ratings per listed placement, -inf if unrated."""
        if not placements:
            return [], np.zeros(0), np.zeros(0)
        r = self.score(pos)
        keys = [c[0] for c in placements]
        x = np.array([r.get(k, -np.inf) for k in keys], dtype=float)
        return keys, x, x
