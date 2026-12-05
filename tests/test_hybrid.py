import json

import numpy as np
import pytest

from stackkit_net import engine
from stackkit_net.bench.agent import choose
from stackkit_net.data.pack import cells
from stackkit_net.engine import decode_board, encode_request
from stackkit_net.hybrid import Hybrid, HybridLookup, aggregate, leaf_inputs
from stackkit_net.nn import model as M


def test_aggregate_math():
    """float32 running playout mean + immediate reward, max over pairs, unplayed = fixed."""
    rec = {
        "order": ["b", "a"],
        "pairs": [["a", 1.5, 1], ["b", 2.0, 1], ["a", -2000, 0], ["a", 0.25, 1]],
        "n": 2,
        "s": [None, -3.0, None, None, 5.0, None],
        "reward": [1.0, 0.5, 0.0, 2.0],
        "fe": [0, 0, 0, 0],
    }
    leaf = np.array([10, 20, 30, 1e-3], dtype=np.float32)
    # a: (11 - 3) / 2 + 1.5 = 5.5; b: (20.5 + 30) / 2 + 2 = 27.25; a again: (5 + 2.001) / 2 + .25
    out = aggregate(rec, leaf)
    assert list(out) == ["b", "a"]
    assert out == {"b": 27.25, "a": 5.5}


def positions(n):
    path = engine.engine_dir() / "src/benchmark/data/benchmark_positions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()[1 : n + 1]]
    return [
        {"board": decode_board(p["board"]), "level": p["level"], "lines": p["lines"],
         "cur_piece": p["curPiece"], "next_piece": p["nextPiece"],
         "timeline": "X....." if i % 2 else "X..."}
        for i, p in enumerate(rows)
    ]  # fmt: skip


@pytest.mark.engine
def test_hybrid_golden_equals_label_batch():
    """Golden test: with every leaf scored by StackRabbit's own fastEval (leaf_mix 0), the
    hybrid's ratings equal label_batch's live (400 x 6, breadth 12) ratings exactly (both
    rounded to 0.01 by the same %.2f, same key order), so it also chooses the same move."""
    ps = positions(30)
    pipes = [
        encode_request(p["board"], p["level"], p["lines"], p["cur_piece"], p["next_piece"],
                       p["timeline"], 400, 6, 12)
        for p in ps
    ]  # fmt: skip
    labels = engine.label_batch(pipes)
    h = Hybrid(None, leaf_mix=0)
    try:
        for p, label in zip(ps, labels, strict=True):
            r = h(p)
            assert list(r.items()) == list(label["ratings"].items())
            assert choose(r) == choose(label["ratings"])
    finally:
        h.close()
    assert h.stats["moves"] == 30 and h.stats["leaves"] > 0


@pytest.mark.engine
def test_hybrid_leaves_and_network(tmp_path):
    """Leaves are consistent afterstates, and a network scores every one of them."""
    p = positions(1)[0]
    with HybridLookup() as hl:
        rec = hl(encode_request(p["board"], p["level"], p["lines"], p["cur_piece"],
                                p["next_piece"], p["timeline"], 20, 6, 12))  # fmt: skip
    meta = np.array(rec["meta"]).reshape(-1, 5)
    rows = np.array(rec["rows"]).reshape(-1, 44)
    before, after, piece = rows[:, :20], rows[:, 20:40], rows[:, 40:]
    assert len(meta) == len(rec["fe"]) == sum(x is None for x in rec["s"]) > 0
    assert len(rec["s"]) == rec["n"] * sum(played for _, _, played in rec["pairs"])
    filled = [cells(b).sum(axis=(1, 2)) for b in (before, after)]
    assert (filled[1] == filled[0] + 4 - 10 * meta[:, 3]).all()
    rows_y = np.clip(meta[:, 4, None] + np.arange(4), 0, 19)
    assert not (np.take_along_axis(before, rows_y, 1) & piece).any()  # piece fits the board
    assert set(meta[:, 2]) <= set(range(7))
    boards, feats, dt = leaf_inputs(rec, len(p["timeline"]))
    assert boards.shape == (len(meta), 1, 20, 10) and dt.shape == (len(meta), M.N_DT)
    M.save(M.Net(channels=8, hidden=16), tmp_path / "net.pt")
    h = Hybrid(tmp_path / "net.pt", leaf_mix=1, device="cpu", playouts=20)
    try:
        r = h(p)
    finally:
        h.close()
    assert set(r) == set(rec["order"]) and all(np.isfinite(list(r.values())))
