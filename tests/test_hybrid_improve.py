import json
import sys

import numpy as np
import pytest

from stackkit_net import engine
from stackkit_net import hybrid_improve as H
from stackkit_net.hybrid import played_keys
from stackkit_net.stage2 import gate

T_UP = [0, 0b0100000000, 0b1110000000, 0]  # T piece, flat side down, at x = 0
T_RIGHT = [0b0000010000, 0b0000011000, 0b0000010000, 0]


def test_shape_ignores_position():
    assert H.shape(T_UP) == H.shape([r >> 3 for r in T_UP[1:]] + [0])
    assert H.shape(T_UP) != H.shape(T_RIGHT) and len(H.shape(T_RIGHT)) == 4


def test_select_leaves_ignores_offset_and_scale():
    rng = np.random.default_rng(0)
    fe = rng.normal(0, 30, 500)
    v = 2.0 * fe + 40.0  # different offset and scale, no disagreement
    picks = H.select_leaves(fe, v, rng, 3, 1)
    assert len(picks) == 4 and max(g for _, _, g in picks) < 1e-6
    v[17], v[230] = v[17] + 90, v[230] - 60  # two misjudged leaves
    picks = H.select_leaves(fe, v, np.random.default_rng(1), 3, 2)
    assert [i for i, w, _ in picks if w == "top"][:2] == [17, 230]
    assert len({i for i, _, _ in picks}) == 5 and sum(w == "random" for _, w, _ in picks) == 2
    assert H.select_leaves(np.ones(3), np.array([1.0, 5, 2]), rng, 1, 0)[0][0] == 1
    assert H.select_leaves(np.zeros(0), np.zeros(0), rng, 3, 1) == []


def fake_rec():
    """Two leaves: a T placed on an empty board, and one on a board with a filled bottom row."""
    bottom = [0] * 19 + [0b1111111110]
    rows = [0] * 20 + [0] * 18 + [0b0100000000, 0b1110000000] + T_UP
    rows += bottom + bottom[:18] + [0b0100000000, 0b1111111110] + T_UP
    return {
        "meta": [18, 4, 2, 0, 18, 19, 7, 5, 0, 17],
        "rows": rows,
        "fe": [-1.0, 3.0],
        "pairs": [["0|1|18", 1.0, 1], ["0|2|18", -2000.0, 0], ["1|1|18", 2.0, 1]],
    }


def test_leaf_position_is_the_board_before_the_last_placement():
    shapes = {H.shape(T_UP): 4}
    p = H.leaf_position(fake_rec(), 1, shapes)
    assert p["board"] == "0" * 190 + "1111111110" and p["curPiece"] == 4
    assert (p["level"], p["lines"], p["nextPiece"]) == (19, 7, 5)
    rec = fake_rec()
    cfg = {"query_rule": {"top": 1, "random": 1}, "dagger_round": 11}
    g = {"seed": 9_700_003, "level": 18, "timeline": "X..."}
    seen = set()
    out = H.leaf_records((rec, np.array([5.0, 0.0]), {}), g, 8, np.random.default_rng(0), cfg,
                         shapes, seen)  # fmt: skip
    assert [r["move"] for r in out] == [800, 801] and {r["gameMove"] for r in out} == {8}
    assert {r["seed"] for r in out} == {9_700_003} and out[0]["dagger_round"] == 11
    again = H.leaf_records((rec, np.array([5.0, 0.0]), {}), g, 12, np.random.default_rng(0), cfg,
                           shapes, seen)  # fmt: skip
    assert again == []  # same positions: dropped


def test_rating_record_keeps_played_placements_only():
    rec = fake_rec()
    assert played_keys(rec) == {"0|1|18", "1|1|18"}
    pos = {"board": "0" * 200, "level": 18, "lines": 0, "cur_piece": 4, "next_piece": 2}
    r = H.rating_record((rec, None, {"0|1|18": 3.5, "0|2|18": -2000.0, "1|1|18": 1.25}), pos,
                        {"seed": 9_800_000, "level": 18, "timeline": "X....."}, 6,
                        {"dagger_round": 21})  # fmt: skip
    assert r["ratings"] == {"0|1|18": 3.5, "1|1|18": 1.25} and r["dagger_round"] == 21
    assert (r["curPiece"], r["nextPiece"], r["move"]) == (4, 2, 6)


def test_recorder_tracks_level29_and_searched_moves():
    calls = []

    class Fake:
        def evaluate(self, pos, placements):
            return [c[0] for c in placements], np.zeros(len(placements)), None

    rec = H.Recorder(Fake(), lambda m, pos: calls.append(m))
    for lvl, lines, pl in ((28, 220, [("a",)]), (29, 230, []), (29, 231, [("b",)])):
        rec.evaluate({"level": lvl, "lines": lines}, pl)
    assert calls == [0, 2] and rec.at29 == (230, 1)


def bench(spec, match, blunder, regret):
    pos = [{"index": i + 1, "match": m, "blunder": b, "regret": r}
           for i, (m, b, r) in enumerate(zip(match, blunder, regret, strict=True))]  # fmt: skip
    return {"sets": {"extended": {"agents": {spec: {"positions": pos}}}}}


def test_positions_gate():
    n = 400
    ref = bench("cur", [True] * n, [False] * n, [3.0] * n)
    ref["sets"]["extended"]["agents"]["live"] = bench("live", [True] * n, [False] * n, [1.0] * n)[
        "sets"
    ]["extended"]["agents"]["live"]
    better = bench(H.AGENT, [True] * n, [False] * n, [1.0] * n)
    g = H.gate_positions(better, ref, "cur")
    assert g["pass"] and g["sets"]["extended"]["regret"]["diff"] == -2.0
    worse_match = bench(H.AGENT, [i % 10 > 0 for i in range(n)], [False] * n, [1.0] * n)
    g = H.gate_positions(worse_match, ref, "cur")
    assert not g["pass"] and g["checks"] == {"regret": True, "blunders": True, "match": False}
    more_blunders = bench(H.AGENT, [True] * n, [i % 10 == 0 for i in range(n)], [1.0] * n)
    assert not H.gate_positions(more_blunders, ref, "cur")["checks"]["blunders"]
    same = bench(H.AGENT, [True] * n, [False] * n, [3.0] * n)
    assert not H.gate_positions(same, ref, "cur")["checks"]["regret"]


def games(topouts: int, n: int = 40):
    out = {}
    for s in range(n):
        top = s < topouts
        out[s] = {"seed": s, "lines": 300 if top else 1200, "lines29": 230, "moves29": 575,
                  "moves": 750 if top else 3000, "reason": "topout" if top else "cap"}  # fmt: skip
    return out


def test_games_gate_and_promotion(tmp_path):
    assert H.gate_games(games(10), games(10), games(5))["pass"]
    assert not H.gate_games(games(30), games(5))["pass"]  # significantly worse
    root = tmp_path / "runs" / "hybrid-improve"
    best_dir, new_dir = root / "leaf", root / "xit-1"
    for d, top, regret in ((best_dir, 10, 2.0), (new_dir, 2, 1.9)):
        d.mkdir(parents=True)
        (d / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games(top).values()))
        b = bench(H.AGENT, [True] * 50, [False] * 50, [regret] * 50)
        (d / "bench.json").write_text(json.dumps(b))
    H.write_best(root, "leaf", best_dir / "net" / "best.pt", best_dir)
    assert H.promote(root, "xit-1")["pass"]
    assert json.loads((root / "best.json").read_text())["name"] == "xit-1"
    (new_dir / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games(25).values()))
    H.write_best(root, "leaf", best_dir / "net" / "best.pt", best_dir)
    assert not H.promote(root, "xit-1")["pass"]
    assert json.loads((root / "best.json").read_text())["name"] == "leaf"
    assert "Promotion: FAIL" in H.report(root)


def test_promote_survival_default_is_unchanged():
    new, best = {"games": games(10)}, {"games": games(10)}
    new["extended"] = best["extended"] = bench("x", [True] * 5, [False] * 5, [1.0] * 5)["sets"][
        "extended"
    ]["agents"]["x"]["positions"]
    assert not gate.promote_survival(new, best)["pass"]  # equal: not better
    assert gate.promote_survival(new, best, hazard_margin=0.1)["pass"]  # but non-inferior


def test_cli_and_run_steps(tmp_path):
    assert H.cli("x", 1, seed_base=5, packed=["a", "b"]) == [
        "x", 1, "--seed-base", 5, "--packed", "a", "--packed", "b"
    ]  # fmt: skip
    out = tmp_path / "o.txt"
    ok = ("ok", ["-c", f"open(r'{out}', 'w').write('1')"], out)
    H.run_steps(tmp_path, [ok])
    assert (tmp_path / "done" / "ok").exists()
    out.unlink()
    H.run_steps(tmp_path, [ok])  # done: skipped
    assert not out.exists()
    with pytest.raises(SystemExit, match="exit 3"):
        H.run_steps(tmp_path, [("bad", ["-c", "import sys; sys.exit(3)"], out)])
    with pytest.raises(SystemExit, match="missing"):
        H.run_steps(tmp_path, [("none", ["-c", "pass"], tmp_path / "nothing")])
    assert not (tmp_path / "done" / "bad").exists() and sys.executable


def test_soft_target_covers_a_prefix():
    from stackkit_net.nn.train import soft_logits

    d = {"ncand": np.array([2, 3, 2]), "rating": np.array([1, 2, 3, 4, 5, -2000, 9], np.float16)}
    z = {"ncand": np.array([2, 3]), "rating": d["rating"][:5], "logp": np.arange(5.0)}
    s = soft_logits(z, d, tau=2.0, floor=-1000.0)
    assert np.allclose(s, [0, 1, 2, 3, 4, -500, 4.5])
    assert soft_logits(z | {"ncand": np.array([3, 2])}, d, 2.0, -1000.0) is None


@pytest.mark.engine
def test_leaf_queries_are_the_positions_before_the_leaf_placement():
    """Every leaf of a real search: its query position has a legal placement of the identified
    piece whose result is the leaf board (so the leaf's own placement gets a label)."""
    from stackkit_net.engine import Afterstates, decode_board
    from stackkit_net.hybrid import Hybrid

    shapes = H.piece_shapes()
    assert len(shapes) == 19 and set(shapes.values()) == set(range(7))
    path = engine.engine_dir() / "src/benchmark/data/benchmark_positions.jsonl"
    p = json.loads(path.read_text().splitlines()[3])
    pos = {"board": decode_board(p["board"]), "level": p["level"], "lines": p["lines"],
           "cur_piece": p["curPiece"], "next_piece": p["nextPiece"],
           "timeline": "X....."}  # fmt: skip
    hy = Hybrid(None, leaf_mix=0.0, playouts=7, length=3, breadth=4)
    try:
        hy.score(pos)
        rec, leaf, _ = hy.last
    finally:
        hy.close()
    assert len(leaf) == len(rec["fe"]) > 0
    with Afterstates() as af:
        for i in range(0, len(leaf), max(1, len(leaf) // 10)):
            q = H.leaf_position(rec, i, shapes)
            after = rec["rows"][44 * i + 20 : 44 * i + 40]
            placements = af(q["board"], q["level"], q["lines"], q["curPiece"], "X.....")
            assert any(c[2] == after for c in placements), f"leaf {i}"


def test_subprocess_entry_point_is_importable():
    """Child steps run `python -m MODULE`; `__name__` would be "__main__" when the module itself
    runs under -m, which python -m cannot resolve."""
    import importlib

    from stackkit_net import hybrid_improve

    assert importlib.util.find_spec(hybrid_improve.MODULE) is not None
