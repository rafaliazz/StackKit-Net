"""Extended oracle set: loaders, board encoder, pre-registered sampler, ceiling."""

import gzip
import json

import numpy as np
import pytest

from stackkit_net import engine
from stackkit_net.bench import extended, oracle, stats

RAT = [("a", "x", 3.0, 0.1, 8000), ("b", "x", 1.0, 0.1, 1000)]


def oracle_line(index, ratings, **extra):
    """Oracle position line; ratings = [(first, second, rating, se, n)] best-first."""
    r = {"index": index, "board": "20,,0", "level": 18, "lines": 0, "curPiece": 0,
         "nextPiece": 1, "aiMode": -1, "best": list(ratings[0][:2]),
         "ratings": [list(x) for x in ratings]} | extra  # fmt: skip
    return json.dumps(r)


def write_oracle(path, lines, timeline="per-position"):
    head = json.dumps({"type": "oracle", "timeline": timeline, "engineCommit": "e173f46"})
    path.write_text("\n".join([head, *lines]) + "\n")


def test_load_per_position_timeline_sorted_and_published_dir(tmp_path):
    lines = [oracle_line(2, RAT, timeline="X...", source="student"), oracle_line(1, RAT)]
    write_oracle(tmp_path / "oracle_positions.jsonl", lines, timeline="X.....")
    _, recs = oracle.load_set("standard", tmp_path)
    assert [r["index"] for r in recs] == [1, 2]  # completion order -> index order
    assert [r["position"]["timeline"] for r in recs] == ["X.....", "X..."]
    assert [r["position"]["source"] for r in recs] == ["teacher", "student"]
    assert recs[0]["best_pair"] == ["a", "x"]


def test_load_extended_stops_at_first_incomplete_batch(tmp_path):
    write_oracle(tmp_path / "batch-01.jsonl", [oracle_line(i, RAT) for i in (1, 2)])
    write_oracle(tmp_path / "batch-02.jsonl", [oracle_line(i, RAT) for i in (3, 4)])
    write_oracle(tmp_path / "batch-03.jsonl", [oracle_line(5, RAT)])  # still running
    write_oracle(tmp_path / "batch-05.jsonl", [oracle_line(i, RAT) for i in (9, 10)])  # gap
    header, recs = oracle.load_extended(tmp_path, batch=2)
    assert header["batches"] == 2 and [r["index"] for r in recs] == [1, 2, 3, 4]


def test_unrated_positions_are_skipped_but_complete_their_batch(tmp_path):
    dead = json.dumps({"index": 2, "board": "20,,0", "level": 29, "lines": 0, "curPiece": 0,
                       "nextPiece": 1, "aiMode": -1, "best": None, "ratings": []})  # fmt: skip
    write_oracle(tmp_path / "batch-01.jsonl", [oracle_line(1, RAT), dead])
    write_oracle(tmp_path / "batch-02.jsonl", [oracle_line(i, RAT) for i in (3, 4)])
    header, recs = oracle.load_extended(tmp_path, batch=2)
    assert header["batches"] == 2 and header["unrated"] == 1
    assert [r["index"] for r in recs] == [1, 3, 4]


def test_wilson():
    assert stats.wilson(0, 0) is None
    lo, hi = stats.wilson(160, 200)
    assert lo == pytest.approx(0.7389, abs=1e-3) and hi == pytest.approx(0.8505, abs=1e-3)


def test_encode_board_roundtrip():
    rng = np.random.default_rng(0)
    for empty, well in [(20, 0), (0, 0), (5, 3), (12, 8), (0, 20)]:
        rows = ["0" * 10] * empty
        rows += ["".join(rng.choice(["0", "1"], 10)) for _ in range(20 - empty - well)]
        rows += ["1" * 9 + "0"] * well
        board = "".join(rows)
        assert engine.decode_board(engine.encode_board(board)) == board
    assert engine.encode_board("0" * 190 + "1" * 9 + "0") == "19,,1"


def test_ceiling_self_agreement(tmp_path):
    a = [("a", "x", 30.0, 0.3, 8000), ("b", "y", 29.8, 0.3, 8000), ("c", "z", 20.0, 0.3, 1000)]
    same = [("a", "y", 30.1, 0.3, 8000), ("b", "y", 29.0, 0.3, 8000), ("c", "z", 20, 0.3, 1000)]
    close = [("b", "y", 30.1, 0.3, 8000), ("a", "x", 29.9, 0.3, 8000), ("c", "z", 20, 0.3, 1000)]
    far = [("c", "z", 31.0, 0.3, 8000), ("a", "x", 29.0, 0.3, 8000), ("b", "y", 28, 0.3, 1000)]
    write_oracle(tmp_path / "a.jsonl", [oracle_line(i, a) for i in (1, 2, 3)])
    lines = [oracle_line(1, same), oracle_line(2, close), oracle_line(3, far)]
    write_oracle(tmp_path / "b.jsonl", lines)
    rep = extended.ceiling(tmp_path / "a.jsonl", tmp_path / "b.jsonl")
    d = rep["reseed_best_in_canonical"]
    # 1: same first placement (exact); 2: "b" within margin of "a"; 3: "c" far below
    assert (d["exact_first"]["k"], d["match"]["k"], d["match"]["n"]) == (1, 2, 3)
    assert rep["exact_pair"]["k"] == 0  # position 1: same first placement, other second
    assert d["match"]["wilson95"] == stats.wilson(2, 3)


def gz(path, recs):
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)


def pos(seed, move, **kw):
    return {"seed": seed, "move": move, "startLevel": 18, "board": "0" * 200, "level": 18,
            "lines": 0, "curPiece": 2, "nextPiece": 3, "timeline": "X....."} | kw  # fmt: skip


def test_sample_preregistered_order(tmp_path, monkeypatch):
    teacher, student, old = (tmp_path / d for d in ("teacher", "student", "old"))
    for d in (teacher, student, old):
        d.mkdir()
    tcfg = {"seed_base": 5_000_000, "engine_commit": "e173f46"}
    (teacher / "config.json").write_text(json.dumps(tcfg))
    scfg = {"checkpoint": "c.pt", "checkpoint_sha256": "h", "query_rule": {"every": 8}}
    (student / "config.json").write_text(json.dumps(scfg))
    recs = [pos(5_000_000 + g, m, terminal=False) for g in range(3) for m in (0, 8, 16)]
    gz(teacher / "labels-s-w00.jsonl.gz", recs + [pos(5_000_000, 20, terminal=True)])
    gz(student / "queries-s.jsonl.gz", [pos(6_000_000 + g, m) for g in range(2) for m in (3, 11)])
    ends = [{"seed": 6_000_000 + g, "gameEnd": True} for g in range(2)]
    (student / "games-s.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ends))
    (old / "games-x.jsonl").write_text(json.dumps({"seed": 1_000_000}) + "\n")
    monkeypatch.setattr(extended, "BATCH", 2)
    out = tmp_path / "ext"

    extended.sample(out, teacher, student, [old], n=6, seed=7)
    lines = [json.loads(x) for x in (out / "positions.jsonl").read_text().splitlines()]
    assert lines[0]["orderSeed"] == 7 and lines[0]["counts"] == {"teacher": 4, "student": 2}
    assert [p["index"] for p in lines[1:]] == list(range(1, 7))
    assert all(p["board"] == "20,,0" and p["source"] in ("teacher", "student") for p in lines[1:])
    assert not any(p["move"] == 20 for p in lines[1:] if p["source"] == "teacher")  # terminal
    batch2 = (out / "positions" / "batch-02.jsonl").read_text().splitlines()
    assert [json.loads(x).get("index") for x in batch2] == [None, 3, 4]
    with pytest.raises(SystemExit):  # pre-registered: never rewritten
        extended.sample(out, teacher, student, [old], n=6, seed=8)

    (old / "games-y.jsonl").write_text(json.dumps({"seed": 6_000_001}) + "\n")
    with pytest.raises(SystemExit, match="also in"):
        extended.sample(tmp_path / "ext2", teacher, student, [old], n=6, seed=7)
