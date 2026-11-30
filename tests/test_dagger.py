import json
import subprocess

import numpy as np
import pytest
from test_model import fake_records

from stackkit_net import engine
from stackkit_net.data import dagger, pack
from stackkit_net.data.generate import DEFAULT_CONFIG, Plan

RULE = {"every": 4, "margin_below": 0.25, "height_at_least": 10}


def test_query_rule():
    assert dagger.query_reasons(2_000_001, 5, 1.0, 3, RULE) == ["every"]
    assert dagger.query_reasons(2_000_001, 6, 1.0, 3, RULE) == []
    assert dagger.query_reasons(2_000_001, 6, 0.1, 10, RULE) == ["margin", "height"]
    assert dagger.top2_margin(np.array([1.0, 3.0, 2.5])) == pytest.approx(0.5)
    assert dagger.top2_margin(np.array([1.0])) == float("inf")


def test_round_seeds_disjoint_from_teacher_and_other_rounds(tmp_path):
    ck = tmp_path / "best.pt"
    ck.write_bytes(b"x")
    cfgs = [dagger.round_config(r, ck, 1000, RULE) for r in range(1, 6)]
    ranges = [range(c["seed_base"], c["seed_limit"]) for c in cfgs]
    assert all(a.stop <= b.start for a, b in zip(ranges, ranges[1:], strict=False))
    teacher = DEFAULT_CONFIG["seed_base"]
    assert ranges[0].start >= 2 * teacher  # v1: 1M + one seed per game, far below 2M
    plan = Plan(cfgs[0])
    seeds = [plan.next_game()["seed"] for _ in range(500)]
    assert all(s in ranges[0] for s in seeds) and len(set(seeds)) == 500
    assert cfgs[0]["dagger_round"] == 1 and cfgs[0]["beta"] == 0


def test_label_record_tags_round_and_rule():
    q = {"seed": 2_000_000, "move": 4, "dagger_round": 1, "query_rule": RULE, "query": ["every"]}
    ok = {"engineCommit": "c", "ratings": {"0|3|18": 1.5}, "terminal": False, "ms": 3.0}
    rec = dagger.label_record(q, ok | {"input": "board..."})
    assert rec["dagger_round"] == 1 and rec["query_rule"] == RULE and not rec["hard"]
    assert "input" not in rec and rec["ratings"] == ok["ratings"]
    bad = dagger.label_record(q, {"engineCommit": "c", "error": "boom"})
    assert bad["hard"] and bad["ratings"] == {} and bad["labelError"] == "boom"


def test_aggregate_rounds_split_by_game(tmp_path):
    teacher, _, af = fake_records(seed=0)
    student, _, af2 = fake_records(seed=1)
    student = [r | {"seed": r["seed"] + 2_000_000, "dagger_round": 1} for r in student]
    a, _ = pack.pack_records(teacher, af)
    b, _ = pack.pack_records(student, af2)
    del a["round"]  # a chunk packed before rounds existed
    for name, arrays in (("t", a), ("s", b)):
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "chunk-00000.npz", **arrays)
    d = pack.load(tmp_path / "t", tmp_path / "s")
    assert (np.bincount(d["round"]) == [40, 40]).all()
    assert d["off"][-1] + d["ncand"][-1] == len(d["rating"])
    val = pack.is_val(d["seed"], 0.3)
    assert not set(d["seed"][val]) & set(d["seed"][~val])  # no game in both splits
    with pytest.raises(ValueError, match="shares"):
        pack.load(tmp_path / "t", tmp_path / "t")


def test_load_drops_arrays_not_in_every_dir(tmp_path):
    a, _ = pack.pack_records(*fake_records(seed=0)[::2])
    recs, _, af = fake_records(seed=1)
    b, _ = pack.pack_records([r | {"seed": r["seed"] + 2_000_000} for r in recs], af)
    b["depth0"] = np.zeros(len(b["rating"]), dtype=np.float16)  # only one dir has depth0
    for name, arrays in (("a", a), ("b", b)):
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "chunk-00000.npz", **arrays)
    assert "depth0" not in pack.load(tmp_path / "a", tmp_path / "b")
    assert "depth0" in pack.load(tmp_path / "b")


def test_load_concatenates_chunks_per_array(tmp_path):
    rng = np.random.default_rng(0)
    chunks = []
    for i, n in enumerate((3, 5)):
        ncand = rng.integers(1, 4, n).astype(np.uint8)
        c = {"seed": np.arange(n) + 10 * i, "ncand": ncand, "rating": rng.random(ncand.sum())}
        if i:
            c["round"] = np.ones(n, dtype=np.uint8)  # the first chunk predates rounds
        np.savez(tmp_path / f"chunk-{i:05d}.npz", **c)
        chunks.append(c)
    d = pack.load(tmp_path)
    for k in ("seed", "ncand", "rating"):
        assert (d[k] == np.concatenate([c[k] for c in chunks])).all()
    assert d["round"].tolist() == [0] * 3 + [1] * 5
    assert d["off"].tolist() == [0, *np.cumsum(d["ncand"])[:-1]]


@pytest.mark.engine
def test_student_game_step_matches_afterstates():
    exe = engine.binary("student_game")
    proc = subprocess.Popen(
        [str(exe), "2000000", "18", "X.....", "6"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    with engine.Afterstates() as af:
        prev = prev_lines = None
        for line in proc.stdout:
            r = json.loads(line)
            if r.get("gameEnd"):
                break
            listed = af(r["board"], r["level"], r["lines"], r["curPiece"], "X.....")
            assert [list(c) for c in listed] == r["c"]
            if prev:  # the driver's next board is afterstates' resulting board for the choice
                rows = pack.board_rows(r["board"]).tolist()
                assert rows == prev[2] and r["lines"] == prev_lines + prev[1]
            prev, prev_lines = r["c"][len(r["c"]) // 2], r["lines"]
            proc.stdin.write(prev[0] + "\n")
            proc.stdin.flush()
    proc.stdin.close()
    assert proc.wait() == 0 and r == r | {"gameEnd": True, "moves": 6, "reason": "cap"}
    bad = subprocess.run([str(exe), "1", "18", "X.....", "3"], input="9|9|9\n", text=True,
                         capture_output=True)  # fmt: skip
    assert bad.returncode == 2 and "not a legal placement" in bad.stdout
