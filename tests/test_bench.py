import json
from math import comb, sqrt

import numpy as np
import pytest

from stackkit_net import engine
from stackkit_net.bench import agent, oracle, stats


def record(targets, level=18, index=1, source="teacher"):
    """Toy oracle record; targets = {key: (rating, se, n)} best-first."""
    (r1, s1, _), (r2, s2, _) = list(targets.values())[:2]
    position = {"level": level, "source": source, "index": index}
    return {"index": index, "position": position, "targets": targets, "best": next(iter(targets)),
            "gap": r1 - r2, "gap_se": sqrt(s1**2 + s2**2)}  # fmt: skip


TOY = record({"a": (30.0, 0.3, 8000), "b": (29.5, 0.3, 8000), "c": (20.0, 0.3, 8000),
              "d": (10.0, 2.0, 1000), "e": (29.0, 3.0, 1000)})  # fmt: skip


def test_score_metrics():
    best, close, miss, blunder = (oracle.score(TOY, k) for k in "abcd")
    assert (best["rank"], best["regret"], best["rank1"]) == (1, 0.0, True)
    # 0.5 <= 2 * sqrt(0.3^2 + 0.3^2) = 0.85: a within-margin match, not rank 1
    assert (close["rank"], close["match"], close["within_margin"], close["rank1"]) == (
        2, True, True, False)  # fmt: skip
    assert (miss["regret"], miss["match"], miss["blunder"]) == (10.0, False, False)
    assert (blunder["regret"], blunder["blunder"], blunder["rank"]) == (20.0, True, 5)
    unrated = oracle.score(TOY, "zz")
    assert (unrated["rated"], unrated["blunder"], unrated["regret"]) == (False, True, 20.0)
    assert oracle.score(TOY, None)["blunder"]


def test_summarize_toy():
    results = [oracle.score(TOY, k) for k in ["a", "b", "c", "d", "zz"]]
    s = oracle.summarize([TOY] * 5, results)
    assert s["match"]["mean"] == pytest.approx(2 / 5)
    assert s["rank1"]["mean"] == pytest.approx(1 / 5)
    assert s["regret"]["mean"] == pytest.approx((0 + 0.5 + 10 + 20 + 20) / 5)
    assert s["blunder_rate"]["mean"] == pytest.approx(2 / 5)
    assert s["top3"]["mean"] == pytest.approx(2 / 5)  # "c" is rank 4: "e" outrates it
    assert s["mrr"]["mean"] == pytest.approx((1 + 1 / 2 + 1 / 4 + 1 / 5 + 0) / 5)
    assert (s["n_unrated"], s["n_undersampled"]) == (1, 1)
    assert s["n_decisive"] == 0 and s["decisive_match"]["mean"] is None  # gap 0.5 < 0.85


def test_rerate_undersampled_choice():
    # "e" has only round-1 playouts; its wide SE makes it a within-margin match as published
    assert oracle.score(TOY, "e")["match"] and oracle.score(TOY, "e")["undersampled"]
    calls = []

    def rerate(position, key, playouts):
        calls.append((key, playouts))
        return 28.0, 0.3

    r = oracle.score(TOY, "e", rerate)
    assert calls == [("e", 8000)]
    assert (r["match"], r["regret"], r["rerated"]) == (False, 2.0, [28.0, 0.3])
    oracle.score(TOY, "b", rerate)  # fully sampled: not re-rated
    assert len(calls) == 1


def test_mcnemar_exact():
    a = np.array([1] * 10 + [0] * 2 + [1] * 5 + [0] * 3, bool)
    b = np.array([0] * 10 + [1] * 2 + [1] * 5 + [0] * 3, bool)
    m = stats.mcnemar(a, b)
    tail = (comb(12, 10) + comb(12, 11) + comb(12, 12)) / 2**12
    assert (m["only_a"], m["only_b"]) == (10, 2)
    assert m["p"] == pytest.approx(2 * tail) and m["p_greater"] == pytest.approx(tail)
    assert stats.mcnemar(b, a)["p_greater"] == pytest.approx(1 - 13 / 2**12)  # P(X >= 2)
    assert stats.mcnemar(a, a) == {"only_a": 0, "only_b": 0, "p": 1.0, "p_greater": 1.0}


def test_bootstrap_deterministic():
    x = np.random.default_rng(0).normal(size=200)
    assert stats.ci(x) == stats.ci(x)
    lo, hi = stats.ci(x)
    assert lo < x.mean() < hi
    assert stats.ci(x, seed=1) != stats.ci(x)
    assert stats.ci(np.array([])) is None


def test_compare_paired():
    good = [oracle.score(TOY, "a")] * 18 + [oracle.score(TOY, "c")] * 2
    bad = [oracle.score(TOY, "c")] * 18 + [oracle.score(TOY, "a")] * 2
    c = oracle.compare(good, bad)
    assert c["mcnemar"]["only_a"] == 18 and c["mcnemar"]["only_b"] == 2
    assert c["match_diff"] == pytest.approx(0.8)
    assert c["regret_diff"] == pytest.approx(-8.0) and c["regret_diff_ci"][1] < 0
    assert c["regret_p_lower"] < 0.05


def test_strata():
    rows = [(1, 18, "teacher"), (2, 19, "student"), (3, 28, "teacher"),
            (4, 29, "teacher"), (5, 39, "teacher"), (6, 18, "teacher")]  # fmt: skip
    recs = [record({"a": (g, 0.1, 1), "b": (0.0, 0.1, 1)}, lv, source=src) for g, lv, src in rows]
    s = oracle.strata(recs)
    assert s["level"] == ["18", "19-28", "19-28", "29+", "29+", "18"]
    assert s["source"].count("student") == 1
    assert s["difficulty"] == ["hard", "hard", "medium", "medium", "easy", "easy"]


def test_choose_argmax_first_on_tie():
    assert agent.choose({"x": 1.0, "y": 2.0, "z": 2.0}) == "y"
    assert agent.choose({}) is None


def test_load_rejects_unknown_agent():
    with pytest.raises(ValueError):
        agent.load("nope")
    assert agent.load("stackkit_net.bench.agent:choose") is agent.choose


# --- engine-backed: the published oracle files ship with the StackRabbit clone ---


@pytest.mark.engine
@pytest.mark.parametrize("name", ["standard", "hard"])
def test_oracle_targets(name):
    """Task 2.1: 200 positions per set, per-first-placement targets (max over second),
    and the oracle's `best` pair maps to the top target."""
    header, recs = oracle.load_set(name)
    assert header["engineCommit"] == "677afdf"
    assert len(recs) == 200 and sorted(r["index"] for r in recs) == list(range(1, 201))
    raw = (engine.engine_dir() / oracle.SETS[name]).read_text().splitlines()
    for r, line in zip(recs, raw[1:], strict=True):
        pairs = json.loads(line)["ratings"]
        assert set(r["targets"]) == {p[0] for p in pairs}
        for key, (rating, _, _) in r["targets"].items():
            assert rating == max(p[2] for p in pairs if p[0] == key)
        assert r["targets"][r["best"]][0] == max(t[0] for t in r["targets"].values())
        assert len(r["position"]["board"]) == 200


@pytest.mark.engine
def test_oracle_keys_match_label_batch():
    """Every first placement the oracle rates is a key depth-0 label_batch emits."""
    sr = agent.load("depth0")
    for name in ("standard", "hard"):
        _, recs = oracle.load_set(name)
        scores = sr.score_many([r["position"] for r in recs])
        assert all(set(r["targets"]) <= set(s) for r, s in zip(recs, scores, strict=True))


@pytest.mark.engine
def test_depth0_reproduces_stackrabbit_harness():
    """Depth-0 StackRabbit at the pin: 158/200 (79.0%), identical per position to
    StackRabbit's own run_agent (GET_LOCK_VALUE_LOOKUP 0 0 12) built at e173f46. The 77.5%
    (155/200) in docs/benchmark_hard_positions.md was measured at an earlier commit."""
    _, recs = oracle.load_set("standard")
    runs = [oracle.run(agent.load("depth0"), recs) for _ in range(2)]
    assert runs[0] == runs[1]
    assert sum(r["match"] for r in runs[0]) == 158
