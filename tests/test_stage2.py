import json

import numpy as np
import pytest
import torch

from stackkit_net.nn import model as M
from stackkit_net.nn.search import TRANSITION
from stackkit_net.stage2 import gate as G
from stackkit_net.stage2 import gumbel as S
from stackkit_net.stage2.play import nstep_targets

EMPTY = "0" * 200


def expansion(req, logits, reward, value, cleared=None):
    m = len(logits)
    v = len(req.variants)
    return S.Expansion(
        [f"0|{i}|0" for i in range(m)],
        np.array(cleared if cleared is not None else [0] * m),
        [[0] * 19 + [i] for i in range(m)],
        np.tile(np.array(logits, float), (v, 1)),
        np.tile(np.array(reward, float), (v, 1)),
        np.tile(np.array(value, float), (v, 1)),
        req,
    )


def root_req(nxt=4):
    return S.Request(EMPTY, 18, 0, 2, "X.....", (nxt,))


def test_improved_policy_is_softmax_of_logits_plus_sigma_of_normalised_q():
    req = root_req()
    e = expansion(req, [1.0, 0.0, -1.0], [0, 0, 0], [10.0, 30.0, 20.0])
    d = S.Decision(e, 0, gamma=1.0)
    qn = np.array([0.0, 1.0, 0.5])  # min-max normalised Q
    want = np.exp([1.0 + 5 * qn[0], 0.0 + 5 * qn[1], -1.0 + 5 * qn[2]])  # (50 + 0) * 0.1 = 5
    np.testing.assert_allclose(S.softmax(d.improved()), want / want.sum())
    assert d.value == pytest.approx(S.softmax(d.improved()) @ [10, 30, 20])
    d.visits[:] = [0, 10, 0]
    np.testing.assert_allclose(d.improved() - e.logits[0], 6 * qn)  # (50 + 10) * 0.1
    assert np.all(S.normalize(np.array([3.0, 3.0])) == 0)  # constant Q: the prior unchanged


def test_chance_backup_adds_reward_and_weights_next_pieces():
    gamma = 0.9
    req = S.Request(EMPTY, 18, 0, 4, "X.....", tuple(range(7)))
    e = expansion(req, [0.0], [2.0], [10.0])
    e.value[0, 0] = 100.0  # worth 100 only if an I (piece 0) comes next
    c = S.Chance(4, e, gamma)  # T is placed; next is drawn from P(. | T)
    per_piece = 2.0 + gamma * np.array([100.0] + [10.0] * 6)  # one child: value = its Q
    assert c.value == pytest.approx(TRANSITION[4] @ per_piece)
    assert S.Chance(4, None, gamma).value == 0  # no placement for the piece: top-out


def fake_world(values: dict, rewards: dict | None = None, logits=(2.0, 1.0, 0.5, 0.0)):
    """Evaluator: every request has len(logits) placements; the value of placement i on any
    board is values[i] (rewards[i]); the root's placements lead to boards keyed by index."""
    rewards = rewards or {}
    log = []

    def evaluate(reqs):
        out = []
        for r in reqs:
            log.append(r)
            m = len(logits)
            out.append(expansion(r, logits, [rewards.get(i, 0.0) for i in range(m)],
                                 [values.get(i, 0.0) for i in range(m)]))  # fmt: skip
        return out

    return evaluate, log


def run(gen, evaluate):
    return next(iter(S.drive([gen], evaluate, 1)))[1]


def test_sequential_halving_visits_and_choice():
    # Root placement 2 is the best by value but third by prior; search should find it.
    evaluate, log = fake_world({0: 0.0, 1: 1.0, 2: 5.0, 3: 9.0})
    res = run(S.search(root_req(), sims=8, m=3, gamma=0.9), evaluate)
    # m = 3 -> 2 phases: 3 x 1 visit, then the best 2 x 2 visits = 7 simulations
    assert res.sims == 7 and len(log) == 1 + 7
    assert res.choice in (0, 1, 2)  # never outside the Gumbel top-m
    assert res.policy.sum() == pytest.approx(1)
    no_search = run(S.search(root_req(), sims=0, m=3, gamma=0.9), evaluate)
    assert no_search.choice == 0 and no_search.sims == 0  # sims = 0: the policy's argmax


def test_search_prefers_the_root_reward_the_value_cannot_see():
    # Equal priors and equal afterstate values; only root placement 1 clears lines (reward).
    evaluate, _ = fake_world({}, {1: 1.2}, logits=(0.0, 0.0, 0.0))
    res = run(S.search(root_req(), sims=4, m=3, gamma=0.9), evaluate)
    assert res.key == "0|1|0"
    assert np.argmax(res.policy) == 1


def test_gumbel_noise_changes_the_candidate_set():
    evaluate, _ = fake_world({})
    g = np.array([0.0, 0.0, 0.0, 10.0])  # pushes the lowest-prior placement into the top-m
    res = run(S.search(root_req(), sims=0, m=3, gamma=0.9, gumbel=g), evaluate)
    assert res.choice == 3


def test_nstep_targets():
    g = 0.5
    r = [1.0, 2.0, 4.0, 8.0]
    v = [10.0, 20.0, 30.0, 40.0]
    z, mask = nstep_targets(r, v, g, n=2, terminal=False)
    assert z[0] == pytest.approx(2 + g * 4 + g**2 * 30)
    assert z[1] == pytest.approx(4 + g * 8 + g**2 * 40)
    assert z[2] == pytest.approx(8 + g * 40)  # truncated at the end: bootstrap from the last
    assert list(mask) == [True, True, True, False]  # last move of a capped game: no target
    z, mask = nstep_targets(r, v, g, n=0, terminal=True)  # Monte Carlo after a top-out
    assert z[0] == pytest.approx(2 + g * 4 + g**2 * 8) and z[3] == 0 and mask.all()
    z, mask = nstep_targets(r, [np.nan] * 4, g, n=0, terminal=False, tol=0.3)
    assert list(mask) == [True, True, False, False]  # unknown bootstrap weighs g^k <= 0.3
    assert z[0] == pytest.approx(2 + g * 4 + g**2 * 8)


def test_h_rescaling_round_trip_and_points():
    x = torch.tensor([-5.0, 0.0, 0.5, 30.0, 900.0])
    torch.testing.assert_close(M.h_inv(M.h(x)), x, rtol=1e-4, atol=1e-3)
    p = M.points(torch.tensor([0, 1, 4]), torch.tensor([18, 18, 29]))
    torch.testing.assert_close(p, torch.tensor([0.0, 0.76, 36.0]))


def results(match, regret, start=1):
    return [{"index": start + i, "match": bool(m), "regret": float(r)}
            for i, (m, r) in enumerate(zip(match, regret, strict=True))]  # fmt: skip


def seeded(lines):
    return {s: {"seed": s, "lines": x} for s, x in enumerate(lines)}


def test_promotion_rejects_a_worse_iteration_and_keeps_an_equal_one():
    rng = np.random.default_rng(0)
    n = 2000
    best_reg = rng.exponential(5, n)
    best_lines = rng.geometric(1 / 240, 150).astype(float)
    best = {m: {"extended": results(np.ones(n), best_reg), "games": seeded(best_lines)}
            for m in ("1ply", "search")}  # fmt: skip
    same = {m: {"extended": results(np.ones(n), best_reg), "games": seeded(best_lines)}
            for m in ("1ply", "search")}  # fmt: skip
    assert G.promote(same, best)["promote"]
    worse = {k: dict(v) for k, v in same.items()}
    worse["search"] = {"extended": results(np.ones(n), best_reg + rng.exponential(2, n)),
                       "games": seeded(best_lines)}  # fmt: skip
    d = G.promote(worse, best)
    assert not d["promote"] and not d["modes"]["search"]["regret"]["pass"]
    shorter = {k: dict(v) for k, v in same.items()}
    shorter["1ply"] = {"extended": results(np.ones(n), best_reg),
                       "games": seeded(best_lines * 0.7)}  # fmt: skip
    assert not G.promote(shorter, best)["promote"]
    assert not G.promote({"1ply": same["1ply"]}, best)["promote"]  # search mode missing


def test_gate_refuses_below_threshold_and_on_the_standard_set_alone(tmp_path):
    n = 2000
    depth0 = results(np.arange(n) % 10 < 7, np.full(n, 6.0))
    good = results(np.arange(n) % 10 < 8, np.full(n, 5.0))
    lines = seeded(np.full(150, 200.0))
    g = G.gate(good, depth0, lines, lines)
    assert g["pass"] and g["match"]["stopped_at_look"] == 1
    tie = results(np.arange(n) % 10 < 7, np.full(n, 6.0))  # extended set: no better
    g = G.gate(tie, depth0, lines, lines)
    assert not g["pass"] and not g["match"]["pass"] and not g["regret"]["pass"]
    g = G.gate(good, depth0, seeded(np.full(150, 150.0)), lines)  # games inferior
    assert not g["pass"] and not g["games"]["pass"]
    worse_regret = results(np.arange(n) % 10 < 8, np.full(n, 6.0))
    assert not G.gate(worse_regret, depth0, lines, lines)["pass"]
    assert G.gate(worse_regret, depth0, lines, lines, {"regret"})["pass"]  # explicit waiver

    # CLI: a subject far above depth-0 on the standard set but tied on the extended set
    std = {a: {"overall": {"match": {"mean": m}}} for a, m in (("net", 0.95), ("depth0", 0.79))}
    ext = {"net": {"positions": tie}, "depth0": {"positions": depth0}}
    rep = {"sets": {"standard": {"agents": std}, "extended": {"agents": ext}}}
    (tmp_path / "r.json").write_text(json.dumps(rep))
    for name in ("a", "b"):
        (tmp_path / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in lines.values()) + "\n"
        )
    from stackkit_net.stage2.__main__ import main

    argv = ["gate", "--report", str(tmp_path / "r.json"), "--subject", "net",
            "--games-subject", str(tmp_path / "a.jsonl"),
            "--games-baseline", str(tmp_path / "b.jsonl")]  # fmt: skip
    assert main(argv) == 1


def test_reward_head_and_stage2_init(tmp_path):
    torch.manual_seed(0)
    M.save(M.Net(channels=8, blocks=1, bins=16), tmp_path / "s1.pt")
    from stackkit_net.stage2.train import init_stage2

    init_stage2(tmp_path / "s1.pt", tmp_path / "s2.pt", -1.0, 30.0)
    old, new = M.load(tmp_path / "s1.pt"), M.load(tmp_path / "s2.pt")
    boards = torch.rand(5, 1, 20, 10).round()
    feats = M.candidate_features(*(torch.zeros(5, dtype=torch.long) for _ in range(5)))
    dt = torch.zeros(5, M.N_DT)
    with torch.no_grad():
        lo, _, _ = old(boards, feats, dt)
        ln, vout, rout = new.outputs(new.pooled(boards), feats, dt)
    torch.testing.assert_close(lo, ln)  # policy unchanged
    assert rout.shape == (5, 5) and torch.all(rout == 0)  # zero-initialised reward head
    v = new.expected_value(vout)
    assert torch.allclose(v, v[0])  # constant value until trained


@pytest.mark.engine
def test_search_agent_picks_legal_placements_and_selfplay_records(tmp_path):
    from stackkit_net.engine import Afterstates
    from stackkit_net.stage2.play import SearchAgent, play_games
    from stackkit_net.stage2.train import init_stage2, load_selfplay

    torch.manual_seed(0)
    M.save(M.Net(channels=8, blocks=1, bins=16), tmp_path / "s1.pt")
    init_stage2(tmp_path / "s1.pt", tmp_path / "s2.pt", -1.0, 30.0)
    net = M.load(tmp_path / "s2.pt")
    torch.nn.init.normal_(net.value.weight)  # a non-constant value, so the search acts
    M.save(net, tmp_path / "s2.pt")
    board = "0" * 150 + "1111111100" * 3 + "1111111110" * 2
    pos = [{"board": board, "level": 18, "lines": 7, "cur_piece": 4, "next_piece": 0,
            "timeline": tl} for tl in ("X.....", "X...")]  # fmt: skip
    agent = SearchAgent(tmp_path / "s2.pt", sims=8, device="cpu")
    try:
        scores = agent.score_many(pos)
    finally:
        agent.close()
    with Afterstates() as af:
        for p, s in zip(pos, scores, strict=True):
            legal = {x[0] for x in af(p["board"], 18, 7, 4, p["timeline"])}
            assert set(s) == legal and max(s, key=s.get) in legal
    cfg = {"sims": 4, "m": 3, "gamma": 0.995, "noise": True, "max_moves": 30, "mode": "t",
           "nstep": 5, "no_bootstrap": False}  # fmt: skip
    games = [{"seed": 7_999_000 + i, "level": 18, "timeline": "X....."} for i in range(2)]
    play_games(tmp_path / "s2.pt", games, tmp_path / "g.jsonl", cfg, tmp_path / "d",
               concurrency=2, workers=2, device="cpu")  # fmt: skip
    d = load_selfplay([tmp_path / "d"])
    moves = sum(json.loads(x)["moves"] for x in open(tmp_path / "g.jsonl"))
    assert len(d["ncand"]) == moves and len(d["bits"]) == d["ncand"].sum()
    assert np.all(d["chosen"] < d["ncand"])


@pytest.mark.engine
def test_level_cap_ends_the_game_and_level29_entry_is_recorded(tmp_path):
    from stackkit_net.stage2.play import play_games
    from stackkit_net.stage2.train import init_stage2

    torch.manual_seed(0)
    M.save(M.Net(channels=8, blocks=1, bins=16), tmp_path / "s1.pt")
    init_stage2(tmp_path / "s1.pt", tmp_path / "net.pt", -1.0, 30.0)
    cfg = {"sims": 0, "m": 3, "gamma": 0.995, "noise": False, "max_moves": 20, "mode": "t",
           "nstep": 0, "no_bootstrap": False}  # fmt: skip
    games = [{"seed": 7_999_100, "level": 29, "timeline": "X..."},
             {"seed": 7_999_101, "level": 18, "timeline": "X..."}]  # fmt: skip
    for cap in (None, 29):
        out = tmp_path / f"g{cap}.jsonl"
        play_games(tmp_path / "net.pt", games, out, cfg | {"level_cap": cap}, None,
                   concurrency=2, workers=2, device="cpu")  # fmt: skip
        g = G.games(out)
        assert g[7_999_100]["lines29"] == 0 and g[7_999_100]["moves29"] == 0
        assert g[7_999_101]["lines29"] is None and g[7_999_101]["reason"] != "levelcap"
        if cap:  # stopped at its first position, at level 29
            assert g[7_999_100]["reason"] == "levelcap" and g[7_999_100]["moves"] == 0
        else:
            assert g[7_999_100]["reason"] in ("topout", "cap") and g[7_999_100]["moves"] > 0
