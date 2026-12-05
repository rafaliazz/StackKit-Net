import json
import os

import numpy as np
import pytest

from stackkit_net.stage2 import pipeline as P
from stackkit_net.stage2.gumbel import Request, drive, search


def test_window_keeps_the_newest_games(tmp_path):
    files = []
    for i in range(5):
        f = tmp_path / f"game-{100 - i}.npz"  # names do not follow write order
        f.write_bytes(b"")
        os.utime(f, (1000 + i, 1000 + i))
        files.append(f)
    assert P.window(files, 3) == files[2:]
    assert P.window(files, 10) == files


def test_reloader_reports_only_newer_checkpoints(tmp_path):
    (tmp_path / "ckpt").mkdir()
    r = P.Reloader(tmp_path)
    assert r.poll() is None
    P.ckpt_path(tmp_path, 0).write_bytes(b"")
    assert r.poll() == 0
    assert r.poll() is None
    P.ckpt_path(tmp_path, 1000).write_bytes(b"")
    P.ckpt_path(tmp_path, 2000).write_bytes(b"")
    assert r.poll() == 2000
    assert r.poll() is None


def test_kl_anchor_halves_every_half_life_down_to_the_floor():
    cfg = {"kl0": 0.5, "kl_half_life": 6000, "kl_floor": 0.05}
    assert P.kl_weight(0, cfg) == 0.5
    assert P.kl_weight(6000, cfg) == pytest.approx(0.25)
    assert P.kl_weight(12000, cfg) == pytest.approx(0.125)
    assert P.kl_weight(10**6, cfg) == 0.05


def fake_eval(regret, lines, n=300):
    rng = np.random.default_rng(0)
    pos = [{"index": i, "regret": regret + 0.01 * rng.standard_normal()} for i in range(200)]
    games = {s: {"seed": s, "lines": lines + rng.integers(-3, 4)} for s in range(n)}
    return {"extended": pos, "games": games}


def test_promotion_is_decided_with_search_only():
    best = {"1ply": fake_eval(4.6, 250), "search": fake_eval(3.9, 260)}
    bad_1ply = {"1ply": fake_eval(9.0, 100), "search": fake_eval(3.8, 262)}
    d = P.decide(bad_1ply, best, 0.1)
    assert d["promote"] and list(d["modes"]) == ["search"]
    assert not d["reported"]["1ply"]["pass"]  # still compared and reported
    worse_search = {"1ply": fake_eval(4.0, 280), "search": fake_eval(4.6, 260)}
    assert not P.decide(worse_search, best, 0.1)["promote"]
    assert not P.decide({"1ply": fake_eval(4.0, 280)}, best, 0.1)["promote"]


def test_stop_file_interrupts_running_searches(tmp_path):
    def evaluate(reqs):
        if P.stopped(tmp_path):
            raise P.Stopped
        (tmp_path / "STOP").write_text("")  # STOP appears after the first round
        return [None] * len(reqs)

    req = Request("0" * 200, 18, 0, 2, "X.....", (4,))
    gens = (search(req, 8, 3, 0.995) for _ in range(10))
    with pytest.raises(P.Stopped):
        list(drive(gens, evaluate, 4))


def test_config_is_created_from_defaults_then_overridden(tmp_path):
    cfg = P.load_config(tmp_path, ["actors=1", 'gpu_gb={"actor": 0.5}'])
    assert cfg["actors"] == 1 and cfg["window_games"] == P.DEFAULTS["window_games"]
    assert P.load_config(tmp_path)["gpu_gb"] == {"actor": 0.5}
    assert json.loads((tmp_path / "config.json").read_text())["actors"] == 1


def test_kl_schedule_continues_from_the_start_networks_age_with_the_v2_floor():
    cfg = {"kl0": 0.5, "kl_half_life": 6000, "kl_floor": 0.15, "kl_step_offset": 6000}
    assert P.kl_weight(0, cfg) == pytest.approx(0.25)
    assert P.kl_weight(6000, cfg) == 0.15


def test_start_mix_is_seeded_and_follows_the_weights():
    from stackkit_net.stage2.play import CELLS, start_cell

    assert [start_cell(s, None) for s in range(6)] == CELLS
    mix = {"29/X...": 0.5, "18/X...": 0.15, "19/X...": 0.15, "18/X.....": 0.07,
           "19/X.....": 0.07, "29/X.....": 0.06}  # fmt: skip
    draws = [start_cell(s, mix) for s in range(9_100_000, 9_120_000)]
    assert draws[:50] == [start_cell(s, mix) for s in range(9_100_000, 9_100_050)]
    for key, w in mix.items():
        lv, tl = key.split("/")
        assert draws.count((int(lv), tl)) / len(draws) == pytest.approx(w, abs=0.01)


def toy_games(rate_per_100, n, cap_lines=400, seed=0, start=0):
    """Games that reach level 29 at `start` lines, then top out after an exponential number
    of lines (rate per 100 lines), censored at cap_lines played there."""
    rng = np.random.default_rng(seed)
    out = {}
    for s in range(n):
        t = rng.exponential(100 / rate_per_100)
        top = t < cap_lines
        played = int(t) if top else cap_lines
        out[s] = {"seed": s, "lines": start + played, "moves": 3 * (start + played),
                  "lines29": start, "moves29": 3 * start, "timeline": "X...",
                  "reason": "topout" if top else "cap"}  # fmt: skip
    return out


def test_survival_hazard_counts_events_over_exposure_with_censoring():
    from stackkit_net.stage2 import gate as G

    hand = {
        1: {"lines": 330, "moves": 900, "lines29": 230, "moves29": 600, "reason": "topout"},
        2: {"lines": 530, "moves": 1500, "lines29": 230, "moves29": 600, "reason": "cap"},
        3: {"lines": 90, "moves": 300, "lines29": None, "moves29": None, "reason": "topout"},
    }
    s = G.survival(hand)
    assert (s["at_risk"], s["topouts"], s["lines"], s["pieces"]) == (2, 1, 400, 1200)
    assert s["hazard"] == pytest.approx(0.25)  # 1 top-out in 400 lines, per 100 lines
    # known rate 0.5 / 100 lines, about half the games censored: the estimate recovers it
    assert G.survival(toy_games(0.5, 3000, seed=1))["hazard"] == pytest.approx(0.5, rel=0.08)


def test_hazard_difference_is_paired_by_seed():
    from stackkit_net.stage2 import gate as G

    a = toy_games(0.5, 300, seed=2)
    same = G.hazard_diff(a, a)
    assert same["diff"] == 0 and same["ci"] == [0, 0]
    d = G.hazard_diff(toy_games(0.25, 300, seed=3), a)
    assert d["ci"][1] < 0 < d["ci"][1] - d["ci"][0]
    assert G.hazard_diff(a, toy_games(0.25, 300, seed=3))["ci"][0] > 0


def survival_eval(rate, regret, seed):
    e = fake_eval(regret, 0)
    e["games"] = toy_games(rate, 300, seed=seed)
    return e


def test_survival_promotion_needs_lower_hazard_and_regret_not_worse():
    best = {"search": survival_eval(0.5, 3.9, 10), "1ply": survival_eval(0.8, 4.6, 11)}
    better = {"search": survival_eval(0.25, 4.1, 12), "1ply": survival_eval(2.0, 9.0, 13)}
    d = P.decide(better, best, 0.1, "survival")
    assert d["promote"] and d["modes"]["search"]["hazard"]["ci"][1] < 0
    assert not d["reported"]["1ply"]["pass"]  # reported only
    assert not P.decide({"search": survival_eval(0.5, 3.9, 14)}, best, 0.1, "survival")["promote"]
    worse_regret = {"search": survival_eval(0.25, 4.6, 12)}  # +18% regret: lower bound > +10%
    assert not P.decide(worse_regret, best, 0.1, "survival")["promote"]
    assert not P.decide({}, best, 0.1, "survival")["promote"]
