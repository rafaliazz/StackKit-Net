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
