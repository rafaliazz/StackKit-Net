import gzip
import json
import subprocess
import sys
import time
from collections import Counter

import pytest

from stackkit_net import engine
from stackkit_net.data.generate import DEFAULT_CONFIG, Plan, read_jsonl, read_records

FAKE_LENGTH = {18: 70, 19: 45, 29: 8}  # positions per game: fast starts die sooner


def run_fake(plan: Plan, stop_at: int | None = None) -> None:
    """Plays games sequentially, each yielding FAKE_LENGTH positions for its start level."""
    while (g := plan.next_game()) and (stop_at is None or plan.total() < stop_at):
        for m in range(FAKE_LENGTH[g["level"]]):
            plan.record({"seed": g["seed"], "move": g["label_from"] + 8 * m})
        plan.done(g["seed"], True)


def shares(plan: Plan) -> list[float]:
    return [plan.count[i] / plan.total() for i in range(len(plan.cells))]


def test_plan_proportions_and_prefix():
    plan = Plan(DEFAULT_CONFIG | {"target": 20_000})
    run_fake(plan, stop_at=2_000)  # a prefix keeps the mix too
    for got, (_, _, want) in zip(shares(plan), plan.cells, strict=True):
        assert abs(got - want) < 0.03
    run_fake(plan)
    for i, (_, _, want) in enumerate(plan.cells):
        assert plan.count[i] >= plan.quota(i)
        assert abs(shares(plan)[i] - want) < 0.01
    assert plan.total() < 20_000 + 2 * sum(FAKE_LENGTH.values())  # one game per cell


def test_plan_seeds_unique_per_cell():
    plan = Plan(DEFAULT_CONFIG | {"target": 5_000})
    seeds = []
    while g := plan.next_game():
        seeds.append(g["seed"])
        assert plan.cells[plan.cell_of(g["seed"])][:2] == (g["level"], g["timeline"])
        plan.record({"seed": g["seed"], "move": 0})
        plan.done(g["seed"], True)
    assert len(seeds) == len(set(seeds))


def test_plan_resume_skips_finished_and_continues_partial():
    cfg = DEFAULT_CONFIG | {"target": 1_000}
    fresh = Plan(cfg)
    first, second = fresh.seed(0, 0), fresh.seed(0, 1)
    lvl, tl, _ = fresh.cells[0]
    records = [{"seed": first, "move": 3, "startLevel": lvl, "timeline": tl}]
    records += [{"seed": second, "move": m, "startLevel": lvl, "timeline": tl} for m in (3, 11)]
    plan = Plan(cfg, records, finished={first})
    assert plan.count[0] == 3
    games = {}
    while (g := plan.next_game()) and len(games) < 50:
        games[g["seed"]] = g
    assert first not in games
    assert games[second]["label_from"] == 12


def test_read_jsonl_tolerates_kill_mid_write(tmp_path):
    path = tmp_path / "labels-x.jsonl.gz"
    with gzip.open(path, "wb") as f:
        for i in range(100):
            f.write(json.dumps({"i": i, "pad": "x" * 500}).encode() + b"\n")
            f.flush()
    data = path.read_bytes()
    for cut in (len(data) - 8, len(data) // 2, 30):  # no trailer, mid-block, header only
        path.write_bytes(data[:cut])
        got = [r["i"] for r in read_jsonl(path)]
        assert got == list(range(len(got)))
    path.write_bytes(data[:-8] + bytes(4096))  # a reboot: no trailer, zeros where data was lost
    assert [r["i"] for r in read_jsonl(path)] == list(range(100))
    path.write_bytes(data)
    assert len(list(read_jsonl(path))) == 100


@pytest.mark.engine
def test_kill_and_resume_no_duplicates(tmp_path):
    cfg = DEFAULT_CONFIG | {
        "target": 1_500,
        "max_moves": 400,
        "teacher": {"playouts": 0, "length": 0, "breadth": 12},
        "label": {"playouts": 0, "length": 0, "breadth": 12},
        "engine_commit": engine.ENGINE_COMMIT,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    cmd = [sys.executable, "-m", "stackkit_net.data.generate", str(tmp_path), "--workers", "4"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
    deadline = time.monotonic() + 120
    while sum(1 for _ in read_records(tmp_path)) < 300:
        assert proc.poll() is None and time.monotonic() < deadline
        time.sleep(0.2)
    proc.kill()
    proc.wait()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

    records = list(read_records(tmp_path))
    keys = Counter((r["seed"], r["move"]) for r in records)
    assert max(keys.values()) == 1
    assert len(records) >= cfg["target"]
    assert all(r["engineCommit"] == engine.ENGINE_COMMIT for r in records)
    by_seed = {}
    for r in records:
        if r["sampled"]:
            by_seed.setdefault(r["seed"], []).append(r["move"])
    for moves in by_seed.values():
        moves.sort()
        assert all(b - a == cfg["spacing"] for a, b in zip(moves, moves[1:], strict=False))
    level_share = Counter(r["startLevel"] for r in records)
    for lvl, want in cfg["levels"].items():
        assert abs(level_share[int(lvl)] / len(records) - want) < 0.05
    assert all(r["terminal"] == (r["ratings"] == {}) for r in records if not r["hard"])


def test_single_writer_guard(tmp_path):
    from stackkit_net.data.generate import hold

    take = [sys.executable, "-c", "import sys; from pathlib import Path; "
            "from stackkit_net.data.generate import hold; hold(Path(sys.argv[1])); "
            "print('held', flush=True); sys.stdin.read()", str(tmp_path)]  # fmt: skip
    live = subprocess.Popen(take, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert live.stdout.readline().strip() == "held"
        second = subprocess.run(take, input="", capture_output=True, text=True)
        assert second.returncode != 0 and "held by live process" in second.stderr
    finally:
        live.stdin.close()
        live.wait()
    assert not (tmp_path / ".writer.lock").exists()  # released at exit

    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (tmp_path / ".writer.lock").write_text(str(dead.pid))  # stale lock: taken over
    assert hold(tmp_path).read_text() == str(__import__("os").getpid())
    hold(tmp_path)  # re-entrant for the holder
