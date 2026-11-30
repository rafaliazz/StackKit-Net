"""Seeded teacher-game sampler and resumable bulk labeller (tasks 2.2, 2.3).

Each game runs engine_drivers/teacher_game: StackRabbit plays a seeded game at the teacher
config and labels every `spacing`-th position (plus the topped-out one) with
GET_LOCK_VALUE_LOOKUP at the label config. Games are spread over (start level, timeline) cells so
that every prefix of the run keeps the configured position shares.

Output dir (one config per dir, frozen in config.json):
  labels-<session>-w<NN>.jsonl.gz  one record per labelled position, gzip sync-flushed per record,
                                   so every file is complete JSONL up to its last record
  games-<session>-w<NN>.jsonl      one line per finished (or given-up) game
Rerunning the same command resumes: finished games are skipped, unfinished ones replay
(deterministic) and label only after their last written move, so no position appears twice.

Usage: python -m stackkit_net.data.generate OUT [--workers N] [--target N] [--seed-base S]
       (run or resume; refuses to start while another live process writes OUT)
       python -m stackkit_net.data.generate OUT --status
"""

from __future__ import annotations

import argparse
import atexit
import gzip
import json
import os
import subprocess
import sys
import threading
import time
import zlib
from collections import Counter
from pathlib import Path

from stackkit_net import engine

DEFAULT_CONFIG = {
    "target": 1_000_000,
    "levels": {"18": 0.4, "19": 0.3, "29": 0.3},
    "timelines": {"X.....": 0.5, "X...": 0.5},
    "spacing": 8,
    "max_moves": 1000,
    "seed_base": 1_000_000,
    "teacher": {"playouts": 400, "length": 6, "breadth": 12},
    "label": {"playouts": 400, "length": 6, "breadth": 1156},
}
MAX_ATTEMPTS = 3


def pid_alive(pid: int) -> bool:
    if sys.platform == "win32":  # os.kill(pid, 0) would terminate the process on Windows
        import ctypes

        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.GetLastError() == 5  # access denied: exists, owned by someone else
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def hold(out: Path) -> Path:
    """Single-writer guard: take `out`/.writer.lock (our PID) or exit if a live process holds it.
    A lock left by a dead PID is taken over; ours is removed at exit.
    ponytail: a recycled PID makes a stale lock look live; delete the file by hand then."""
    lock = out / ".writer.lock"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int(lock.read_text())
            except FileNotFoundError:
                continue  # released meanwhile
            except ValueError:  # empty: its owner is between create and write
                sys.exit(f"{lock} has no PID yet; retry, or delete it if no writer is running")
            if pid != os.getpid() and pid_alive(pid):
                sys.exit(f"{out} is held by live process {pid} ({lock}); refusing a second writer")
            lock.unlink(missing_ok=True)  # stale: take it over
            continue
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        atexit.register(lock.unlink, missing_ok=True)
        return lock
    sys.exit(f"could not take {lock}: another process raced for it")


def cells(cfg: dict) -> list[tuple[int, str, float]]:
    """(start level, timeline, share of positions) for every configured combination."""
    return [
        (int(lvl), tl, pl * pt)
        for lvl, pl in cfg["levels"].items()
        for tl, pt in cfg["timelines"].items()
    ]


def read_jsonl(path: Path):
    """Records of a (possibly gzipped) JSONL file, tolerating a truncated tail from a kill."""
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    return  # cut mid-record
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    return
    except (EOFError, gzip.BadGzipFile, zlib.error):
        return  # stream without trailer: everything before it was already yielded


def read_records(out: Path):
    """All labelled records in a dataset dir, safe to call while a run is writing it."""
    for path in sorted(out.glob("labels-*.jsonl.gz")):
        yield from read_jsonl(path)


class Plan:
    """Hands out games so each cell's position count tracks its share; thread-safe."""

    def __init__(self, cfg: dict, records=(), finished=()):
        self.cfg, self.cells = cfg, cells(cfg)
        self.lock = threading.Lock()
        self.count = Counter()  # positions per cell index
        self.games = Counter()  # finished games per cell
        self.inflight = Counter()
        self.last_move: dict[int, int] = {}  # seed -> last labelled move
        self.finished = set(finished)
        self.running: set[int] = set()
        self.next_k = [0] * len(self.cells)
        index = {(lvl, tl): i for i, (lvl, tl, _) in enumerate(self.cells)}
        for r in records:
            self.count[index[r["startLevel"], r["timeline"]]] += 1
            self.last_move[r["seed"]] = max(r["move"], self.last_move.get(r["seed"], -1))
        for seed in self.finished:
            self.games[self.cell_of(seed)] += 1

    def seed(self, cell: int, k: int) -> int:
        return self.cfg["seed_base"] + k * len(self.cells) + cell

    def cell_of(self, seed: int) -> int:
        return (seed - self.cfg["seed_base"]) % len(self.cells)

    def quota(self, cell: int) -> int:
        return round(self.cfg["target"] * self.cells[cell][2])

    def total(self) -> int:
        return sum(self.count.values())

    def next_game(self) -> dict | None:
        """{"seed", "level", "timeline", "label_from"} or None when every quota is met."""
        with self.lock:
            open_ = [c for c in range(len(self.cells)) if self.count[c] < self.quota(c)]
            if not open_:
                return None

            def load(c):  # projected positions / share; unknown game length counts as 30
                per_game = self.count[c] / self.games[c] if self.games[c] else 30
                return (self.count[c] + self.inflight[c] * per_game) / self.cells[c][2]

            c = min(open_, key=load)
            while (s := self.seed(c, self.next_k[c])) in self.finished or s in self.running:
                self.next_k[c] += 1
            self.next_k[c] += 1
            self.running.add(s)
            self.inflight[c] += 1
            lvl, tl, _ = self.cells[c]
            return {"seed": s, "level": lvl, "timeline": tl, "label_from": self.resume_from(s)}

    def resume_from(self, seed: int) -> int:
        return self.last_move.get(seed, -1) + 1

    def record(self, r: dict) -> None:
        with self.lock:
            self.count[self.cell_of(r["seed"])] += 1
            self.last_move[r["seed"]] = r["move"]

    def done(self, seed: int, finished: bool) -> None:
        with self.lock:
            c = self.cell_of(seed)
            self.running.discard(seed)
            self.inflight[c] -= 1
            if finished:
                self.finished.add(seed)
                self.games[c] += 1


def game_cmd(exe: Path, cfg: dict, g: dict) -> list[str]:
    t, lab = cfg["teacher"], cfg["label"]
    args = [g["seed"], g["level"], g["timeline"], cfg["max_moves"], g["seed"] % cfg["spacing"]]
    args += [cfg["spacing"], g["label_from"], t["playouts"], t["length"], t["breadth"]]
    args += [lab["playouts"], lab["length"], lab["breadth"]]
    return [str(exe), *map(str, args)]


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def play(exe: Path, cfg: dict, g: dict, plan: Plan, shard, games) -> None:
    """Runs one game, retrying a crashed engine from its last written record."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        g["label_from"] = plan.resume_from(g["seed"])
        proc = subprocess.Popen(game_cmd(exe, cfg, g), stdout=subprocess.PIPE)
        end = error = None
        for line in proc.stdout:
            if not line.endswith(b"\n"):
                break  # engine died mid-line
            r = json.loads(line)
            if r.get("gameEnd"):
                end = r
            elif "error" in r:
                error = r["error"]
            elif r["engineCommit"] != cfg["engine_commit"]:
                proc.kill()
                raise engine.EngineError(
                    f"record from {r['engineCommit']}, dataset is {cfg['engine_commit']}"
                )
            else:
                shard.write(line.rstrip() + b"\n")  # engine stdout is CRLF on Windows
                shard.flush()  # Z_SYNC_FLUSH: readable up to here even if killed next
                plan.record(r)
        code = proc.wait()
        if end and code == 0:
            games.write(json.dumps(end | {"attempts": attempt}) + "\n")
            games.flush()
            return
        log(f"game {g['seed']} attempt {attempt} failed: exit {code}, error {error!r}")
    games.write(json.dumps({"seed": g["seed"], "failed": True, "attempts": MAX_ATTEMPTS}) + "\n")
    games.flush()
    log(f"game {g['seed']} given up after {MAX_ATTEMPTS} attempts")


def worker(wid: int, exe: Path, cfg: dict, plan: Plan, out: Path, session: str, t0, n0) -> None:
    name = f"{session}-w{wid:02d}"
    with (
        gzip.open(out / f"labels-{name}.jsonl.gz", "xb") as shard,
        open(out / f"games-{name}.jsonl", "a") as games,
    ):
        while g := plan.next_game():
            finished = False
            try:
                play(exe, cfg, g, plan, shard, games)
                finished = True
            except Exception as e:  # log and keep the worker alive
                log(f"worker {wid} game {g['seed']}: {e!r}")
                if isinstance(e, engine.EngineError):
                    raise
            finally:
                plan.done(g["seed"], finished)
            n = plan.total()
            rate = (n - n0) / max(time.monotonic() - t0, 1) * 3600
            progress = f"{n:,}/{cfg['target']:,} positions, {rate:,.0f}/h"
            log(f"w{wid:02d} game {g['seed']} done: {progress}")


def load_state(out: Path) -> tuple[list, set]:
    records = [
        {k: r[k] for k in ("seed", "move", "startLevel", "timeline")} for r in read_records(out)
    ]
    finished = {r["seed"] for p in out.glob("games-*.jsonl") for r in read_jsonl(p)}
    return records, finished


def load_config(out: Path, target: int | None, seed_base: int | None = None) -> dict:
    path = out / "config.json"
    if path.exists():
        cfg = json.loads(path.read_text())
        if target is not None and target != cfg["target"]:
            sys.exit(f"{path} has target {cfg['target']}; edit it to change the target")
        if seed_base is not None and seed_base != cfg["seed_base"]:
            sys.exit(f"{path} has seed_base {cfg['seed_base']}")
    else:
        cfg = DEFAULT_CONFIG | {"engine_commit": engine.ENGINE_COMMIT}
        if target is not None:
            cfg["target"] = target
        if seed_base is not None:
            cfg["seed_base"] = seed_base
        out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2) + "\n")
    if cfg["engine_commit"] != engine.ENGINE_COMMIT:
        sys.exit(f"dataset is from engine {cfg['engine_commit']}, pinned is {engine.ENGINE_COMMIT}")
    if cfg["spacing"] < 8:
        sys.exit("spacing must be at least 8 moves (training-data spec)")
    return cfg


def status(out: Path) -> None:
    cfg = json.loads((out / "config.json").read_text())
    records, finished = load_state(out)
    plan = Plan(cfg, records, finished)
    for i, (lvl, tl, share) in enumerate(plan.cells):
        print(f"level {lvl} {tl:7} {plan.count[i]:>9,} / {plan.quota(i):>9,} ({share:.0%})")
    print(f"total {plan.total():,} / {cfg['target']:,}; {len(finished):,} games finished")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--target", type=int, help="positions; only when creating the dataset")
    ap.add_argument("--seed-base", type=int, help="first game seed; only when creating the dataset")
    ap.add_argument("--status", action="store_true", help="print progress and exit")
    a = ap.parse_args(argv)
    if a.status:
        return status(a.out)
    cfg = load_config(a.out, a.target, a.seed_base)
    hold(a.out)
    exe = engine.binary("teacher_game")  # refuses a build whose stamp is not the pin
    plan = Plan(cfg, *load_state(a.out))
    session = f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"  # never reuse a killed run's files
    log(f"session {session}: {plan.total():,} positions so far, {a.workers} workers")
    t0, n0 = time.monotonic(), plan.total()
    threads = [
        threading.Thread(target=worker, args=(w, exe, cfg, plan, a.out, session, t0, n0))
        for w in range(a.workers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    log(f"done: {plan.total():,} positions")


if __name__ == "__main__":
    main()
