"""Asynchronous actor-learner-evaluator pipeline for stage 2 (AlphaZero-style, laptop-scaled).

  python -m stackkit_net.stage2.pipeline start  ROOT [--set key=json ...]   detached supervisor
  python -m stackkit_net.stage2.pipeline run    ROOT [--set key=json ...]   supervisor, foreground
  python -m stackkit_net.stage2.pipeline status ROOT
  (actor ROOT --id K | learner ROOT | evaluator ROOT: spawned by the supervisor)

Processes (all read ROOT/config.json, written on the first run from DEFAULTS + --set):
  actors     `actors` processes, each playing `actor_concurrency` self-play games at once with
             the Gumbel search through one batched Evaluator; before starting each new game they
             reload the newest learner checkpoint. Every finished game is written to
             ROOT/replay/actor-K/game-<seed>.npz (training arrays) and a line in games.jsonl.
             Seeds: seed0 + K * 1,000,000 upwards, the next one persisted before it is played
             (never reused, also across restarts). Start cell: the CELLS cycle, or a seeded draw
             from `start_mix` {"level/timeline": weight} (play.start_cell).
  learner    one continuous training process on the newest `window_games` games (reloaded at
             every checkpoint) plus the Kickstarting batch from StackRabbit labels, weight
             kl0 * 0.5 ** ((step + kl_step_offset) / kl_half_life), floored at kl_floor. Saves
             ROOT/ckpt/step-N.pt every `ckpt_every` steps (all kept: 0.7 MB each) and its
             optimizer state. Waits when
             step * batch exceeds replay_ratio x the positions played so far.
  evaluator  takes the newest checkpoint not yet evaluated, evaluates it (stage2 eval: oracle
             sets + `eval_games` held-out seeds, 1-ply and with search) into ROOT/evals/step-N,
             and promotes it, WITH SEARCH, by `promotion`: "noninferior" (v1: paired extended-set
             regret and held-out lines non-inferior, `margin`) or "survival" (v2: level->=29
             top-out hazard significantly lower, regret not significantly worse; gate.py); 1-ply
             is reported only. Held-out games are capped at eval_max_moves. Best: best.json.
             By default (eval_mode "thread") it runs as a thread of the learner process: each
             CUDA process costs 3-4 GB of host commit on Windows, and two fit above the guard.
  supervisor starts and restarts the others (5 crashes of one process in an hour stop the run),
             stops everything when available commit falls below min_commit_gb, writes
             progress.jsonl / progress.md every 10 minutes and after every evaluation.

Stop: create ROOT/STOP (everything exits within about a minute). Resume: the same start command
(it removes STOP); the learner continues from its newest checkpoint and optimizer state.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "init": "runs/stage2/iter-1/net.pt",  # relative to the orchestrator dir (ROOT/../..)
    "init_eval": "runs/stage2/iter-1/eval",  # its first 150 held-out games and oracle results
    "kick": ["data/packed/v1-sub120k"],
    "published": "data/oracle-ext/published-e173f46",
    "extended": "data/oracle-ext/oracle",
    "engine_dir": "stackrabbit",
    "actors": 1,
    "actor_concurrency": 96,
    "actor_workers": 8,
    "sims": 8,
    "m": 3,
    "nstep": 20,
    "max_moves": 1000,
    "seed0": 8_000_000,
    "window_games": 720,
    "min_games": 64,
    "batch": 96,
    "lr": 1.5e-4,
    "weight_decay": 1e-4,
    "value_weight": 0.5,
    "reward_weight": 0.1,
    "tau": 4.9,
    "rating_floor": -1000.0,
    "ckpt_every": 1000,
    "replay_ratio": 8.0,
    "kl0": 0.5,
    "kl_half_life": 6000,
    "kl_floor": 0.05,
    "eval_games": 300,
    "eval_concurrency": 150,
    "eval_workers": 6,
    "margin": 0.1,
    "gpu_gb": {"actor": 0.6, "learner": 1.8, "evaluator": 0.7},
    "eval_mode": "thread",  # or "process" (a third CUDA process: needs ~4 GB more host commit)
    "min_commit_gb": 3.2,
    # v2 keys; these defaults keep v1's behaviour (runs/stage2-async)
    "start_mix": None,  # {"level/timeline": weight}; None = the 6 CELLS in turn
    "kl_step_offset": 0,  # schedule age of the start network (v2: 16000, its v1 step)
    "eval_max_moves": 1000,
    "promotion": "noninferior",  # or "survival"
    "init_eval_files": ["oracle.json", "games-1ply.jsonl", "games-search.jsonl"],
}
GAMMA = 0.995
BELOW_NORMAL = 0x00004000


class Stopped(Exception):
    pass


def stopped(root: Path) -> bool:
    return (root / "STOP").exists()


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(root: Path, name: str, msg: str) -> None:
    (root / "logs").mkdir(parents=True, exist_ok=True)
    with open(root / "logs" / f"{name}.log", "a") as f:
        f.write(f"{now()} {msg}\n")


def load_config(root: Path, sets: list[str] | None = None) -> dict:
    """ROOT/config.json; with `sets` (start/run only) it is created or updated first."""
    p = root / "config.json"
    if sets is None:
        return json.loads(p.read_text())
    cfg = json.loads(p.read_text()) if p.exists() else dict(DEFAULTS)
    for s in sets:
        k, v = s.split("=", 1)
        cfg[k] = json.loads(v)
    root.mkdir(parents=True, exist_ok=True)
    write_atomic(p, json.dumps(cfg, indent=1))
    return cfg


def path(root: Path, rel: str) -> Path:
    return (root.resolve().parents[1] / rel).resolve()


def write_atomic(p: Path, text: str) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


# --- checkpoints, window, schedule, promotion (engine-free, tested) ---


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()] if p.exists() else []


def ckpt_path(root: Path, step: int) -> Path:
    return root / "ckpt" / f"step-{step:07d}.pt"


def checkpoints(root: Path) -> list[int]:
    return sorted(int(p.stem[5:]) for p in (root / "ckpt").glob("step-*.pt"))


def latest_ckpt(root: Path) -> int | None:
    c = checkpoints(root)
    return c[-1] if c else None


class Reloader:
    """The actors' view of the learner: poll() returns the newest checkpoint step when it is
    newer than the one loaded, else None."""

    def __init__(self, root: Path):
        self.root, self.step = root, None

    def poll(self) -> int | None:
        s = latest_ckpt(self.root)
        if s is None or s == self.step:
            return None
        self.step = s
        return s


def replay_files(root: Path) -> list[Path]:
    return [p for p in (root / "replay").glob("actor-*/game-*.npz") if ".tmp" not in p.name]


def window(files: list[Path], n: int) -> list[Path]:
    """The newest n finished games (by write time)."""
    return sorted(files, key=lambda p: (p.stat().st_mtime, p.name))[-n:]


def kl_weight(step: int, cfg: dict) -> float:
    age = step + cfg.get("kl_step_offset", 0)
    return max(cfg["kl_floor"], cfg["kl0"] * 0.5 ** (age / cfg["kl_half_life"]))


def games_played(root: Path) -> list[dict]:
    out = []
    for p in (root / "replay").glob("actor-*/games.jsonl"):
        out += [json.loads(x) for x in open(p) if x.strip()]
    return out


def decide(new: dict, best: dict, margin: float, rule: str = "noninferior") -> dict:
    """Promotion on the search mode only (owner decision); 1-ply is compared and reported."""
    from stackkit_net.stage2 import gate as G

    if rule == "survival":
        s = G.promote_survival(new["search"], best["search"], margin) if "search" in new else {
            "pass": False, "why": "not evaluated"}  # fmt: skip
        d = {"modes": {"search": s}, "promote": bool(s["pass"]), "margin": margin, "rule": rule}
        if "1ply" in new and "1ply" in best:
            d["reported"] = {"1ply": G.promote_survival(new["1ply"], best["1ply"], margin)}
        return d
    d = G.promote({m: new[m] for m in ("search",) if m in new}, {"search": best["search"]}, margin)
    if "1ply" in new and "1ply" in best:
        d["reported"] = G.promote({"1ply": new["1ply"]}, {"1ply": best["1ply"]}, margin)["modes"]
    return d


# --- actor ---


def actor(root: Path, k: int) -> None:
    import numpy as np
    import torch

    from stackkit_net import engine
    from stackkit_net.nn import model as M
    from stackkit_net.nn.train import cap_gpu_memory
    from stackkit_net.stage2.play import Evaluator, game, game_arrays, start_cell

    cfg = load_config(root)
    cap_gpu_memory(cfg["gpu_gb"]["actor"])
    d = root / "replay" / f"actor-{k}"
    d.mkdir(parents=True, exist_ok=True)
    seed_file = d / "next-seed.txt"
    nxt = int(seed_file.read_text()) if seed_file.exists() else cfg["seed0"] + k * 1_000_000
    play = {"sims": cfg["sims"], "m": cfg["m"], "gamma": GAMMA, "noise": True,
            "max_moves": cfg["max_moves"], "mode": f"selfplay-n{cfg['sims']}",
            "nstep": cfg["nstep"], "no_bootstrap": False}  # fmt: skip
    rel = Reloader(root)
    ev = Evaluator(M.load(ckpt_path(root, rel.poll()), "cuda"), "cuda", cfg["actor_workers"])
    exe = engine.binary("student_game")
    issued: dict[int, tuple] = {}
    log(root, f"actor-{k}", f"start, checkpoint {rel.step}, next seed {nxt}")

    def games():
        nonlocal nxt
        i = 0
        while True:
            s = rel.poll()
            if s is not None:
                ev.model = M.load(ckpt_path(root, s), "cuda")
                log(root, f"actor-{k}", f"reloaded checkpoint {s}")
            lv, tl = start_cell(nxt, cfg.get("start_mix"))
            g = {"seed": nxt, "level": lv, "timeline": tl}
            nxt += 1
            write_atomic(seed_file, str(nxt))
            issued[i] = (g, rel.step)
            i += 1
            yield game(exe, g, play, True)

    speed = {"t": time.monotonic(), "moves": 0}

    def evaluate(reqs):
        if stopped(root):
            raise Stopped
        speed["moves"] += sum(r.placements is not None for r in reqs)  # root requests = moves
        if time.monotonic() - speed["t"] > 600:
            gb = torch.cuda.max_memory_reserved() / 2**30
            msg = f"{speed['moves'] / (time.monotonic() - speed['t']):.1f} moves/s"
            log(root, f"actor-{k}", f"{msg}, GPU reserved peak {gb:.2f} GB")
            speed.update(t=time.monotonic(), moves=0)
        return ev(reqs)

    from stackkit_net.stage2.gumbel import drive

    try:
        with open(d / "games.jsonl", "a") as f:
            for i, (end, pos) in drive(games(), evaluate, cfg["actor_concurrency"]):
                g, step = issued.pop(i)
                tmp = d / f"game-{g['seed']}.tmp.npz"
                np.savez(tmp, **game_arrays(g, end, pos, play))
                tmp.replace(d / f"game-{g['seed']}.npz")
                f.write(json.dumps(end | {"ckpt": step, "t": round(time.time(), 1)}) + "\n")
                f.flush()
    except Stopped:
        log(root, f"actor-{k}", f"STOP: exit, {len(issued)} unfinished games dropped")
    finally:
        ev.close()


# --- learner ---


def learner(root: Path) -> None:
    import numpy as np
    import torch

    from stackkit_net.data.pack import load as load_packed
    from stackkit_net.nn import model as M
    from stackkit_net.nn.train import Data, autocast, cap_gpu_memory
    from stackkit_net.stage2.train import SelfPlay, kick_losses, load_selfplay, step_losses

    cfg = load_config(root)
    dev = "cuda"
    thread = cfg["eval_mode"] == "thread"
    cap_gpu_memory(cfg["gpu_gb"]["learner"] + thread * cfg["gpu_gb"]["evaluator"])
    if thread:
        threading.Thread(target=evaluator_thread, args=(root,), daemon=True).start()
    a = SimpleNamespace(**{k: cfg[k] for k in ("value_weight", "reward_weight", "tau",
                                               "rating_floor", "batch")},
                        device=dev, fp32=False, kl_weight=0.0)  # fmt: skip
    step = latest_ckpt(root)
    net = M.load(ckpt_path(root, step), dev).train()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    state = root / "learner-state.pt"
    if state.exists():
        st = torch.load(state, map_location=dev, weights_only=True)
        if st["step"] == step:
            opt.load_state_dict(st["opt"])
    d = load_packed(*(path(root, p) for p in cfg["kick"]))
    kick = Data(d, np.arange(len(d["ncand"])), dev)
    del d
    gen = torch.Generator(dev).manual_seed(step)
    name = "learner"
    log(root, name, f"start at step {step}, kick positions {kick.n}")

    def positions():
        return sum(g["moves"] for g in games_played(root))

    def load_window():
        while not stopped(root):
            files = window(replay_files(root), cfg["window_games"])
            if len(files) >= cfg["min_games"]:
                return SelfPlay(load_selfplay([], files), dev), len(files)
            time.sleep(30)
        raise Stopped

    def save(s):
        tmp = root / "ckpt" / "tmp.pt"
        M.save(net.eval(), tmp, step=s, kl_weight=a.kl_weight)
        net.train()
        tmp.replace(ckpt_path(root, s))
        torch.save({"step": s, "opt": opt.state_dict()}, root / "learner-state.tmp")
        (root / "learner-state.tmp").replace(state)

    tlog = open(root / "train-log.jsonl", "a")
    try:
        sp, nwin = load_window()
        pos, t0, sums, n = positions(), time.monotonic(), {}, 0
        while not stopped(root):
            if step * a.batch > cfg["replay_ratio"] * pos:
                time.sleep(10)
                pos = positions()
                continue
            step += 1
            a.kl_weight = kl_weight(step, cfg)
            p = torch.randint(sp.n, (a.batch,), device=dev, generator=gen)
            kb = kick.batch(torch.randint(kick.n, (a.batch,), device=dev, generator=gen))
            opt.zero_grad(set_to_none=True)
            # Two backward passes (self-play, then teacher batch) accumulate the same gradient as
            # one, with about half the activation memory: the GPU is shared with actors.
            with autocast(a):
                total, parts = step_losses(net, sp.batch(p), None, a)
            total.backward()
            with autocast(a):
                total, kparts = kick_losses(net, kb, a)
            total.backward()
            opt.step()
            parts |= kparts
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v.detach()
            n += 1
            if step % 100 == 0:
                row = {"step": step, **{k: round(float(v) / n, 5) for k, v in sums.items()},
                       "kl_weight": round(a.kl_weight, 4), "window_games": nwin,
                       "window_positions": sp.n, "positions_played": pos,
                       "steps_per_s": round(n / (time.monotonic() - t0), 2),
                       "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                       "t": round(time.time(), 1)}  # fmt: skip
                tlog.write(json.dumps(row) + "\n")
                tlog.flush()
                t0, sums, n = time.monotonic(), {}, 0
                pos = positions()
            if step % cfg["ckpt_every"] == 0:
                save(step)
                log(root, name, f"checkpoint {step}")
                del sp
                torch.cuda.empty_cache()
                sp, nwin = load_window()
    except Stopped:
        pass
    if step != latest_ckpt(root):
        save(step)
    log(root, name, f"STOP: exit at step {step} (checkpoint saved)")


# --- evaluator ---


def eval_dir(root: Path, step: int) -> Path:
    return root / "evals" / f"step-{step:07d}"


def evaluator_thread(root: Path) -> None:
    """The evaluator inside the learner process (eval_mode "thread"): a CUDA process costs 3-4 GB
    of host commit on Windows, and only two fit above the memory guard. Failures are logged and
    retried after 5 minutes; the process exits on STOP (the evaluation resumes on restart)."""
    while not stopped(root):
        try:
            evaluator(root, own_process=False)
        except Exception:
            log(root, "evaluator", "FAILED, retry in 5 min: " + traceback.format_exc())
            time.sleep(300)


def evaluator(root: Path, own_process: bool = True) -> None:
    import torch

    from stackkit_net.nn.train import cap_gpu_memory
    from stackkit_net.stage2.__main__ import load_eval
    from stackkit_net.stage2.__main__ import main as stage2

    cfg = load_config(root)
    if own_process:
        cap_gpu_memory(cfg["gpu_gb"]["evaluator"])
    best_file = root / "best.json"
    first = checkpoints(root)[0]
    d0 = eval_dir(root, first)
    if not d0.exists():  # the start network's 150 already-played held-out games and oracle results
        d0.mkdir(parents=True)
        for f in cfg.get("init_eval_files", DEFAULTS["init_eval_files"]):
            shutil.copy(path(root, cfg["init_eval"]) / f, d0 / f)

    def run_eval(step):
        out = eval_dir(root, step)
        if (out / "eval.json").exists():
            return out
        log(root, "evaluator", f"evaluating checkpoint {step}")
        t = time.monotonic()
        args = ["--published", path(root, cfg["published"]),
                "--extended", path(root, cfg["extended"]), "--sims", cfg["sims"], "--m", cfg["m"],
                "--games", cfg["eval_games"], "--concurrency", cfg["eval_concurrency"],
                "--workers", cfg["eval_workers"],
                "--max-moves", cfg.get("eval_max_moves", 1000)]  # fmt: skip
        stage2(["eval", str(ckpt_path(root, step)), str(out), *map(str, args)])
        (out / "seconds.txt").write_text(str(round(time.monotonic() - t)))
        gb = torch.cuda.max_memory_reserved() / 2**30
        log(root, "evaluator", f"checkpoint {step} evaluated, GPU reserved peak {gb:.2f} GB")
        return out

    while not stopped(root):
        if not best_file.exists():
            run_eval(first)
            write_atomic(best_file, json.dumps({"step": first, "since": now()}))
            record_eval(root, first, None)
            continue
        best = json.loads(best_file.read_text())["step"]
        done = [int(p.parent.name[5:]) for p in (root / "evals").glob("step-*/decision.json")]
        last = max(done + [best])
        step = latest_ckpt(root)
        if step <= last:
            time.sleep(20)
            continue
        out = run_eval(step)
        dec = decide(load_eval(out), load_eval(eval_dir(root, best)), cfg["margin"],
                     cfg.get("promotion", "noninferior"))  # fmt: skip
        dec |= {"step": step, "best_before": best, "time": now()}
        write_atomic(out / "decision.json", json.dumps(dec, indent=1))
        if dec["promote"]:
            write_atomic(best_file, json.dumps({"step": step, "since": now()}))
        log(root, "evaluator", f"checkpoint {step}: {'PROMOTED' if dec['promote'] else 'rejected'}")
        record_eval(root, step, dec)


def eval_row(root: Path, step: int, dec: dict | None) -> dict:
    e = json.loads((eval_dir(root, step) / "eval.json").read_text())
    secs = eval_dir(root, step) / "seconds.txt"
    row = {"kind": "eval", "time": now(), "step": step,
           "eval_h": round(int(secs.read_text()) / 3600, 2) if secs.exists() else None}  # fmt: skip
    for mode in ("search", "1ply"):
        o, g = e["oracle"][mode]["extended"], e["games"][mode]
        row[mode] = {"regret": round(o["regret"], 3), "match": round(o["match"] * 100, 1),
                     "lines": round(g["mean_lines"], 1), "topouts": g["topout"]}  # fmt: skip
        if "survival" in g:
            row[mode] |= {"hazard29": rnd(g["survival"]["hazard"], 3),
                          "capped": round(g["capped_share"] * 100, 1),
                          "hazard29_by_tap": {k.split()[1]: rnd(v["survival"]["hazard"], 3)
                                              for k, v in g.items()
                                              if k.startswith("by_timeline")}}  # fmt: skip
    if dec is None:
        row["decision"] = "start (best)"
    else:
        s = dec["modes"]["search"]
        row["decision"] = "PROMOTED" if dec["promote"] else "rejected"
        if dec.get("rule") == "survival":
            h, r = s.get("hazard", {}), s.get("regret", {})
            row["vs_best"] = {"best": dec["best_before"], "rule": "survival",
                              "hazard_diff": rnd(h.get("diff"), 3),
                              "hazard_ci": [rnd(x, 3) for x in h.get("ci") or []],
                              "regret_ci_lo": rnd((r.get("ci") or [None])[0], 3),
                              "regret_threshold": rnd(r.get("threshold"), 3),
                              "lines_diff": rnd(s.get("games", {}).get("diff"), 1)}  # fmt: skip
            return row
        row["vs_best"] = {"best": dec["best_before"],
                          "regret_ci_hi": round(s["regret"]["ci"][1], 3),
                          "regret_threshold": round(s["regret"]["threshold"], 3),
                          "lines_ci_lo": round(s["games"]["ci"][0], 1),
                          "lines_threshold": round(s["games"]["threshold"], 1)}  # fmt: skip
    return row


def rnd(x, n):
    return None if x is None else round(x, n)


def record_eval(root: Path, step: int, dec: dict | None) -> None:
    with open(root / "progress.jsonl", "a") as f:
        f.write(json.dumps(eval_row(root, step, dec)) + "\n")
    write_progress_md(root)


# --- progress, status ---


def best_step(root: Path) -> int | None:
    p = root / "best.json"
    return json.loads(p.read_text())["step"] if p.exists() else None


def per_hour(rows: list[dict]) -> int | None:
    """Learner steps per hour from train-log rows (one per 100 steps)."""
    if len(rows) < 2:
        return None
    return round(100 * (len(rows) - 1) * 3600 / max(rows[-1]["t"] - rows[0]["t"], 1))


def tick(root: Path) -> dict:
    games = games_played(root)
    t = time.time()
    tl = jsonl(root / "train-log.jsonl")
    last = tl[-1] if tl else {}
    hour = [r for r in tl if r["t"] > t - 3600]
    best = best_step(root)
    return {"kind": "tick", "time": now(), "learner_step": last.get("step", 0),
            "steps_per_h": per_hour(hour),
            "games": len(games), "positions": sum(g["moves"] for g in games),
            "games_last_h": sum(g["t"] > t - 3600 for g in games),
            "lines_selfplay_last_100": round(statistics.mean(g["lines"] for g in games[-100:]), 1)
            if games else None,
            "kl_weight": last.get("kl_weight"), "kl_search": last.get("kl_search"),
            "value_loss": last.get("value"), "kl_teacher": last.get("kl_teacher"),
            "latest_ckpt": latest_ckpt(root), "best": best}  # fmt: skip


def md_row(cells) -> str:
    return "| " + " | ".join(map(str, cells)) + " |"


TICK_COLS = {"time": "time", "learner_step": "learner step", "steps_per_h": "steps/h",
             "games": "games", "games_last_h": "games last h", "positions": "positions",
             "lines_selfplay_last_100": "self-play lines/game (last 100)",
             "kl_weight": "KL weight", "kl_search": "kl_search", "value_loss": "value loss",
             "latest_ckpt": "latest ckpt", "best": "best"}  # fmt: skip
EVAL_COLS = ["time", "ckpt step", "search regret", "search match %", "search lines/game",
             "search top-outs", "1-ply regret", "1-ply match %", "1-ply lines/game",
             "1-ply top-outs", "search hazard29 /100 lines", "search hazard29 by tap",
             "search capped %", "1-ply hazard29", "vs best (search)", "decision",
             "eval h"]  # fmt: skip


def write_progress_md(root: Path) -> None:
    rows = jsonl(root / "progress.jsonl")
    ticks = [r for r in rows if r["kind"] == "tick"]
    shown, hour = [], None
    for r in ticks:  # one row per hour, plus the latest
        if r["time"][:13] != hour or r is ticks[-1]:
            shown.append(r)
            hour = r["time"][:13]
    out = ["# Stage 2 async pipeline progress", "",
           f"Updated {now()}. Machine-readable: progress.jsonl. "
           "Status: `python -m stackkit_net.stage2.pipeline status ROOT`. Stop: create ROOT/STOP.",
           "", "## Throughput (hourly)", "", md_row(TICK_COLS.values()),
           md_row(["---"] * len(TICK_COLS))]  # fmt: skip
    out += [md_row(r.get(k) for k in TICK_COLS) for r in shown]
    out += ["", "## Evaluations (extended oracle set + held-out games; promotion WITH SEARCH)", "",
            md_row(EVAL_COLS), md_row(["---"] * len(EVAL_COLS))]  # fmt: skip
    for r in rows:
        if r["kind"] != "eval":
            continue
        s, o, v = r["search"], r["1ply"], r.get("vs_best")
        vs = "-"
        if v and v.get("rule") == "survival":
            ci = v["hazard_ci"] or ["?", "?"]
            vs = (f"vs {v['best']}: hazard {v['hazard_diff']} [{ci[0]}, {ci[1]}] hi < 0; "
                  f"regret CI lo {v['regret_ci_lo']} < {v['regret_threshold']}; "
                  f"lines {v['lines_diff']}")  # fmt: skip
        elif v:
            vs = (f"vs {v['best']}: {v['regret_ci_hi']:+.3f} < {v['regret_threshold']:.3f}; "
                  f"{v['lines_ci_lo']:+.1f} > {v['lines_threshold']:.1f}")  # fmt: skip
        out.append(md_row([r["time"], r["step"], s["regret"], s["match"], s["lines"],
                           s["topouts"], o["regret"], o["match"], o["lines"], o["topouts"],
                           s.get("hazard29", "-"),
                           " ".join(f"{k}:{x}" for k, x in s.get("hazard29_by_tap", {}).items())
                           or "-", s.get("capped", "-"), o.get("hazard29", "-"), vs,
                           r["decision"], r["eval_h"]]))  # fmt: skip
    events = [r for r in rows if r["kind"] == "event"]
    if events:
        out += ["", "## Events", ""] + [f"- {r['time']} {r['msg']}" for r in events]
    write_atomic(root / "progress.md", "\n".join(out) + "\n")


def event(root: Path, msg: str) -> None:
    log(root, "supervisor", msg)
    with open(root / "progress.jsonl", "a") as f:
        f.write(json.dumps({"kind": "event", "time": now(), "msg": msg}) + "\n")
    write_progress_md(root)


def status(root: Path) -> str:
    t = tick(root)
    hb = root / "heartbeat"
    age = time.time() - hb.stat().st_mtime if hb.exists() else None
    state = ("STOP requested" if stopped(root) else
             "running" if age is not None and age < 120 else "NOT running")  # fmt: skip
    rows = jsonl(root / "progress.jsonl")
    evals = [r for r in rows if r["kind"] == "eval"]
    lines = [state + (f" (supervisor heartbeat {age:.0f}s ago)" if age is not None else ""),
             f"learner step {t['learner_step']} ({t['steps_per_h']}/h), "
             f"KL weight {t['kl_weight']}, latest ckpt {t['latest_ckpt']}, best {t['best']}",
             f"games {t['games']} ({t['games_last_h']} in the last hour), "
             f"positions {t['positions']}, "
             f"self-play lines/game (last 100) {t['lines_selfplay_last_100']}"]  # fmt: skip
    for e in evals[-3:]:
        se, o = e["search"], e["1ply"]
        lines.append(f"eval step {e['step']}: search regret {se['regret']} match {se['match']} "
                     f"lines {se['lines']} hazard29 {se.get('hazard29')} | "
                     f"1-ply regret {o['regret']} lines {o['lines']} "
                     f"-> {e['decision']}")  # fmt: skip
    return "\n".join(lines)


# --- supervisor ---


class MS(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("tp", "ap", "tf", "af", "tv", "av", "ae")
    ]


def commit_gb() -> float:
    m = MS()
    m.len = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.af / 2**30


def kill_tree(p: subprocess.Popen) -> None:
    subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    p.wait()


def run(root: Path, sets: list[str]) -> None:
    cfg = load_config(root, sets)
    for d in ("ckpt", "replay", "evals", "logs"):
        (root / d).mkdir(parents=True, exist_ok=True)
    if latest_ckpt(root) is None:
        shutil.copy(path(root, cfg["init"]), ckpt_path(root, 0))
    (root / "supervisor.pid").write_text(str(os.getpid()))
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1")
    env["OPENBLAS_NUM_THREADS"] = "1"  # each BLAS thread commits its own buffer; no BLAS work here
    env["STACKKIT_ENGINE_DIR"] = str(path(root, cfg["engine_dir"]))
    me = [sys.executable, "-m", "stackkit_net.stage2.pipeline"]
    specs = {f"actor-{k}": [*me, "actor", str(root), "--id", str(k)] for k in range(cfg["actors"])}
    specs["learner"] = [*me, "learner", str(root)]
    if cfg["eval_mode"] == "process":
        specs["evaluator"] = [*me, "evaluator", str(root)]
    procs: dict[str, subprocess.Popen] = {}
    crashes: dict[str, list[float]] = {n: [] for n in specs}

    def spawn(name):
        f = open(root / "logs" / f"{name}.out", "a")
        f.write(f"\n=== {now()} {' '.join(specs[name])}\n")
        f.flush()
        flags = BELOW_NORMAL if name == "evaluator" else 0
        procs[name] = subprocess.Popen(specs[name], cwd=REPO, env=env, stdout=f,
                                       stderr=subprocess.STDOUT, creationflags=flags)  # fmt: skip

    event(root, f"supervisor start pid {os.getpid()}, {cfg['actors']} actors, commit avail "
                f"{commit_gb():.1f} GB, latest ckpt {latest_ckpt(root)}")  # fmt: skip
    for name in specs:
        spawn(name)
    next_tick = 0.0
    while True:
        (root / "heartbeat").write_text(now())
        if stopped(root):
            break
        if commit_gb() < cfg["min_commit_gb"]:
            (root / "STOP").write_text(f"memory guard {now()}: commit avail {commit_gb():.2f} GB\n")
            event(root, f"memory guard: available commit {commit_gb():.2f} GB < "
                        f"{cfg['min_commit_gb']} GB, stopping")  # fmt: skip
            break
        for name, p in list(procs.items()):
            if p.poll() is not None and not stopped(root):
                t = time.time()
                crashes[name] = [c for c in crashes[name] if c > t - 3600] + [t]
                if len(crashes[name]) >= 5:
                    (root / "STOP").write_text(f"crash loop {name} {now()}\n")
                    event(root, f"{name} exited 5 times within an hour: stopping (logs/{name}.out)")
                    break
                event(root, f"{name} exited with code {p.returncode}; restarted (logs/{name}.out)")
                spawn(name)
        if time.monotonic() > next_tick:
            next_tick = time.monotonic() + 600
            with open(root / "progress.jsonl", "a") as f:
                f.write(json.dumps(tick(root) | {"commit_gb": round(commit_gb(), 1)}) + "\n")
            write_progress_md(root)
        time.sleep(10)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and any(p.poll() is None for p in procs.values()):
        time.sleep(2)
    for name, p in procs.items():
        if p.poll() is None:
            kill_tree(p)
            log(root, "supervisor", f"{name} killed after the 60 s grace period")
    event(root, "supervisor stopped (STOP file); resume with the start command")


def start(root: Path, sets: list[str]) -> None:
    """Detached supervisor through WMI's Win32_Process.Create, so it outlives this shell and its
    job object."""
    (root / "STOP").unlink(missing_ok=True)
    load_config(root, sets)
    cmd = f'"{sys.executable}" -m stackkit_net.stage2.pipeline run "{root.resolve()}"'
    ps = ("$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
          f"@{{CommandLine='{cmd}'; CurrentDirectory='{REPO}'}}; "
          "'pid ' + $r.ProcessId + ', return ' + $r.ReturnValue")  # fmt: skip
    print(subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                         text=True).stdout.strip())  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m stackkit_net.stage2.pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("cmd", choices=("start", "run", "status", "actor", "learner", "evaluator"))
    ap.add_argument("root", type=Path)
    ap.add_argument("--id", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], help="config key=JSON value")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    if a.cmd == "start":
        start(root, a.set)
    elif a.cmd == "run":
        run(root, a.set)
    elif a.cmd == "status":
        print(status(root))
    elif a.cmd == "actor":
        actor(root, a.id)
    else:
        globals()[a.cmd](root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
