"""Batched stage-2 play: the network + engine evaluator for many concurrent searches, seeded
self-play games that record training targets, held-out games, and a search agent for the
oracle benchmark.

Rules, legal placements, afterstates and the piece sequence come from StackRabbit through our
drivers: student_game plays each game (seeded, mt19937 + StackRabbit's transition table) and
a pool of afterstates processes enumerates the search's deeper placements in parallel.
"""

from __future__ import annotations

import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from stackkit_net import engine
from stackkit_net.data.pack import candidates
from stackkit_net.nn import model as M
from stackkit_net.stage2.gumbel import Expansion, Request, drive, search

CELLS = [(18, "X....."), (18, "X..."), (19, "X....."), (19, "X..."), (29, "X....."), (29, "X...")]
# Held-out game seeds: the first 150 are runs/scratch/select_test.py's (k = 25..49 of the
# 2,050,000 range); k = 50..74 (2,050,300-2,050,449, unused by any data or eval) extend it to 300.
HELD_OUT = [{"seed": 2_050_000 + k * 6 + c, "level": lv, "timeline": tl}
            for k in range(25, 75) for c, (lv, tl) in enumerate(CELLS)]  # fmt: skip
CHUNK = 8192  # boards per trunk pass
SURVIVAL_LEVEL = 29  # NES speed is constant from here: survival is a per-piece risk


def start_cell(seed: int, mix: dict | None) -> tuple[int, str]:
    """A self-play game's (start level, timeline): the CELLS cycle by seed without `mix`, else a
    draw seeded by the game seed from `mix` = {"level/timeline": weight} (normalised)."""
    if not mix:
        return CELLS[seed % 6]
    lv, tl = random.Random(seed).choices(list(mix), list(mix.values()))[0].split("/")
    return int(lv), tl


class Evaluator:
    """Answers Requests: engine enumeration on a pool of afterstates processes (in parallel),
    featurisation, then one batched network pass for all requests' (placement, next piece) rows."""

    def __init__(self, model: M.Net, device: str, workers: int = 12):
        self.model, self.device = model, device
        self.engines = [engine.Afterstates().__enter__() for _ in range(workers)]
        self.calls = self.rows = 0

    def close(self) -> None:
        for e in self.engines:
            e.__exit__()

    def enumerate(self, reqs: list[Request]) -> list[list]:
        out = [r.placements for r in reqs]
        need = [i for i, r in enumerate(reqs) if r.placements is None]
        w = len(self.engines)
        for s in range(0, len(need), w):
            chunk = need[s : s + w]
            for e, i in zip(self.engines, chunk, strict=False):
                r = reqs[i]
                e.send(r.board, r.level, r.lines, r.piece, r.timeline)
            for e, i in zip(self.engines, chunk, strict=False):
                out[i] = e.recv()
        self.calls += len(need)
        return out

    @torch.inference_mode()
    def __call__(self, reqs: list[Request]) -> list[Expansion | None]:
        placements = self.enumerate(reqs)
        live = [i for i, p in enumerate(placements) if p]
        if not live:
            return [None] * len(reqs)
        cands = {i: candidates({"board": reqs[i].board}, placements[i]) for i in live}
        bits = np.concatenate([cands[i]["bits"] for i in live])
        dt = np.concatenate([cands[i]["dt"] for i in live])
        cleared = np.concatenate([cands[i]["cleared"] for i in live]).astype(np.int64)
        off = np.cumsum([0] + [len(cands[i]["keys"]) for i in live])
        idx, nxt, lv, ln, tl = [], [], [], [], []
        for k, i in enumerate(live):
            r, m = reqs[i], off[k + 1] - off[k]
            for v in r.variants:
                idx.append(np.arange(off[k], off[k + 1]))
                nxt.append(np.full(m, v))
                lv.append(np.full(m, r.level))
                ln.append(np.full(m, r.lines))
                tl.append(np.full(m, len(r.timeline)))
        idx = np.concatenate(idx)
        logits, value, reward = self.forward(
            bits, dt, cleared, idx, *(np.concatenate(x) for x in (nxt, lv, ln, tl))
        )
        self.rows += len(idx)
        out: list[Expansion | None] = [None] * len(reqs)
        pos = 0
        for k, i in enumerate(live):
            r, m = reqs[i], off[k + 1] - off[k]
            n = m * len(r.variants)
            c = cands[i]
            out[i] = Expansion(
                c["keys"], c["cleared"], [p[2] for p in placements[i]],
                *(x[pos : pos + n].reshape(len(r.variants), m) for x in (logits, reward, value)),
                r, {"bits": c["bits"], "dt": c["dt"]},
            )  # fmt: skip
            pos += n
        return out

    def forward(self, bits, dt, cleared, idx, nxt, level, lines, tlen):
        """Trunk once per board, heads once per (board, next piece) row -> numpy
        (logits, expected value, expected reward), one entry per row."""
        dev, t = self.device, torch.as_tensor
        net = self.model
        with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
            pooled = torch.cat([
                net.pooled(M.unpack_boards(t(bits[s : s + CHUNK], device=dev)))
                for s in range(0, len(bits), CHUNK)
            ])  # fmt: skip
            ti = t(idx, device=dev)
            cl = t(cleared, device=dev)[ti]
            lvl = t(level, device=dev)
            feats = M.candidate_features(t(nxt, device=dev), lvl, t(lines, device=dev),
                                         t(tlen, device=dev), cl)  # fmt: skip
            logits, vout, rout = net.outputs(pooled[ti], feats, t(dt, device=dev)[ti])
        table = M.points(torch.arange(5, device=dev)[None, :], lvl[:, None])
        reward = (rout.float().softmax(1) * table).sum(1)
        value = net.expected_value(vout)
        return tuple(x.float().cpu().numpy() for x in (logits, value, reward))


def nstep_targets(rewards, after_values, gamma: float, n: int, terminal: bool, tol=0.05):
    """Value targets for the chosen afterstate at each move t of one game:
        z_t = sum_{i=1..k} gamma^(i-1) r_{t+i} + gamma^k B_{t+k},  k = min(n, T-1-t)
    (n = 0: until the game ends), B_j = after_values[j], and B_{T-1} = 0 after a top-out (the
    next piece could not be placed). Returns (z, mask): the last move of a capped game teaches
    nothing (z = its own estimate) and is masked, and so is any move whose bootstrap value is
    unknown (NaN, e.g. before a value head is trained) and weighs more than `tol`."""
    r = np.asarray(rewards, float)
    b = np.asarray(after_values, float).copy()
    T = len(r)
    if terminal and T:
        b[-1] = 0.0
    n = n or T
    z, mask = np.zeros(T), np.ones(T, bool)
    for t in range(T):
        k = min(n, T - 1 - t)
        disc = gamma ** np.arange(k)
        boot, w = b[t + k], gamma**k
        if np.isnan(boot):
            mask[t] = w <= tol
            boot = 0.0
        z[t] = disc @ r[t + 1 : t + 1 + k] + w * boot
        if k == 0 and not terminal:
            mask[t] = False
    return z, mask


def game(exe: Path, g: dict, cfg: dict, record: bool):
    """One seeded game through student_game, every move chosen by the search. Generator for
    drive(); returns (game-end record, position records or None). The record adds lines29 /
    moves29, the lines and moves when level SURVIVAL_LEVEL was first reached (None if never).
    cfg["level_cap"] (optional) ends the game, reason "levelcap", when that level is reached."""
    rng = np.random.default_rng(g["seed"]) if cfg["noise"] else None
    tl = g["timeline"]
    cmd = [str(exe), str(g["seed"]), str(g["level"]), tl, str(cfg["max_moves"])]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    pos, r, stats = [], {}, {"sims": 0, "q_gap": 0.0, "changed": 0}
    at29, cap = None, cfg.get("level_cap")
    try:
        for line in proc.stdout:
            r = json.loads(line)
            if r.get("gameEnd") or "error" in r:
                break
            if at29 is None and r["level"] >= SURVIVAL_LEVEL:
                at29 = (r["lines"], r["move"])
            if cap and r["level"] >= cap:
                r = {"gameEnd": True, "seed": g["seed"], "moves": r["move"], "lines": r["lines"],
                     "level": r["level"], "reason": "levelcap"}  # fmt: skip
                break
            req = Request(r["board"], r["level"], r["lines"], r["curPiece"], tl,
                          (r["nextPiece"],), r["c"])  # fmt: skip
            noise = rng.gumbel(size=len(r["c"])) if rng is not None else None
            res = yield from search(req, cfg["sims"], cfg["m"], cfg["gamma"], noise)
            proc.stdin.write(res.key + "\n")
            proc.stdin.flush()
            stats["sims"] += res.sims
            stats["changed"] += int(res.choice != int(np.argmax(res.root.logits[0])))
            if record:
                e = res.root
                pos.append({
                    "bits": e.extra["bits"], "dt": e.extra["dt"], "cleared": e.cleared,
                    "target": res.policy.astype(np.float16), "chosen": res.choice,
                    "level": r["level"], "lines": r["lines"], "next": r["nextPiece"],
                    "after_value": res.after_value, "root_value": res.value,
                })  # fmt: skip
    finally:
        proc.stdin.close()
        code = proc.wait()
    if r.get("reason") == "levelcap":
        code = 0  # closed stdin mid-game: the driver exits 3
    if "error" in r or not r.get("gameEnd") or code:
        raise engine.EngineError(f"student_game {g['seed']}: exit {code}, last line {r}")
    moves = max(r["moves"], 1)
    if at29 is None and r["level"] >= SURVIVAL_LEVEL:  # reached on the last move
        at29 = (r["lines"], r["moves"])
    end = r | {"startLevel": g["level"], "timeline": tl, "mode": cfg["mode"],
               "lines29": at29 and at29[0], "moves29": at29 and at29[1],
               "sims_per_move": round(stats["sims"] / moves, 2),
               "changed_vs_policy": round(stats["changed"] / moves, 4)}  # fmt: skip
    return end, pos if record else None


def game_arrays(g: dict, end: dict, pos: list[dict], cfg: dict) -> dict:
    """One game's position records -> arrays for training (stage2/train.py)."""
    level = np.array([p["level"] for p in pos])
    cl = np.array([int(p["cleared"][p["chosen"]]) for p in pos])
    rewards = M.points(torch.as_tensor(cl), torch.as_tensor(level)).numpy()
    boot = [np.nan if cfg["no_bootstrap"] else p["after_value"] for p in pos]
    z, vmask = nstep_targets(rewards, boot, cfg["gamma"], cfg["nstep"], end["reason"] == "topout")
    return {
        "seed": np.full(len(pos), g["seed"], np.int64),
        "level": level.astype(np.uint8),
        "lines": np.array([p["lines"] for p in pos], np.int16),
        "next": np.array([p["next"] for p in pos], np.int8),
        "tlen": np.full(len(pos), len(g["timeline"]), np.int8),
        "ncand": np.array([len(p["cleared"]) for p in pos], np.int16),
        "chosen": np.array([p["chosen"] for p in pos], np.int16),
        "reward": rewards.astype(np.float32),
        "z": z.astype(np.float32),
        "vmask": vmask,
        "root_value": np.array([p["root_value"] for p in pos], np.float32),
        "bits": np.concatenate([p["bits"] for p in pos]),
        "dt": np.concatenate([p["dt"] for p in pos]).astype(np.float16),
        "cleared": np.concatenate([p["cleared"] for p in pos]).astype(np.uint8),
        "target": np.concatenate([p["target"] for p in pos]),
    }


def play_games(checkpoint, games: list[dict], out: Path, cfg: dict, record_dir: Path | None,
               concurrency: int = 64, workers: int = 12, device: str = "cuda") -> dict:  # fmt: skip
    """Play `games` (resumable: seeds already in `out` are skipped), appending one JSON line per
    game to `out`; with record_dir, also write each game's training arrays to
    record_dir/game-<seed>.npz (before its line in `out`, so a kill never loses a recorded game).
    Returns throughput stats."""
    done = {json.loads(x)["seed"] for x in open(out)} if out.exists() else set()
    todo = [g for g in games if g["seed"] not in done]
    if record_dir:
        record_dir.mkdir(parents=True, exist_ok=True)
    model = M.load(checkpoint, device)
    ev, exe = Evaluator(model, device, workers), engine.binary("student_game")
    t0, moves = time.monotonic(), 0
    try:
        with open(out, "a") as f:
            gens = (game(exe, g, cfg, record_dir is not None) for g in todo)
            for i, (end, pos) in drive(gens, ev, concurrency):
                if record_dir and pos:
                    arrays = game_arrays(todo[i], end, pos, cfg)
                    tmp = record_dir / f"game-{todo[i]['seed']}.tmp.npz"
                    np.savez(tmp, **arrays)
                    tmp.replace(record_dir / f"game-{todo[i]['seed']}.npz")
                f.write(json.dumps(end) + "\n")
                f.flush()
                moves += end["moves"]
    finally:
        ev.close()
    secs = time.monotonic() - t0
    return {"games": len(todo), "moves": moves, "seconds": round(secs, 1),
            "moves_per_s": round(moves / max(secs, 1e-9), 1),
            "games_per_h": round(len(todo) / max(secs, 1e-9) * 3600, 1),
            "engine_calls": ev.calls, "network_rows": ev.rows}  # fmt: skip


class SearchAgent:
    """Benchmark agent (bench/agent.py interface, with score_many): the search's move gets the
    top score; the rest are ordered by the improved policy. sims = 0 is the 1-ply policy."""

    def __init__(self, checkpoint, sims: int, m: int = 3, gamma: float = 0.995,
                 device: str = "cuda", concurrency: int = 256):  # fmt: skip
        self.sims, self.m, self.gamma, self.concurrency = sims, m, gamma, concurrency
        self.ev = Evaluator(M.load(checkpoint, device), device)

    def close(self) -> None:
        self.ev.close()

    def score_many(self, positions: list[dict]) -> list[dict[str, float]]:
        def one(p):
            req = Request(p["board"], p["level"], p["lines"], p["cur_piece"], p["timeline"],
                          (p["next_piece"],))  # fmt: skip
            res = yield from search(req, self.sims, self.m, self.gamma)
            if res is None:
                return {}
            s = np.log(np.maximum(res.policy, 1e-30))
            s[res.choice] = s.max() + 1
            return dict(zip(res.root.keys, map(float, s), strict=True))

        out: list = [None] * len(positions)
        for i, s in drive((one(p) for p in positions), self.ev, self.concurrency):
            out[i] = s
        return out

    def __call__(self, position: dict) -> dict[str, float]:
        return self.score_many([position])[0]
