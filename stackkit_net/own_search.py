"""StackKit-Net's own search: an AlphaGo-style playout search where every judgement is learned.

StackRabbit supplies only the rules (legal placements, line clears, levels: the
engine_drivers/own_search driver against the unmodified engine). For each move:

1. Shortlist: the policy head scores every first placement; for the top `firsts` of them it
   scores every second placement of the next piece on the afterstate, with the logits averaged
   over the unknown piece after it (NES transition table). Pairs are taken by joint
   log-probability log pi(first) + log pi(second | first), at most `cap` per first placement,
   until `breadth` pairs.
2. Sequences: `playouts` sequences of `length` + 1 pieces sampled from StackRabbit's
   transition table (the first one conditioned on the next piece) with a seed derived from the
   position and `seed`; all pairs share them. The last piece is the leaf's next-piece input.
3. Playouts (C++): each move by the learned rollout policy (weights file, see
   train_rollout); a playout ends in a leaf after `length` moves, or in a death.
4. Leaves: the value head, batched, inputs as hybrid.leaf_inputs. Aggregation as
   hybrid.aggregate: pair = reward + mean over playouts, first placement = max over its pairs.
   First placements without a pair rate OUTSIDE + their policy logit (below every searched one).

Rollout (A) is linear: per gravity band, w . 9 D-T features + c[lines cleared]. The D-T
features are fixed hand-picked features; the weights are learned (listwise KL to the teacher's
softmax(rating / tau), as nn.train). The owner prefers learned over hand-made judgements: (B), a
tiny network on the raw board, is the planned replacement (openspec change own-search).

Test switches: rollout="sr" (StackRabbit's pickLockPlacement), shortlist="sr" (StackRabbit's
pairs), sequences="canonical" (StackRabbit's batches): with all three the driver reproduces
hybrid_lookup (tests/test_own_search.py).

Usage: python -m stackkit_net.own_search train-rollout OUT.txt --packed DIR [--packed DIR ...]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stackkit_net.data.pack import DT_NAMES, candidates
from stackkit_net.engine import Afterstates, EngineError, binary, encode_request
from stackkit_net.hybrid import aggregate, leaf_inputs
from stackkit_net.nn import model as M
from stackkit_net.nn.search import TRANSITION, level_after

HEADER = "own-rollout linear 1"
N_DT = len(DT_NAMES)
BANDS = 3  # gravity bands: level < 19, 19-28, >= 29 (as model.candidate_features)
OUTSIDE = -1e4
STATS = ("moves", "leaves", "pairs", "scored", "search_s", "playout_s", "lookup_s",
         "shortlist_s", "net_s", "total_s")  # fmt: skip


def band(level) -> np.ndarray:
    level = np.asarray(level)
    return (level >= 19).astype(np.int64) + (level >= 29)


# --- sequences ---------------------------------------------------------------------------------


def position_seed(p: dict, seed: int = 0) -> list[int]:
    key = f"{p['board']}|{p['level']}|{p['lines']}|{p['cur_piece']}|{p['next_piece']}|"
    return [zlib.crc32((key + p["timeline"]).encode()), seed]


def sample_sequences(next_piece: int, n: int, length: int, seed) -> np.ndarray:
    """[n, length] pieces from StackRabbit's transition table, the first conditioned on
    `next_piece`; numpy.random.default_rng(seed)."""
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(TRANSITION, 1)
    cdf[:, -1] = 1.0
    out = np.empty((n, length), dtype=np.int8)
    prev = np.full(n, next_piece)
    for j in range(length):
        prev = (rng.random(n)[:, None] < cdf[prev]).argmax(1)
        out[:, j] = prev
    return out


# --- rollout policy (A) ------------------------------------------------------------------------


class LinearRollout(nn.Module):
    """Per gravity band: w . normalized D-T features + c[lines cleared]."""

    def __init__(self, dt_mean=None, dt_std=None):
        super().__init__()
        self.register_buffer("dt_mean", torch.as_tensor(dt_mean or [0.0] * N_DT).float())
        self.register_buffer("dt_std", torch.as_tensor(dt_std or [1.0] * N_DT).float())
        self.w = nn.Parameter(torch.zeros(BANDS, N_DT))
        self.c = nn.Parameter(torch.zeros(BANDS, 5))

    def forward(self, dt, cleared, bands):
        x = (dt.float() - self.dt_mean) / self.dt_std
        return (x * self.w[bands]).sum(1) + self.c[bands, cleared]

    def raw(self) -> np.ndarray:
        """[BANDS, 14] weights on raw features (normalization folded in, constants dropped:
        they do not change the argmax within a position)."""
        w = (self.w / self.dt_std).detach().double().numpy()
        return np.concatenate([w, self.c.detach().double().numpy()], 1)


def export_rollout(weights: np.ndarray, path) -> None:
    rows = [" ".join(f"{v:.9g}" for v in r) for r in np.asarray(weights, dtype=np.float32)]
    Path(path).write_text(HEADER + "\n" + "\n".join(rows) + "\n")


def load_rollout(path) -> np.ndarray:
    head, *rest = Path(path).read_text().splitlines()
    if head.strip() != HEADER:
        raise ValueError(f"{path}: expected header {HEADER!r}, got {head!r}")
    w = np.array([float(v) for r in rest for v in r.split()], dtype=np.float32)
    if w.size != BANDS * (N_DT + 5):
        raise ValueError(f"{path}: expected {BANDS * (N_DT + 5)} weights, got {w.size}")
    return w.reshape(BANDS, N_DT + 5)


def rollout_scores(weights: np.ndarray, dt, cleared, level) -> np.ndarray:
    """The C++ rollout's scores (float32) for candidates: raw D-T features [n, 9], lines
    cleared [n], level (scalar or [n])."""
    w = np.asarray(weights, dtype=np.float32)[band(np.broadcast_to(level, len(dt)))]
    dt = np.asarray(dt, dtype=np.float32)
    return (w[:, :N_DT] * dt).sum(1, dtype=np.float32) + w[np.arange(len(dt)), N_DT + cleared]


def _subset(dirs: list[Path], chunks: int) -> dict:
    """The first `chunks` chunks of each packed dir: the arrays needed here. `depth0` is NaN
    for chunks packed without it."""
    from stackkit_net.data.pack import _array

    paths = [p for d in dirs for p in sorted(Path(d).glob("chunk-*.npz"))[:chunks]]
    keys = ("seed", "level", "ncand", "dt", "cleared", "rating")
    d = {k: np.concatenate([_array(p, k) for p in paths]) for k in keys}
    d0 = []
    for p in paths:
        with np.load(p) as z:
            n = int(z["ncand"].sum())
            d0.append(z["depth0"].astype(np.float32) if "depth0" in z.files else np.full(n, np.nan))
    d["depth0"] = np.concatenate(d0)
    return d


def _metrics(scores: np.ndarray, rating: np.ndarray, mask: np.ndarray, tau, floor) -> dict:
    """Listwise KL to softmax(rating / tau), top-1 agreement with the teacher, mean regret."""
    from stackkit_net.nn.train import listwise_kl, policy_target

    s, r, m = (torch.as_tensor(x) for x in (scores, rating, mask))
    kl = listwise_kl(s, policy_target(r, m, tau, floor), m).item()
    choice = s.masked_fill(~m, -torch.inf).argmax(1)
    best = r.masked_fill(~m, -torch.inf).max(1).values
    got = r.gather(1, choice[:, None])[:, 0]
    return {"kl": kl, "top1": (got == best).float().mean().item(),
            "regret": (best - got).mean().item()}  # fmt: skip


def train_rollout(dirs, out: Path, chunks=4, steps=400, lr=0.05, tau=4.9, floor=-1000.0,
                  val_frac=0.05) -> dict:  # fmt: skip
    """Fit rollout (A) on the first `chunks` chunks of each packed dir (CPU, full batch Adam),
    export it to `out` and write `out`.json with train/val metrics (and StackRabbit's depth-0
    choice on the same val positions, when the data has it)."""
    from stackkit_net.data.pack import is_val
    from stackkit_net.nn.train import listwise_kl, padded, policy_target

    t0 = time.monotonic()
    d = _subset(dirs, chunks)
    val = is_val(d["seed"], val_frac)
    cand_level = np.repeat(d["level"], d["ncand"])
    dt = d["dt"].astype(np.float32)
    mean, std = dt.mean(0), dt.std(0) + 1e-6
    model = LinearRollout(mean.tolist(), std.tolist())
    sets = {}
    for name, sel in (("train", ~val), ("val", val)):
        cm = np.repeat(sel, d["ncand"])
        nc = d["ncand"][sel]
        off = np.concatenate([[0], np.cumsum(nc, dtype=np.int64)[:-1]])
        sets[name] = {
            "dt": torch.as_tensor(dt[cm]),
            "cleared": torch.as_tensor(d["cleared"][cm].astype(np.int64)),
            "band": torch.as_tensor(band(cand_level[cm])),
            "level": cand_level[cm],
            "rating": torch.as_tensor(padded(d["rating"][cm].astype(np.float32), off, nc, -np.inf)),
            "mask": torch.as_tensor(np.arange(nc.max()) < nc[:, None]),
            "d0": padded(d["depth0"][cm], off, nc, -np.inf),
        }
    tr = sets["train"]
    target = policy_target(tr["rating"], tr["mask"], tau, floor)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        s = torch.full(tr["mask"].shape, -torch.inf)
        s[tr["mask"]] = model(tr["dt"], tr["cleared"], tr["band"])
        loss = listwise_kl(s, target, tr["mask"])
        opt.zero_grad()
        loss.backward()
        opt.step()
    w = model.raw()
    export_rollout(w, out)
    w = load_rollout(out)  # metrics of the exported (float32, raw-unit) policy
    res = {"weights": str(out), "chunks_per_dir": chunks, "dirs": [str(x) for x in dirs],
           "steps": steps, "lr": lr, "tau": tau, "floor": floor}  # fmt: skip
    for name, st in sets.items():
        mask, rating = st["mask"].numpy(), st["rating"].numpy()
        sc = np.full(mask.shape, -np.inf, dtype=np.float32)
        sc[mask] = rollout_scores(w, st["dt"].numpy(), st["cleared"].numpy(), st["level"])
        res[name] = {"positions": int(len(mask)), **_metrics(sc, rating, mask, tau, floor)}
        has = ~np.isnan(st["d0"]).any(1)  # positions packed with StackRabbit's depth-0 rating
        if has.any():
            res[name]["positions_with_depth0"] = int(has.sum())
            res[name]["linear_on_those"] = _metrics(sc[has], rating[has], mask[has], tau, floor)
            res[name]["stackrabbit_depth0_on_those"] = _metrics(
                st["d0"][has], rating[has], mask[has], tau, floor
            )
    res["seconds"] = round(time.monotonic() - t0, 1)
    Path(str(out) + ".json").write_text(json.dumps(res, indent=1) + "\n")
    return res


# --- search ------------------------------------------------------------------------------------


class Driver:
    """A long-lived own_search process (weights file or None). Not thread-safe."""

    def __init__(self, weights=None):
        args = [str(binary("own_search"))] + ([str(weights)] if weights else [])
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()

    def __call__(self, line: str) -> dict:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        r = json.loads(self.proc.stdout.readline() or '{"error":"own_search exited"}')
        if "error" in r:
            raise EngineError(f"own_search: {r['error']}")
        return r


def board_string(rows) -> str:
    return "".join(f"{int(r):010b}" for r in rows)


def select_pairs(joint: list[tuple[float, str, str]], breadth: int, cap: int) -> list:
    """Pairs (score, first, second) by score, at most `cap` per first, until `breadth`."""
    out, used = [], {}
    for score, first, second in sorted(joint, key=lambda x: -x[0]):
        if len(out) == breadth:
            break
        if used.get(first, 0) < cap:
            used[first] = used.get(first, 0) + 1
            out.append((score, first, second))
    return out


class OwnSearch:
    """The own search as an oracle-benchmark agent (callable) and a game agent (evaluate).

    rollout: weights file of rollout (A), or "sr" (test switch). shortlist: "policy" or "sr"
    (test switch); sequences: "sampled" or "canonical" (test switch). `net` and `lock` let
    threads share one network (call it under `lock`)."""

    def __init__(self, checkpoint, rollout, device: str | None = None, playouts: int = 400,
                 length: int = 6, breadth: int = 12, firsts: int = 8, cap: int = 3,
                 seed: int = 0, shortlist: str = "policy", sequences: str = "sampled",
                 net=None, lock=None):  # fmt: skip
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = net if net is not None else M.load(checkpoint, self.device)
        if getattr(self.net, "depth0", ""):
            raise ValueError("own search needs a net without the depth-0 input")
        self.lock = lock or contextlib.nullcontext()
        self.sr_rollout = rollout == "sr"
        self.driver = Driver(None if self.sr_rollout else rollout)
        self.af = Afterstates().__enter__()
        self.playouts, self.length, self.breadth = playouts, length, breadth
        self.firsts, self.cap, self.seed = firsts, cap, seed
        self.shortlist, self.sequences = shortlist, sequences
        self.stats = dict.fromkeys(STATS, 0)
        self.last: dict = {}

    def close(self) -> None:
        self.driver.close()
        self.af.__exit__()

    @torch.inference_mode()
    def _logits(self, boards, feats_list, dt) -> list[np.ndarray]:
        """Policy logits of one board batch under several feature sets (trunk runs once)."""
        with self.lock:
            dev = next(self.net.parameters()).device
            pooled = self.net.pooled(boards.to(dev))
            dt = dt.to(dev)
            return [self.net.heads(pooled, f.to(dev), dt)[0].float().cpu().numpy()
                    for f in feats_list]  # fmt: skip

    @torch.inference_mode()
    def values(self, boards, feats, dt) -> np.ndarray:
        """Value head on leaf inputs, in chunks."""
        out = []
        with self.lock:
            dev = next(self.net.parameters()).device
            for i in range(0, len(boards), 4096):
                x = (t[i : i + 4096].to(dev) for t in (boards, feats, dt))
                _, vout, _ = self.net(*x)
                out.append(self.net.expected_value(vout).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros(0, dtype=np.float32)

    def _cands(self, board: str, placements: list):
        c = candidates({"board": board}, placements)
        return c, M.unpack_boards(torch.as_tensor(c["bits"])), torch.as_tensor(c["dt"])

    def policy_pairs(self, p: dict) -> tuple[list, dict[str, float]]:
        """-> (pairs [(score, first key, second key)], first-placement logits)."""
        lv, ln, tlen = p["level"], p["lines"], len(p["timeline"])
        first = self.af(p["board"], lv, ln, p["cur_piece"], p["timeline"])
        if not first:
            return [], {}
        c1, b1, dt1 = self._cands(p["board"], first)
        m = len(first)

        def full(v, k):
            return torch.full((k,), v, dtype=torch.long)

        cl1 = torch.as_tensor(c1["cleared"]).long()
        f1 = M.candidate_features(full(p["next_piece"], m), full(lv, m), full(ln, m),
                                  full(tlen, m), cl1)  # fmt: skip
        (logit1,) = self._logits(b1, [f1], dt1)
        logits = dict(zip(c1["keys"], map(float, logit1), strict=True))
        lp1 = torch.as_tensor(logit1).log_softmax(0).numpy()
        keep = np.argsort(-lp1, kind="stable")[: self.firsts]
        # second placements on each kept afterstate (move generation at the root level, as the
        # driver and StackRabbit's searchDepth2 do)
        groups, boards, dts, lvls, lines = [], [], [], [], []
        for i in keep:
            board = board_string(first[i][2])
            sec = self.af(board, lv, ln + first[i][1], p["next_piece"], p["timeline"])
            if not sec:
                continue
            c2, b2, dt2 = self._cands(board, sec)
            groups.append((c1["keys"][i], lp1[i], c2["keys"]))
            boards.append(b2)
            dts.append(dt2)
            lv2 = level_after(lv, ln, first[i][1])
            lvls.append(torch.full((len(sec),), lv2, dtype=torch.long))
            cl2 = torch.as_tensor(c2["cleared"]).long()
            lines.append((torch.full((len(sec),), ln + first[i][1], dtype=torch.long), cl2))
        if not groups:
            return [], logits
        b2, dt2, lv2 = torch.cat(boards), torch.cat(dts), torch.cat(lvls)
        ln2, cl2 = (torch.cat(x) for x in zip(*lines, strict=True))
        k = len(b2)
        feats = [M.candidate_features(full(q, k), lv2, ln2, full(tlen, k), cl2) for q in range(7)]
        per_piece = self._logits(b2, feats, dt2)
        expected = TRANSITION[p["next_piece"]] @ np.stack(per_piece)  # [k]
        joint, at = [], 0
        for key1, l1, keys2 in groups:
            lp2 = torch.as_tensor(expected[at : at + len(keys2)]).log_softmax(0).numpy()
            joint += [(float(l1 + v), key1, key2) for key2, v in zip(keys2, lp2, strict=True)]
            at += len(keys2)
        return select_pairs(joint, self.breadth, self.cap), logits

    def request(self, p: dict, pairs: str) -> str:
        if self.sequences == "canonical":
            seqs = "canonical"
        else:
            s = sample_sequences(p["next_piece"], self.playouts, self.length + 1,
                                 position_seed(p, self.seed))  # fmt: skip
            seqs = "".join(map(str, s.ravel().tolist()))
        base = encode_request(p["board"], p["level"], p["lines"], p["cur_piece"], p["next_piece"],
                              p["timeline"], self.playouts, self.length, self.breadth)  # fmt: skip
        return base + f"{pairs}|{'sr' if self.sr_rollout else 'w'}|{seqs}|"

    def score(self, p: dict) -> dict[str, float]:
        t0 = time.perf_counter()
        logits: dict[str, float] = {}
        if self.shortlist == "sr":
            pairs = "sr"
        else:
            chosen, logits = self.policy_pairs(p)
            if not chosen:  # no legal pair: policy order only
                self.last = {"pairs": [], "rec": None}
                return {k: OUTSIDE + v for k, v in logits.items()}
            pairs = ";".join(f"{a.replace('|', ',')},{b.replace('|', ',')}" for _, a, b in chosen)
        t1 = time.perf_counter()
        rec = self.driver(self.request(p, pairs))
        t2 = time.perf_counter()
        leaf = np.zeros(0, dtype=np.float32)
        if rec["meta"]:
            leaf = self.values(*leaf_inputs(rec, len(p["timeline"]))).astype(np.float32)
        ratings = aggregate(rec, leaf)
        t3 = time.perf_counter()
        out = {k: OUTSIDE + v for k, v in logits.items() if k not in ratings} | ratings
        st = self.stats
        for k, v in (("moves", 1), ("leaves", len(rec["meta"]) // 5), ("scored", rec["scored"]),
                     ("pairs", sum(x[2] for x in rec["pairs"])), ("search_s", rec["ms"] / 1000),
                     ("playout_s", rec["playout_ms"] / 1000), ("shortlist_s", t1 - t0),
                     ("lookup_s", t2 - t1), ("net_s", t3 - t2), ("total_s", t3 - t0)):  # fmt: skip
            st[k] = st.get(k, 0) + v
        self.last = {"pairs": pairs, "rec": rec}
        return out

    __call__ = score

    def evaluate(self, pos: dict, placements: list, d0=None):
        """Game agent (data.dagger.play_game): ratings per listed placement, -inf if unrated."""
        if not placements:
            return [], np.zeros(0), np.zeros(0)
        r = self.score(pos)
        keys = [c[0] for c in placements]
        x = np.array([r.get(k, -np.inf) for k in keys], dtype=float)
        return keys, x, x


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-rollout", help="fit rollout (A) and export it")
    t.add_argument("out", type=Path)
    t.add_argument("--packed", type=Path, action="append", required=True)
    t.add_argument("--chunks", type=int, default=4, help="first N chunks of each packed dir")
    t.add_argument("--steps", type=int, default=400)
    t.add_argument("--lr", type=float, default=0.05)
    t.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    res = train_rollout(a.packed, a.out, a.chunks, a.steps, a.lr)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
