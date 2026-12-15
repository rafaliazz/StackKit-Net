"""The own search in Python: stackkit_net.own_search's search (policy shortlist, sampled
sequences, rollouts in lockstep, value leaf, aggregation), with StackRabbit's rules in-process
(stackkit_net.physics) and the networks as TensorRT engines (stackkit_net.trt) or any callables of
the same signature (export.RolloutGraph / PolicyValueGraph torch modules, for tests).

Behaviour is own_search.OwnSearch with the own_search driver's rollout ("w": the learned rollout
from a weights file, "sr": StackRabbit's pickLockPlacement): same pairs, sequences, playouts,
leaves and aggregation; tests/test_py_search.py compares the records.

Networks: rollout(cells float [N, 200], idx long [N, 51]) -> score [N]; pv(boards [N, 1, 20, 10],
feats [N, 18], dt [N, 9]) -> (logit [N], value [N]); both on torch tensors of `device`.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from stackkit_net.hybrid import aggregate
from stackkit_net.nn import model as M
from stackkit_net.nn.search import TRANSITION
from stackkit_net.own_search import (
    OUTSIDE,
    band,
    nnue3_extras,
    position_seed,
    sample_sequences,
    select_pairs,
    tap_column,
)
from stackkit_net.physics import LEARNED, ROOT, SR, Physics

STATS = ("moves", "leaves", "pairs", "scored", "shortlist_s", "search_s", "rollout_gpu_s",
         "net_s", "total_s")  # fmt: skip
SHIFTS = torch.arange(9, -1, -1)  # bit 9 = column 0


def load_nets(export_dir, fp16: bool = False, rollout_batch: int = 65536, pv_batch: int = 4800):
    """TensorRT engines of runs/export-style ONNX files: (rollout, policy/value)."""
    import json

    from stackkit_net.trt import TrtNet

    d = Path(export_dir)
    rollout = TrtNet(d / "rollout.onnx", rollout_batch, fp16)
    # a v4 rollout's tap-speed inputs: "tap" in the manifest (str of a list, [] before v4)
    rollout.tap = json.loads(
        json.loads((d / "manifest.json").read_text())["rollout"].get("tap", "[]")
    )
    return rollout, TrtNet(d / "policy_value.onnx", pv_batch, fp16)


class PySearch:
    """The own search as an oracle-benchmark agent (callable) and a game agent (evaluate).

    rollout_kind: "learned" (the `rollout` network) or "sr" (StackRabbit's pickLockPlacement).
    explore (self-play only, default 0): that many more first placements, sampled without
    replacement from the policy's softmax over the firsts outside the top `firsts`, each searched
    with one pair (its best second by policy), so the search can rate moves the shortlist misses.
    Threads may share `rollout`, `pv` (TrtNet is thread-safe) and `physics`."""

    def __init__(self, rollout, pv, rollout_kind: str = "learned", device: str = "cuda",
                 playouts: int = 400, length: int = 6, breadth: int = 12, firsts: int = 8,
                 cap: int = 3, seed: int = 0, physics: Physics | None = None,
                 explore: int = 0):  # fmt: skip
        if rollout_kind not in ("learned", "sr"):
            raise ValueError(f"rollout_kind {rollout_kind!r}")
        self.rollout, self.pv, self.kind = rollout, pv, rollout_kind
        self.device = torch.device(device)
        self.ph = physics or Physics()
        self.playouts, self.length, self.breadth = playouts, length, breadth
        self.firsts, self.cap, self.seed, self.explore = firsts, cap, seed, explore
        self.stats = dict.fromkeys(STATS, 0)
        self.last: dict = {}

    def close(self) -> None:
        pass

    # --- networks ------------------------------------------------------------------------------

    def _t(self, a, dtype=torch.long):
        return torch.as_tensor(np.asarray(a)).to(self.device, dtype)

    def _cells(self, rows) -> torch.Tensor:
        """[n, 20] 10-bit rows -> [n, 200] uint8 cells on the device (row 0 = top)."""
        r = self._t(rows.astype(np.int32), torch.int32)
        return ((r[:, :, None] >> SHIFTS.to(self.device, torch.int32)) & 1).reshape(len(r), 200)

    @torch.inference_mode()
    def _pv(self, rows, feats, dt, reps: int = 1):
        """(logit, value) as float32 numpy; boards from rows, repeated `reps` times (feats has
        reps * n rows: one feature set after the other)."""
        boards = self._cells(rows).float().reshape(-1, 1, 20, 10).repeat(reps, 1, 1, 1)
        dt = self._t(dt, torch.float32).repeat(reps, 1)
        logit, value = self.pv(boards, feats.to(self.device), dt)
        return logit.float().cpu().numpy(), value.float().cpu().numpy()

    @torch.inference_mode()
    def _choose(self, L: dict, level, nxt) -> np.ndarray:
        """The learned rollout's argmax per state (first on a tie, as the driver): L from
        list_placements (every count > 0), level and next piece per state."""
        cnt = L["count"].astype(np.int64)
        cells = self._cells(L["after"])
        rep = lambda a: self._t(np.repeat(a, cnt))  # noqa: E731
        idx = nnue3_extras(cells, self._t(L["cleared"]), rep(band(level)), rep(nxt),
                           self._t(L["dt"], torch.float32))  # fmt: skip
        if getattr(self.rollout, "tap", None):  # v4: + the game's tap speed
            idx = torch.cat(
                [idx, tap_column(self.rollout.tap, self._t(np.full(len(idx), self.tlen)))], 1
            )
        s = self.rollout(cells.float(), idx).float()
        k, w = len(cnt), int(cnt.max())
        row = torch.repeat_interleave(torch.arange(k, device=s.device), self._t(cnt).to(s.device))
        col = (
            torch.arange(len(s), device=s.device) - self._t(np.cumsum(cnt) - cnt).to(s.device)[row]
        )
        padded = torch.full((k, w), -torch.inf, device=s.device)
        padded[row, col] = s
        return padded.argmax(1).cpu().numpy()

    # --- search --------------------------------------------------------------------------------

    def _pairs(self, p: dict, addr: int, s0, logits: dict):
        """Policy shortlist (own_search.OwnSearch._shortlist): -> pairs [(key, reward, 1)], order,
        the states after each pair."""
        ph, tlen = self.ph, len(p["timeline"])
        F = ph.list_placements([addr], s0, [p["cur_piece"]], ROOT)
        n = len(F["key"])
        if n == 0:
            return [], [], s0[:0]
        keys = [f"{r}|{x}|{y}" for r, x, y in F["key"].tolist()]
        full = lambda v, k: torch.full((k,), v, dtype=torch.long)  # noqa: E731
        tl = lambda k: full(tlen, k)  # noqa: E731
        feats = M.candidate_features(full(p["next_piece"], n), full(p["level"], n),
                                     full(p["lines"], n), tl(n),
                                     torch.as_tensor(F["cleared"].astype(np.int64)))  # fmt: skip
        logit, _ = self._pv(F["after"], feats, F["dt"])
        logits.update(zip(keys, map(float, logit), strict=True))
        lp1 = torch.as_tensor(logit).log_softmax(0).numpy()
        by_policy = np.argsort(-lp1, kind="stable")
        keep, rest = by_policy[: self.firsts], by_policy[self.firsts :]
        main = len(keep)
        if self.explore and len(rest):
            rng = np.random.default_rng([*position_seed(p, self.seed), 1])
            pr = np.exp(lp1[rest] - lp1[rest].max())
            pick = rng.choice(rest, min(self.explore, len(rest)), replace=False, p=pr / pr.sum())
            keep = np.concatenate([keep, pick])
        k = len(keep)
        a1, r1 = ph.advance(
            np.full(k, addr, np.uint64), np.repeat(s0, k), F["placement"][keep], ROOT
        )
        S = ph.list_placements(np.full(k, addr, np.uint64), a1, np.full(k, p["next_piece"]), ROOT)
        counts = S["count"].astype(np.int64)
        m = len(S["key"])
        joint = []
        if m:
            level = torch.as_tensor(np.repeat(a1["level"], counts).astype(np.int64))
            lines = torch.as_tensor(np.repeat(a1["lines"], counts).astype(np.int64))
            cl = torch.as_tensor(S["cleared"].astype(np.int64))
            feats = torch.cat([M.candidate_features(full(q, m), level, lines, tl(m), cl)
                               for q in range(7)])  # fmt: skip
            logit2, _ = self._pv(S["after"], feats, S["dt"], reps=7)
            expected = TRANSITION[p["next_piece"]] @ logit2.reshape(7, m)
            at = 0
            for j, c in enumerate(counts):
                if c:
                    lp2 = torch.as_tensor(expected[at : at + c]).log_softmax(0).numpy()
                    joint += [(float(lp1[keep[j]] + v), j, i) for i, v in enumerate(lp2)]
                at += c
        chosen = select_pairs([x for x in joint if x[1] < main], self.breadth, self.cap)
        for j in range(main, k):  # explored firsts: their best pair (none if the next piece dies)
            chosen += sorted((x for x in joint if x[1] == j), key=lambda x: -x[0])[:1]
        js = np.array([j for _, j, _ in chosen], dtype=np.int64)
        flat = (np.cumsum(counts) - counts)[js] + np.array([i for _, _, i in chosen], np.int64)
        s2, r2 = ph.advance(np.full(len(js), addr, np.uint64), a1[js], S["placement"][flat], ROOT)
        order, pairs = [], []
        for j, r in zip(js, r1[js] + r2, strict=True):
            key = keys[keep[j]]
            if key not in order:
                order.append(key)
            pairs.append([key, float(r), 1])
        self.last["second"] = [f"{r}|{x}|{y}" for r, x, y in S["key"][flat].tolist()]
        self.last["explored"] = [keys[j] for j in keep[main:]]
        return pairs, order, s2

    def _playouts(self, addr: int, s2, seqs: np.ndarray) -> dict:
        """Every pair's playouts along `seqs` [playouts, length + 1], all advancing one move per
        round (own_search.cpp playAll). -> record fields s, reward, meta, rows, dt, scored."""
        ph, length, mode = self.ph, self.length, LEARNED if self.kind == "learned" else SR
        P = len(seqs)
        n = len(s2) * P
        state = np.repeat(s2, P)
        seq = np.tile(seqs.astype(np.int32), (len(s2), 1))
        roots = np.full(n, addr, np.uint64)
        reward = np.zeros(n, np.float32)
        fixed = np.full(n, np.nan, np.float32)
        done, leaf = np.zeros(n, bool), np.zeros(n, bool)
        meta, rows = np.zeros((n, 5), np.int64), np.zeros((n, 44), np.int64)
        dt, scored, gpu_s = np.zeros((n, 9), np.float32), 0, 0.0
        for i in range(length):
            live = np.flatnonzero(~done)
            if not len(live):
                break
            L = ph.list_placements(roots[live], state[live], seq[live, i], mode)
            cnt = L["count"]
            dead = cnt == 0
            fixed[live[dead]], done[live[dead]] = L["death"][dead], True
            alive, off = live[~dead], (np.cumsum(cnt) - cnt)[~dead]
            if not len(alive):
                break
            scored += len(L["key"])
            if mode == SR:
                choice = L["choice"][~dead]
                if (choice < 0).any():
                    raise RuntimeError("pickLockPlacement chose no listed placement")
            else:
                t = time.perf_counter()
                sub = {k: L[k] for k in ("after", "cleared", "dt")} | {"count": cnt[~dead]}
                choice = self._choose(sub, state["level"][alive], seq[alive, i + 1])
                gpu_s += time.perf_counter() - t
            pick = off + choice
            if i == length - 1:
                st = state[alive]
                meta[alive] = np.stack([st["level"], st["lines"], seq[alive, length],
                                        L["cleared"][pick], L["key"][pick, 2]], 1)  # fmt: skip
                rows[alive] = np.concatenate([st["board"] & 1023, L["after"][pick],
                                              L["piece"][pick]], 1)  # fmt: skip
                dt[alive] = L["dt"][pick]
                leaf[alive] = done[alive] = True
            else:
                state[alive], r = ph.advance(roots[alive], state[alive], L["placement"][pick], mode)
                reward[alive] += r
        return {"s": [None if x else float(v) for x, v in zip(leaf, fixed, strict=True)],
                "reward": reward[leaf], "meta": meta[leaf], "rows": rows[leaf], "dt": dt[leaf],
                "scored": scored, "rollout_gpu_s": gpu_s}  # fmt: skip

    def score(self, p: dict) -> dict[str, float]:
        t0 = time.perf_counter()
        # `root` keeps the bytes at `addr` alive through the search
        root, addr, s0, _ = self.ph.root(p["board"], p["level"], p["lines"], p["timeline"])
        self.tlen = len(p["timeline"])
        logits: dict = {}
        self.last = {}
        pairs, order, s2 = self._pairs(p, addr, s0, logits)
        t1 = time.perf_counter()
        seqs = sample_sequences(p["next_piece"], self.playouts, self.length + 1,
                                position_seed(p, self.seed))  # fmt: skip
        rec = self._playouts(addr, s2, seqs) | {"pairs": pairs, "order": order,
                                                "n": self.playouts}  # fmt: skip
        t2 = time.perf_counter()
        leaf = np.zeros(0, np.float32)
        if len(rec["meta"]):
            level, lines, nxt, cleared, _ = (torch.as_tensor(c) for c in rec["meta"].T)
            tlen = torch.full_like(level, len(p["timeline"]))
            feats = M.candidate_features(nxt, level, lines, tlen, cleared)
            _, leaf = self._pv(rec["rows"][:, 20:40], feats, rec["dt"])
        ratings = aggregate(rec, leaf.astype(np.float32))
        t3 = time.perf_counter()
        out = {k: OUTSIDE + v for k, v in logits.items() if k not in ratings} | ratings
        st = self.stats
        for k, v in (("moves", 1), ("leaves", len(rec["meta"])), ("pairs", len(pairs)),
                     ("scored", rec["scored"]), ("shortlist_s", t1 - t0), ("search_s", t2 - t1),
                     ("rollout_gpu_s", rec["rollout_gpu_s"]), ("net_s", t3 - t2),
                     ("total_s", t3 - t0)):  # fmt: skip
            st[k] = st.get(k, 0) + v
        self.last |= {"rec": rec, "leaf": leaf, "ratings": ratings}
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
