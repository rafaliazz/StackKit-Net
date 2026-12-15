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
tiny network on the 200 afterstate cells (+ lines cleared, band), has no hand-picked features;
the driver reads either kind from the weights file's header (openspec change own-search).

Test switches: rollout="sr" (StackRabbit's pickLockPlacement), shortlist="sr" (StackRabbit's
pairs), sequences="canonical" (StackRabbit's batches): with all three the driver reproduces
hybrid_lookup (tests/test_own_search.py).

Usage: python -m stackkit_net.own_search train-rollout OUT.txt --packed DIR [...] [--kind nnue]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from stackkit_net.data.pack import DT_NAMES
from stackkit_net.engine import EngineError, binary, encode_request
from stackkit_net.hybrid import aggregate, leaf_inputs
from stackkit_net.nn import model as M
from stackkit_net.nn.search import TRANSITION

HEADER = "own-rollout linear 1"
N_DT = len(DT_NAMES)
BANDS = 3  # gravity bands: level < 19, 19-28, >= 29 (as model.candidate_features)
OUTSIDE = -1e4
STATS = ("moves", "leaves", "pairs", "scored", "search_s", "playout_s", "lookup_s",
         "shortlist_s", "net_s", "total_s", "rollout_gpu_s", "rollout_io_s", "cpp_inputs_s",
         "cpp_wait_s")  # fmt: skip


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


# --- rollout policy (B) ------------------------------------------------------------------------

NNUE_HEADER = "own-rollout nnue 1"
NNUE_IN = 200 + 5 + BANDS  # afterstate cells (row-major, row 0 = top), lines cleared, band


class NnueRollout(nn.Module):
    """Tiny NNUE-style scorer: [cells, cleared one-hot, band one-hot] -> hidden ReLU -> 1."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.l1, self.l2 = nn.Linear(NNUE_IN, hidden), nn.Linear(hidden, 1)

    def forward(self, cells, cleared, bands):
        x = torch.cat([cells.float(), nn.functional.one_hot(cleared, 5).float(),
                       nn.functional.one_hot(bands, BANDS).float()], 1)  # fmt: skip
        return self.l2(torch.relu(self.l1(x)))[:, 0]


def export_nnue(model: NnueRollout, path) -> None:
    """Header, hidden size, one line of `hidden` first-layer weights per input, b1, w2, b2."""
    w1 = model.l1.weight.detach().T.numpy()
    rows = [*w1, model.l1.bias.detach().numpy(), model.l2.weight.detach()[0].numpy(),
            model.l2.bias.detach().numpy()]  # fmt: skip
    text = "\n".join(" ".join(f"{v:.9g}" for v in np.asarray(r, np.float32)) for r in rows)
    Path(path).write_text(f"{NNUE_HEADER}\n{w1.shape[1]}\n{text}\n")


def quantize_first_layer(w1: np.ndarray, b1: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The driver's int16 first layer: weights and bias times the largest power of two QS (at
    most 4096) with every unit's worst case (|bias| + its 260 largest |weights|) times QS
    <= 32000, rounded half up. -> (w1, b1) as the driver sees them (float32), QS."""
    k = min(len(w1), 260)
    a = np.sort(np.abs(w1.astype(np.float64)), axis=0)[::-1][:k]
    worst = float((a.sum(0) + np.abs(b1.astype(np.float64))).max())
    qs = 1.0
    while qs < 4096 and qs * 2 * worst <= 32000:
        qs *= 2
    q = lambda x: (np.floor(x.astype(np.float64) * qs + 0.5) / qs).astype(np.float32)  # noqa: E731
    return q(w1), q(b1), qs


def load_nnue(path) -> dict:
    head, hidden, *rest = Path(path).read_text().splitlines()
    if head.strip() != NNUE_HEADER:
        raise ValueError(f"{path}: expected header {NNUE_HEADER!r}, got {head!r}")
    h = int(hidden)
    v = np.array([float(x) for r in rest for x in r.split()], dtype=np.float32)
    if v.size != NNUE_IN * h + 2 * h + 1:
        raise ValueError(f"{path}: expected {NNUE_IN * h + 2 * h + 1} weights, got {v.size}")
    w1, b1, qs = quantize_first_layer(v[: NNUE_IN * h].reshape(NNUE_IN, h),
                                      v[NNUE_IN * h : NNUE_IN * h + h])  # fmt: skip
    return {"w1": w1, "b1": b1, "qs": qs, "w2": v[-h - 1 : -1], "b2": v[-1]}


NNUE2_HEADER = "own-rollout nnue 2"
# v2 inputs, all sparse 0/1 (so the first layer is a sum of rows, updated incrementally):
# 200 cells, per-column height one-hot (10 x 21), per-column hole count one-hot (10 x 8, capped at
# 7), lines cleared (5), band (3), next piece of the sequence (7). Height and holes are hand-picked
# input descriptions, approved by the owner; all weights are learned.
V2_HEIGHT, V2_HOLES, V2_CLEARED, V2_BAND, V2_NEXT, NNUE2_IN = 200, 410, 490, 495, 498, 505


def column_stats(cells: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cells [n, 200] (row 0 = top) -> per-column height [n, 10] and holes [n, 10] (empty cells
    below the column's top filled cell)."""
    c = cells.reshape(-1, 20, 10).bool()
    top = torch.where(c.any(1), c.float().argmax(1), torch.full_like(c[:, 0], 20, dtype=torch.long))
    height = 20 - top
    return height, height - c.sum(1)


def nnue2_extras(cells, cleared, bands, nxt) -> torch.Tensor:
    """Indices [n, 23] of the active non-cell inputs: heights, holes, cleared, band, next."""
    height, holes = column_stats(cells)
    cols = torch.arange(10, device=cells.device)
    return torch.cat([V2_HEIGHT + cols * 21 + height, V2_HOLES + cols * 8 + holes.clamp(max=7),
                      torch.stack([V2_CLEARED + cleared, V2_BAND + bands, V2_NEXT + nxt], 1)],
                     1).long()  # fmt: skip


NNUE3_HEADER = "own-rollout nnue 3"
# v3 inputs (owner-approved board descriptions beside the cells; every weight is learned), all
# sparse 0/1: 200 cells; per column height (10 x 21) and holes (10 x 8, capped); neighbour height
# differences (9 x 17, clipped to +-8); well depth per column (10 x 9: min(neighbour heights,
# walls = 20) - height, clipped to 0..8); the 9 D-T features of the placement bucketed
# (DT_BUCKETS: width, count); lines cleared (5), band (3), next piece of the sequence (7).
V3_HEIGHT, V3_HOLES, V3_DIFF, V3_WELL, V3_DT = 200, 410, 490, 643, 733
DT_BUCKETS = ((1, 20), (1, 17), (2, 40), (2, 40), (1, 40), (1, 40), (2, 40), (1, 20), (1, 21))
V3_CLEARED = V3_DT + sum(n for _, n in DT_BUCKETS)
V3_BAND, V3_NEXT = V3_CLEARED + 5, V3_CLEARED + 8
NNUE3_IN = V3_NEXT + 7
NNUE4_HEADER = "own-rollout nnue 4"
# v4 inputs: v3's, then the tap speed: one-hot over the file's timeline lengths (e.g. 4 = "X...",
# 6 = "X....."), at NNUE3_IN + i. Read by the Python search (py_search) only, not the C++ driver.


def tap_column(tap, tlen) -> torch.Tensor:
    """[n, 1] index of the v4 input of each timeline length in `tlen` ([n] or a scalar)."""
    tap = torch.as_tensor(list(tap), device=getattr(tlen, "device", None))
    tlen = torch.as_tensor(tlen, device=tap.device).reshape(-1, 1)
    hit = tlen == tap
    if not hit.any(1).all():
        raise ValueError(f"timeline length outside the rollout's {tap.tolist()}")
    return (NNUE3_IN + hit.long().argmax(1, keepdim=True)).long()


def nnue3_extras(cells, cleared, bands, nxt, dt) -> torch.Tensor:
    """Indices [n, 51] of the active non-cell v3 inputs."""
    height, holes = column_stats(cells)
    dev = cells.device
    cols = torch.arange(10, device=dev)
    diff = (height[:, 1:] - height[:, :-1]).clamp(-8, 8) + 8
    wall = torch.full_like(height[:, :1], 20)
    hp = torch.cat([wall, height, wall], 1)
    well = (torch.minimum(hp[:, :-2], hp[:, 2:]) - height).clamp(0, 8)
    off, buckets = V3_DT, []
    for k, (w, n) in enumerate(DT_BUCKETS):
        buckets.append(off + (dt[:, k].float() / w).floor().long().clamp(0, n - 1))
        off += n
    return torch.cat([V3_HEIGHT + cols * 21 + height, V3_HOLES + cols * 8 + holes.clamp(max=7),
                      V3_DIFF + cols[:9] * 17 + diff, V3_WELL + cols * 9 + well,
                      torch.stack([*buckets, V3_CLEARED + cleared, V3_BAND + bands,
                                   V3_NEXT + nxt], 1)], 1).long()  # fmt: skip


class Nnue2Rollout(nn.Module):
    """NNUE-style rollout: sparse inputs -> wide accumulator (h1, ReLU) -> h2 (ReLU) -> 1;
    h2 = 0 drops the middle layer. version 2 (cells, heights, holes) or 3 (+ neighbour
    differences, wells, bucketed D-T features of the placement; forward needs dt)."""

    def __init__(self, h1: int = 256, h2: int = 32, version: int = 2, tap=()):
        super().__init__()
        self.h1, self.h2, self.version, self.tap = h1, h2, version, list(tap)
        if (version == 4) != bool(self.tap):
            raise ValueError("version 4 (and only 4) takes the timeline lengths `tap`")
        self.l1 = nn.Linear(NNUE2_IN if version == 2 else NNUE3_IN + len(self.tap), h1)
        self.l2 = nn.Linear(h1, h2) if h2 else None
        self.out = nn.Linear(h2 or h1, 1)

    def extras(self, cells, cleared, bands, nxt, dt=None, tlen=None):
        if self.version == 2:
            return nnue2_extras(cells, cleared, bands, nxt)
        idx = nnue3_extras(cells, cleared, bands, nxt, dt)
        return torch.cat([idx, tap_column(self.tap, tlen)], 1) if self.tap else idx

    def forward(self, cells, cleared, bands, nxt, dt=None, tlen=None):
        # cells densely, the one-hot extras as a sum of weight rows (no dense input matrix)
        w = self.l1.weight.T
        x = cells.float() @ w[:200] + self.l1.bias
        idx = self.extras(cells, cleared, bands, nxt, dt, tlen)
        x = torch.relu(x + nn.functional.embedding_bag(idx, w, mode="sum"))
        if self.l2 is not None:
            x = torch.relu(self.l2(x))
        return self.out(x)[:, 0]


def export_nnue2(model: Nnue2Rollout, path) -> None:
    """Header; "h1 h2 inputs"; W1 (one line of h1 per input); b1; W2 (one line of h1 per middle
    unit) and b2 if h2; output weights; output bias."""
    g = lambda t: t.detach().cpu().numpy()  # noqa: E731
    rows = [*g(model.l1.weight).T, g(model.l1.bias)]
    if model.l2 is not None:
        rows += [*g(model.l2.weight), g(model.l2.bias)]
    rows += [g(model.out.weight)[0], g(model.out.bias)]
    text = "\n".join(" ".join(f"{v:.9g}" for v in np.asarray(r, np.float32)) for r in rows)
    head, n_in = {2: (NNUE2_HEADER, NNUE2_IN), 3: (NNUE3_HEADER, NNUE3_IN),
                  4: (NNUE4_HEADER, NNUE3_IN + len(model.tap))}[model.version]  # fmt: skip
    tap = f" {','.join(map(str, model.tap))}" if model.tap else ""  # v4: "h1 h2 inputs tap"
    Path(path).write_text(f"{head}\n{model.h1} {model.h2} {n_in}{tap}\n{text}\n")


def load_nnue2(path) -> dict:
    """An `own-rollout nnue 2`, `nnue 3` or `nnue 4` file."""
    head, sizes, *rest = Path(path).read_text().splitlines()
    versions = {
        NNUE2_HEADER: (2, NNUE2_IN),
        NNUE3_HEADER: (3, NNUE3_IN),
        NNUE4_HEADER: (4, NNUE3_IN),
    }
    if head.strip() not in versions:
        raise ValueError(f"{path}: expected an nnue 2, 3 or 4 header, got {head!r}")
    version, want_in = versions[head.strip()]
    h1, h2, n_in, *tap = sizes.split()
    h1, h2, n_in = int(h1), int(h2), int(n_in)
    tap = [int(x) for x in tap[0].split(",")] if tap else []
    want_in += len(tap)
    if n_in != want_in:
        raise ValueError(f"{path}: {n_in} inputs, this version reads {want_in}")
    v = np.array([float(x) for r in rest for x in r.split()], dtype=np.float32)
    want = n_in * h1 + h1 + (h2 * h1 + h2 if h2 else 0) + (h2 or h1) + 1
    if v.size != want:
        raise ValueError(f"{path}: expected {want} weights, got {v.size}")
    at = 0

    def take(n, shape=None):
        nonlocal at
        out = v[at : at + n]
        at += n
        return out.reshape(shape) if shape else out

    net = {"version": version, "h1": h1, "h2": h2, "tap": tap, "w1": take(n_in * h1, (n_in, h1)),
           "b1": take(h1)}  # fmt: skip
    if h2:
        net["w2"], net["b2"] = take(h2 * h1, (h2, h1)), take(h2)
    net["wo"], net["bo"] = take(h2 or h1), take(1)[0]
    net["w1"], net["b1"], net["qs"] = quantize_first_layer(net["w1"], net["b1"])  # as the driver
    return net


def nnue2_scores(net: dict, cells, cleared, level, nxt, dt=None, tlen=None) -> np.ndarray:
    """The C++ rollout v2/v3's scores (float32); v3 needs the raw D-T features `dt`, v4 (same
    arithmetic, Python only) also the timeline length `tlen`."""
    n = len(cleared)
    t = torch.as_tensor
    cells = t(np.asarray(cells)).reshape(n, 200)
    args = (cells, t(np.asarray(cleared)).long(), t(band(np.broadcast_to(level, n))),
            t(np.broadcast_to(nxt, n).astype(np.int64)))  # fmt: skip
    if net["version"] == 2:
        idx = nnue2_extras(*args)
    else:
        idx = nnue3_extras(*args, t(np.asarray(dt, dtype=np.float32)))
        if net["tap"]:
            idx = torch.cat(
                [idx, tap_column(net["tap"], t(np.broadcast_to(tlen, n).astype(np.int64)))], 1
            )
    w1 = t(net["w1"])
    with torch.no_grad():
        h = cells.float() @ w1[:200] + nn.functional.embedding_bag(idx, w1, mode="sum")
    h = np.maximum(h.numpy() + net["b1"], 0).astype(np.float64)  # later layers in float64 (driver)
    if net["h2"]:
        h = np.maximum(h @ net["w2"].T.astype(np.float64) + net["b2"], 0)
    return h @ net["wo"].astype(np.float64) + net["bo"]


def nnue_scores(net: dict, cells, cleared, level) -> np.ndarray:
    """The C++ rollout (B)'s scores (float32): cells [n, 200] 0/1, lines cleared [n], level."""
    cells = np.asarray(cells, dtype=np.float32).reshape(len(cleared), 200)
    b = band(np.broadcast_to(level, len(cells)))
    h = cells @ net["w1"][:200] + net["w1"][200 + np.asarray(cleared)] + net["w1"][205 + b]
    return np.maximum(h + net["b1"], 0) @ net["w2"] + net["b2"]


def train_nnue(dirs, out: Path, chunks=4, epochs=3, hidden=32, batch=1024, lr=3e-3, tau=4.9,
               floor=-1000.0, val_frac=0.05) -> dict:  # fmt: skip
    """Fit rollout (B) on the teacher's listwise target (same as (A)), minibatch Adam on the CPU;
    export to `out` and write `out`.json with val metrics (and StackRabbit's depth-0 there)."""
    from stackkit_net.data.pack import _array, is_val
    from stackkit_net.nn.train import listwise_kl, policy_target

    t0 = time.monotonic()
    d = _subset(dirs, chunks)
    paths = [p for x in dirs for p in sorted(Path(x).glob("chunk-*.npz"))[:chunks]]
    bits = torch.as_tensor(np.concatenate([_array(p, "bits") for p in paths]))
    off = torch.as_tensor(np.concatenate([[0], np.cumsum(d["ncand"], dtype=np.int64)[:-1]]))
    ncand = torch.as_tensor(d["ncand"].astype(np.int64))
    level = torch.as_tensor(d["level"].astype(np.int64))
    cleared = torch.as_tensor(d["cleared"].astype(np.int64))
    rating = torch.as_tensor(d["rating"].astype(np.float32))
    d0 = torch.as_tensor(d["depth0"])
    ar = torch.arange(int(ncand.max()))
    val = torch.as_tensor(is_val(d["seed"], val_frac))
    tr_idx, va_idx = torch.nonzero(~val)[:, 0], torch.nonzero(val)[:, 0]

    def gather(p):
        mask = ar < ncand[p][:, None]
        ci = (off[p][:, None] + ar)[mask]
        cand_band = torch.as_tensor(band(level[p].repeat_interleave(ncand[p]).numpy()))
        cells = M.unpack_boards(bits[ci]).reshape(len(ci), 200)
        return mask, ci, cells, cand_band

    def spread(x, mask):
        out = torch.full(mask.shape, -torch.inf)
        out[mask] = x
        return out

    torch.manual_seed(0)
    model = NnueRollout(hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for p in tr_idx[torch.randperm(len(tr_idx))].split(batch):
            mask, ci, cells, cb = gather(p)
            s = spread(model(cells, cleared[ci], cb), mask)
            loss = listwise_kl(s, policy_target(spread(rating[ci], mask), mask, tau, floor), mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
    export_nnue(model, out)
    net = load_nnue(out)  # metrics of the exported policy
    sc, r, d0s, ms = [], [], [], []
    for p in va_idx.split(4096):
        mask, ci, cells, _ = gather(p)
        lv = level[p].repeat_interleave(ncand[p]).numpy()
        s = nnue_scores(net, cells.numpy(), cleared[ci].numpy(), lv)
        sc.append(spread(torch.as_tensor(s), mask))
        r.append(spread(rating[ci], mask))
        d0s.append(spread(d0[ci], mask))
        ms.append(mask)
    width = int(ncand.max())

    def cat(xs, fill):
        return torch.cat([nn.functional.pad(x, (0, width - x.shape[1]), value=fill) for x in xs])

    sc, r, d0s, ms = cat(sc, -torch.inf), cat(r, -torch.inf), cat(d0s, -torch.inf), cat(ms, False)
    res = {"weights": str(out), "kind": "nnue", "hidden": hidden, "chunks_per_dir": chunks,
           "dirs": [str(x) for x in dirs], "epochs": epochs, "lr": lr, "tau": tau,
           "val": {"positions": len(va_idx), **_metrics(sc.numpy(), r.numpy(), ms.numpy(), tau,
                                                         floor)}}  # fmt: skip
    has = ~torch.isnan(d0s).any(1).numpy()
    if has.any():
        a, b, m = sc.numpy()[has], r.numpy()[has], ms.numpy()[has]
        res["val"]["positions_with_depth0"] = int(has.sum())
        res["val"]["nnue_on_those"] = _metrics(a, b, m, tau, floor)
        res["val"]["stackrabbit_depth0_on_those"] = _metrics(d0s.numpy()[has], b, m, tau, floor)
    res["seconds"] = round(time.monotonic() - t0, 1)
    Path(str(out) + ".json").write_text(json.dumps(res, indent=1) + "\n")
    return res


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
            d0.append(
                z["depth0"].astype(np.float32)
                if "depth0" in z.files
                else np.full(n, np.nan, np.float32)
            )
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
    """A long-lived own_search process (weights file or None). Not thread-safe.

    With rollout "gpu" or "gpucheck" in the request, the driver stops at every playout step with
    all candidates of all live playouts (own_search.cpp, chooseGpu); `scorer(bits, idx, counts,
    here)` returns one choice per live playout (`here`: the driver's own scores, gpucheck only).
    With PAIRS "policy", the driver lists the legal first placements and then the legal second
    placements of the chosen ones (own_search.cpp, policyPairs); `shortlister(kind, block)` answers
    with indices (kind 2: firsts to expand; kind 3: pairs as (expanded index, second index)), so
    legality is decided by the driver alone. Pipes are binary; `timing` accumulates the seconds
    spent in the scorer and in the transfer."""

    def __init__(self, weights=None, scorer=None, shortlister=None):
        args = [str(binary("own_search"))] + ([str(weights)] if weights else [])
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.scorer, self.shortlister = scorer, shortlister
        self.timing = {"score_s": 0.0, "transfer_s": 0.0, "steps": 0, "candidates": 0}

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()

    TIMEOUT_S = 120.0  # no bytes for this long: the driver is killed and the call fails (loudly)
    BLOCK_END = 0x4B434F42  # own_search.cpp: every binary block ends with this int32

    def _read(self, n: int) -> bytes:
        """Exactly n bytes from the driver; a stall of TIMEOUT_S kills it (EngineError)."""
        stalled = []

        def stall():
            stalled.append(True)
            self.proc.kill()

        timer = threading.Timer(self.TIMEOUT_S, stall)
        timer.start()
        try:
            b = self.proc.stdout.read(n)
        finally:
            timer.cancel()
        if stalled:
            raise EngineError(f"own_search stalled: no output for {self.TIMEOUT_S:.0f} s (killed)")
        if len(b) != n:
            raise EngineError("own_search exited during a binary exchange")
        return b

    def _readline(self) -> bytes:
        stalled = []
        timer = threading.Timer(self.TIMEOUT_S, lambda: (stalled.append(True), self.proc.kill()))
        timer.start()
        try:
            line = self.proc.stdout.readline()
        finally:
            timer.cancel()
        if stalled:
            raise EngineError(f"own_search stalled: no output for {self.TIMEOUT_S:.0f} s (killed)")
        return line

    def _end(self) -> None:
        end = int(np.frombuffer(self._read(4), dtype=np.int32)[0])
        if end != self.BLOCK_END:
            raise EngineError(f"own_search: binary stream out of step (block end {end:#x})")

    def _placements(self, n: int) -> dict:
        """A policy block of n placements: keys "rot|x|y", packed cells, cleared, raw D-T."""
        keys = np.frombuffer(self._read(3 * n), dtype=np.int8).reshape(n, 3)
        return {"keys": [f"{r}|{x}|{y}" for r, x, y in keys.tolist()],
                "bits": np.frombuffer(self._read(25 * n), dtype=np.uint8).reshape(n, 25),
                "cleared": np.frombuffer(self._read(n), dtype=np.uint8),
                "dt": np.frombuffer(self._read(36 * n), np.float32).reshape(n, 9)}  # fmt: skip

    def _block(self, kind: int, k: int, n: int) -> dict:
        if kind == 2:  # the first placements
            return self._placements(k)
        counts, levels, lines = (np.frombuffer(self._read(4 * k), dtype=np.int32) for _ in range(3))
        return {"counts": counts, "level": levels, "lines": lines} | self._placements(n)

    def _steps(self, check: bool) -> None:
        t = self.timing
        while True:
            t0 = time.perf_counter()
            kind, live, n = np.frombuffer(self._read(12), dtype=np.int32)
            if kind == -1:  # the request failed: a JSON error message of `live` bytes follows
                t["transfer_s"] += time.perf_counter() - t0
                raise EngineError(f"own_search: {json.loads(self._read(int(live)))['error']}")
            if kind == 0:
                t["transfer_s"] += time.perf_counter() - t0
                return
            if kind in (2, 3) and live >= 0 and n >= 0:  # policy shortlist: answer with indices
                block = self._block(int(kind), int(live), int(n))
                self._end()
                ans = np.asarray(self.shortlister(int(kind), block), dtype=np.int16).ravel()
                self.proc.stdin.write(np.int32(len(ans)).tobytes() + ans.tobytes())
                self.proc.stdin.flush()
                continue
            if kind != 1 or live < 0 or n < 0:
                raise EngineError(f"own_search: bad step header {(kind, live, n)}")
            counts = np.frombuffer(self._read(4 * live), dtype=np.int32)
            bits = np.frombuffer(self._read(25 * n), dtype=np.uint8).reshape(n, 25)
            idx = np.frombuffer(self._read(2 * V3_EXTRAS * n), dtype=np.int16).reshape(n, V3_EXTRAS)
            here = np.frombuffer(self._read(8 * n), dtype=np.float64) if check else None
            self._end()
            t1 = time.perf_counter()
            choice = np.asarray(self.scorer(bits, idx, counts, here), dtype=np.int16)
            t2 = time.perf_counter()
            self.proc.stdin.write(np.int32(live).tobytes() + choice.tobytes())
            self.proc.stdin.flush()
            t["transfer_s"] += (t1 - t0) + (time.perf_counter() - t2)
            t["score_s"] += t2 - t1
            t["steps"] += 1
            t["candidates"] += int(n)

    def __call__(self, line: str) -> dict:
        self.proc.stdin.write(line.encode() + b"\n")
        self.proc.stdin.flush()
        pairs, mode = line.split("|")[-4:-2]
        if mode in ("gpu", "gpucheck") or pairs == "policy":
            self._steps(mode == "gpucheck")
        r = json.loads(self._readline() or b'{"error":"own_search exited"}')
        if "error" in r:
            raise EngineError(f"own_search: {r['error']}")
        return r


V3_EXTRAS = (
    51  # own_search.cpp v3Inputs: 39 column descriptions, 9 D-T buckets, cleared, band, next
)


class GpuRollout:
    """A v3 rollout network (`own-rollout nnue 3` file) scoring a lockstep step on a device.

    The first layer is exactly the driver's: its int16-quantized weights, so every sum is an
    integer over the power-of-two scale (on CUDA the cell part runs as two exact int8 matmuls,
    weight = 256 a + b). The middle and output layers run in float32 (`precision="fp32"`, fast;
    the driver uses float64, so scores differ by float rounding only, about 1e-6) or float64
    (`"fp64"`: the driver's numbers up to the last bits; the parity tests use it). Ties go to the
    first candidate (torch.argmax), as in the driver. `lock` serializes threads."""

    def __init__(self, path, device: str = "cuda", lock=None, precision: str = "fp32"):
        net = load_nnue2(path)
        if net["version"] != 3:
            raise ValueError(f"{path}: the GPU rollout reads nnue 3 files")
        torch.backends.cuda.matmul.allow_tf32 = False  # sums must not drop mantissa bits
        d = torch.device(device)
        ft = torch.float64 if precision == "fp64" else torch.float32
        f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=d)  # noqa: E731
        fx = lambda a: torch.as_tensor(np.asarray(a), dtype=ft, device=d)  # noqa: E731
        self.device, self.h2, self.lock, self.ft = (
            d,
            net["h2"],
            lock or contextlib.nullcontext(),
            ft,
        )
        self.qs = net["qs"]
        self.w1, self.b1 = f32(net["w1"]), f32(net["b1"])
        self.w2 = fx(net["w2"]) if self.h2 else None
        self.b2 = fx(net["b2"]) if self.h2 else None
        self.wo, self.bo = fx(net["wo"]), float(net["bo"])
        self.shifts = torch.arange(7, -1, -1, device=d, dtype=torch.uint8)
        self.int8 = d.type == "cuda"
        if self.int8:  # cell weights k = 256 a + b, both int8 (|k| <= 32000 by the quantization)
            k = torch.as_tensor(np.round(net["w1"][:200] * self.qs).astype(np.int64), device=d)
            a = torch.div(k + 128, 256, rounding_mode="floor")
            self.wa, self.wb = a.to(torch.int8), (k - 256 * a).to(torch.int8)
        self.max_diff = 0.0  # gpucheck: largest |GPU - driver| score difference seen
        self.flips = 0  # gpucheck: near-tie choices that differ from the driver's

    CHUNK = 65536  # candidates per GPU pass: bounds device memory (a 4 GB card spills to host RAM)

    @torch.inference_mode()
    def scores(self, bits: np.ndarray, idx: np.ndarray) -> torch.Tensor:
        return torch.cat([self._scores(bits[i : i + self.CHUNK], idx[i : i + self.CHUNK])
                          for i in range(0, len(bits), self.CHUNK)])  # fmt: skip

    def _scores(self, bits: np.ndarray, idx: np.ndarray) -> torch.Tensor:
        n = len(bits)
        b = torch.from_numpy(np.array(bits)).to(self.device)
        cells = ((b[:, :, None] >> self.shifts) & 1).reshape(n, 200)
        if self.int8 and n > 16:  # torch._int_mm needs more than 16 rows
            c8 = cells.to(torch.int8)
            hc = (256 * torch._int_mm(c8, self.wa) + torch._int_mm(c8, self.wb)).float() / self.qs
        else:
            hc = cells.float() @ self.w1[:200]
        i = torch.from_numpy(np.array(idx)).to(self.device).long()
        h = hc + nn.functional.embedding_bag(i, self.w1, mode="sum") + self.b1
        x = torch.relu(h).to(self.ft)
        if self.h2:
            x = torch.relu(x @ self.w2.T + self.b2)
        return (x @ self.wo + self.bo).double()

    @torch.inference_mode()
    def __call__(self, bits, idx, counts, here=None) -> np.ndarray:
        with self.lock:
            s = self.scores(bits, idx)
            c = torch.from_numpy(counts.astype(np.int64)).to(self.device)
            ar = torch.arange(int(c.max()), device=self.device)
            mask = ar < c[:, None]
            pos = (torch.cumsum(c, 0) - c)[:, None] + ar
            padded = torch.full(mask.shape, -torch.inf, dtype=s.dtype, device=self.device)
            padded[mask] = s[pos[mask]]
            choice = padded.argmax(1).cpu().numpy()
        if here is not None:
            sc = s.cpu().numpy()
            self.max_diff = max(self.max_diff, float(np.abs(sc - here).max()))
            pc = np.full(mask.shape, -np.inf)
            pc[mask.cpu().numpy()] = here[pos[mask].cpu().numpy()]
            best, rows = pc.max(1), np.arange(len(pc))
            differ = pc.argmax(1) != choice
            self.flips += int(differ.sum())  # only near-ties may differ (float rounding)
            if (best - pc[rows, choice] > 1e-4 * np.maximum(1, np.abs(best)))[differ].any():
                raise AssertionError("GPU and driver choose differently beyond float rounding")
        return choice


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

    rollout: a weights file (played in C++), "gpu:FILE" (an nnue 3 file scored on `device` in
    lockstep, one batched call per playout step), or "sr" (test switch). shortlist: "policy" or "sr"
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
        self.gpu_rollout = str(rollout).startswith("gpu:")
        if self.gpu_rollout:  # lockstep: every playout step scored in one batched call
            self.driver = Driver(None, GpuRollout(str(rollout)[4:], self.device, self.lock))
        else:
            self.driver = Driver(None if self.sr_rollout else rollout)
        self.playouts, self.length, self.breadth = playouts, length, breadth
        self.firsts, self.cap, self.seed = firsts, cap, seed
        self.shortlist, self.sequences = shortlist, sequences
        self.stats = dict.fromkeys(STATS, 0)
        self.last: dict = {}

    def close(self) -> None:
        self.driver.close()

    @torch.inference_mode()
    def _logits(self, boards, feats_list, dt) -> list[np.ndarray]:
        """Policy logits of one board batch under several feature sets (trunk runs once)."""
        with self.lock:
            dev = next(self.net.parameters()).device
            pooled = self.net.pooled(boards.to(dev), M.tlen_of(feats_list[0]))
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

    def _shortlist(self, kind: int, b: dict, p: dict, memo: dict):
        """The policy shortlist's answers to the driver (Driver.shortlister). Kind 2: score every
        first placement (next piece known), keep the `firsts` best; kind 3: score every second
        placement of the kept ones, its logits averaged over the unknown following piece (NES
        transition table), and pick pairs by log pi(first) + log pi(second | first), at most `cap`
        per first, `breadth` in all. The driver listed the placements and their states."""
        n = len(b["keys"])
        if n == 0:
            return []
        boards = M.unpack_boards(torch.as_tensor(np.array(b["bits"])))
        dt = torch.as_tensor(np.array(b["dt"]))
        cleared = torch.as_tensor(b["cleared"].astype(np.int64))
        tlen = torch.full((n,), len(p["timeline"]), dtype=torch.long)
        if kind == 2:
            full = lambda v: torch.full((n,), v, dtype=torch.long)  # noqa: E731
            feats = M.candidate_features(full(p["next_piece"]), full(p["level"]), full(p["lines"]),
                                         tlen, cleared)  # fmt: skip
            (logit,) = self._logits(boards, [feats], dt)
            memo["logits"] = dict(zip(b["keys"], map(float, logit), strict=True))
            memo["lp1"] = torch.as_tensor(logit).log_softmax(0).numpy()
            memo["keep"] = np.argsort(-memo["lp1"], kind="stable")[: self.firsts]
            return memo["keep"]
        counts = b["counts"].astype(np.int64)
        level = torch.as_tensor(np.repeat(b["level"], counts).astype(np.int64))
        lines = torch.as_tensor(np.repeat(b["lines"], counts).astype(np.int64))
        feats = [M.candidate_features(torch.full((n,), q, dtype=torch.long), level, lines, tlen,
                                      cleared) for q in range(7)]  # fmt: skip
        expected = TRANSITION[p["next_piece"]] @ np.stack(self._logits(boards, feats, dt))
        joint, at = [], 0
        for j, c in enumerate(counts):
            if c:
                lp2 = torch.as_tensor(expected[at : at + c]).log_softmax(0).numpy()
                l1 = memo["lp1"][memo["keep"][j]]
                joint += [(float(l1 + v), j, i) for i, v in enumerate(lp2)]
            at += c
        chosen = select_pairs(joint, self.breadth, self.cap)
        memo["chosen"] = chosen
        return [(j, i) for _, j, i in chosen]

    def request(self, p: dict, pairs: str) -> str:
        if self.sequences == "canonical":
            seqs = "canonical"
        else:
            s = sample_sequences(p["next_piece"], self.playouts, self.length + 1,
                                 position_seed(p, self.seed))  # fmt: skip
            seqs = "".join(map(str, s.ravel().tolist()))
        base = encode_request(p["board"], p["level"], p["lines"], p["cur_piece"], p["next_piece"],
                              p["timeline"], self.playouts, self.length, self.breadth)  # fmt: skip
        mode = "sr" if self.sr_rollout else "gpu" if self.gpu_rollout else "w"
        return base + f"{pairs}|{mode}|{seqs}|"

    def score(self, p: dict) -> dict[str, float]:
        t0 = time.perf_counter()
        memo: dict = {"logits": {}}
        pairs = "sr" if self.shortlist == "sr" else "policy"
        self.driver.shortlister = lambda kind, b: self._shortlist(kind, b, p, memo)
        t1 = time.perf_counter()
        g0, io0 = self.driver.timing["score_s"], self.driver.timing["transfer_s"]
        rec = self.driver(self.request(p, pairs))
        t2 = time.perf_counter()
        logits = memo["logits"]
        gpu_s, io_s = self.driver.timing["score_s"] - g0, self.driver.timing["transfer_s"] - io0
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
                     ("lookup_s", t2 - t1), ("net_s", t3 - t2), ("total_s", t3 - t0),
                     ("rollout_gpu_s", gpu_s), ("rollout_io_s", io_s),
                     ("cpp_inputs_s", rec.get("inputs_ms", 0) / 1000),
                     ("cpp_wait_s", rec.get("gpu_wait_ms", 0) / 1000)):  # fmt: skip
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
    t = sub.add_parser("train-rollout", help="fit rollout (A) or (B) and export it")
    t.add_argument("out", type=Path)
    t.add_argument("--packed", type=Path, action="append", required=True)
    t.add_argument("--kind", choices=("linear", "nnue"), default="linear")
    t.add_argument("--chunks", type=int, default=4, help="first N chunks of each packed dir")
    t.add_argument("--steps", type=int, default=400, help="linear: full-batch Adam steps")
    t.add_argument("--epochs", type=int, default=3, help="nnue: minibatch epochs")
    t.add_argument("--hidden", type=int, default=32, help="nnue: hidden units")
    t.add_argument("--lr", type=float, help="default 0.05 (linear), 3e-3 (nnue)")
    t.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    if a.kind == "nnue":
        res = train_nnue(a.packed, a.out, a.chunks, a.epochs, a.hidden, lr=a.lr or 3e-3)
    else:
        res = train_rollout(a.packed, a.out, a.chunks, a.steps, a.lr or 0.05)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
