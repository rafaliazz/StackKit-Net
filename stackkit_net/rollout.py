"""Training and validation of the own search's rollout policies at full data scale.

- `distill`: the big network's policy logits for every candidate of the packed teacher data,
  cached per chunk (float16 .npy, resumable), so a tiny rollout can imitate the network.
- `train`: a rollout (B) net streamed over all chunks (bounded memory: one chunk at a time) on
  target = alpha * softmax(net logits / temp) + (1 - alpha) * softmax(rating / tau); chunks with
  ratings but no network logits (--ens dirs listed first, then e.g. self-play) use alpha = 0.
- `table`: one validation table (top-1 vs the teacher, regret, blunders >= 15, KL) for several
  rollout files and StackRabbit's depth-0 fast eval, on the same positions: every validation
  position (pack.is_val, by game seed) of the given packed dirs.

Usage:
  python -m stackkit_net.rollout distill CKPT CACHE --packed DIR [...] [--device cuda]
  python -m stackkit_net.rollout train OUT.txt --cache CACHE --packed DIR [...] [--hidden 64]
  python -m stackkit_net.rollout table OUT.json --cache CACHE --packed DIR [...] --rollout NAME=FILE
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from stackkit_net.data.pack import is_val
from stackkit_net.nn import model as M
from stackkit_net.nn.train import listwise_kl, policy_target
from stackkit_net.own_search import (
    Nnue2Rollout,
    NnueRollout,
    export_nnue,
    export_nnue2,
    load_nnue,
    load_nnue2,
    load_rollout,
    nnue2_scores,
    nnue_scores,
    rollout_scores,
)

BLUNDER = 15.0  # as bench.oracle
REGRET_CAP = 100.0
POS = ("seed", "level", "lines", "next", "tlen", "ncand")
CAND = ("bits", "cleared", "rating", "dt")


def chunk_paths(dirs) -> list[Path]:
    return [p for d in dirs for p in sorted(Path(d).glob("chunk-*.npz"))]


class EnsTargets:
    """Per-candidate policy log-probabilities of a network ensemble over the packed dirs, in
    pack.load() order (data/packed/ens-targets/*.npz: the 3-member 64-channel ensemble that the
    distilled net was trained to imitate), served per chunk. No GPU needed."""

    def __init__(self, path, dirs, fallback: Path | None = None):
        """Dirs beyond the file's own (e.g. rollout DAgger chunks) take logits from the
        `distill` cache dir `fallback`; without one they have none (get -> None: their ratings,
        e.g. the own search's from self-play, are the target)."""
        z = np.load(path)
        own = [Path(x).name for x in z["dirs"]]
        if [Path(x).name for x in dirs][: len(own)] != own:
            raise ValueError(f"{path} covers {own}: list those --packed dirs first, in order")
        self.fallback = fallback
        dirs = list(dirs)[: len(own)]
        # float16 copy beside the file, memory-mapped (no private copy per training process)
        f16 = Path(path).with_name(Path(path).stem + ".logp-f16.npy")
        if not f16.exists():
            np.save(f16.with_suffix(".tmp.npy"), z["logp"].astype(np.float16))
            f16.with_suffix(".tmp.npy").replace(f16)
        self.logp = np.load(f16, mmap_mode="r")
        self.at, n = {}, 0
        for p in chunk_paths(dirs):
            with np.load(p) as c:
                k = int(c["ncand"].sum())
            self.at[str(p)] = (n, n + k)
            n += k
        if n != len(self.logp):
            raise ValueError(f"{path}: {len(self.logp)} candidates, packed dirs have {n}")

    def get(self, chunk: Path) -> np.ndarray:
        if str(chunk) not in self.at:
            return None if self.fallback is None else np.load(cache_path(self.fallback, chunk))
        a, b = self.at[str(chunk)]
        return self.logp[a:b]


def value_path(cache: Path, chunk: Path) -> Path:
    """The network's value (rating scale) of every candidate of a chunk, beside its logits."""
    return Path(cache) / f"{chunk.parent.name}__{chunk.stem}.value.npy"


def cache_path(cache: Path, chunk: Path) -> Path:
    return Path(cache) / f"{chunk.parent.name}__{chunk.stem}.npy"


def load_chunk(path: Path, cache: Path | None = None) -> dict:
    with np.load(path) as z:
        d = {k: z[k] for k in (*POS, *CAND)}
        n = len(d["rating"])
        d["depth0"] = (
            z["depth0"].astype(np.float32)
            if "depth0" in z.files
            else np.full(n, np.nan, np.float32)
        )
    if isinstance(cache, EnsTargets):
        d["logits"] = cache.get(path)
    elif cache is not None:
        d["logits"] = np.load(cache_path(cache, path))
    d["value_rated"] = False
    vdir = cache.fallback if isinstance(cache, EnsTargets) else cache
    if vdir is not None and np.isnan(d["rating"]).all():  # DAgger chunk: the net's values
        vp = value_path(vdir, path)
        if vp.exists():
            d["rating"], d["value_rated"] = np.load(vp), True
    d["off"] = np.concatenate([[0], np.cumsum(d["ncand"], dtype=np.int64)[:-1]])
    return d


def candidate_inputs(d: dict, ci: np.ndarray, pi: np.ndarray, device):
    """The big network's inputs for candidates ci of positions pi (nn.train.Data.batch)."""

    def t(a):
        return torch.as_tensor(a.astype(np.int64)).to(device)

    feats = M.candidate_features(t(d["next"][pi]), t(d["level"][pi]), t(d["lines"][pi]),
                                 t(d["tlen"][pi]), t(d["cleared"][ci]))  # fmt: skip
    boards = M.unpack_boards(torch.as_tensor(d["bits"][ci]).to(device))
    return boards, feats, torch.as_tensor(d["dt"][ci].astype(np.float32)).to(device)


@torch.inference_mode()
def distill(ckpt, dirs, cache: Path, device: str, batch: int = 4096) -> None:
    """Policy logits and values (float16) of the network for every candidate, one .npy each
    per chunk (the values serve as teacher-free ratings of DAgger chunks: regret targets)."""
    if str(device).startswith("cuda"):  # an out-of-memory error, not a spill into host RAM
        torch.cuda.set_per_process_memory_fraction(0.9)
    net = M.load(ckpt, device)
    if net.config.get("depth0"):
        raise ValueError("needs a net without the depth-0 input")
    Path(cache).mkdir(parents=True, exist_ok=True)
    for p in chunk_paths(dirs):
        out = cache_path(cache, p)
        if out.exists():
            continue
        d = load_chunk(p)
        pi = np.repeat(np.arange(len(d["ncand"])), d["ncand"])
        logits, values = [], []
        for i in range(0, len(pi), batch):
            ci = np.arange(i, min(i + batch, len(pi)))
            lo, vo, _ = net(*candidate_inputs(d, ci, pi[ci], device))
            logits.append(lo.float().cpu().numpy().astype(np.float16))
            values.append(net.expected_value(vo).float().cpu().numpy().astype(np.float16))
        vp = value_path(cache, p)
        np.save(vp.with_suffix(".tmp.npy"), np.concatenate(values))
        vp.with_suffix(".tmp.npy").replace(vp)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, np.concatenate(logits))
        tmp.replace(out)
        print(f"{time.strftime('%T')} {out.name}: {len(pi)} candidates", flush=True)


def padded_index(ncand: torch.Tensor, off: torch.Tensor, cmax: int):
    ar = torch.arange(cmax, device=ncand.device)
    mask = ar < ncand[:, None]
    return mask, (off[:, None] + ar)[mask]


def spread(x, mask, fill=-torch.inf):
    out = torch.full(mask.shape, fill, device=x.device, dtype=torch.float32)
    out[mask] = x.float()
    return out


def target(rating, logits, mask, alpha, temp, tau, floor=-1000.0):
    """alpha * softmax(net logits / temp) + (1 - alpha) * softmax(rating / tau), per position."""
    t = policy_target(rating, mask, tau, floor) if alpha < 1 else 0
    if alpha > 0:
        t = alpha * (logits / temp).masked_fill(~mask, -torch.inf).softmax(1) + (1 - alpha) * t
    return t


def model_scores(model, cells, cleared, bands, batch=1 << 16):
    return torch.cat([model(cells[i : i + batch], cleared[i : i + batch], bands[i : i + batch])
                      for i in range(0, len(cells), batch)])  # fmt: skip


def expected_regret(s, rating, mask, cap=REGRET_CAP):
    """Mean over positions of sum_i softmax(s)_i * regret_i, regret = teacher's best rating minus
    the candidate's (capped: a death costs no more than a bad blunder). The rollout's problem is
    costly misses, which the KL weighs only through the target's tail."""
    p = s.masked_fill(~mask, -torch.inf).softmax(1)
    best = rating.masked_fill(~mask, -torch.inf).max(1, keepdim=True).values
    regret = (best - rating).clamp(max=cap).masked_fill(~mask, 0)
    return (p * regret).sum(1).mean()


def train(model, dirs, cache: Path, epochs=4, alpha=1.0, temp=1.0, tau=4.9, lr=3e-3, batch=1024,
          device="cpu", val_frac=0.05, log=print, regret_w=0.0) -> None:  # fmt: skip
    """Stream all chunks per epoch (shuffled order), minibatches of positions within a chunk,
    validation positions left out; cosine learning-rate decay over all steps. Loss: listwise KL
    to `target`, plus regret_w * expected_regret where the chunk has teacher ratings."""
    paths = chunk_paths(dirs)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    est = epochs * sum(int(np.load(p)["ncand"].size) for p in paths) // batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(est, 1))
    rng = np.random.default_rng(0)
    t0 = time.monotonic()
    for ep in range(epochs):
        total, steps = 0.0, 0
        for p in rng.permutation(np.array(paths, dtype=object)):
            d = load_chunk(p, cache)
            keep = np.nonzero(~is_val(d["seed"], val_frac))[0]
            # DAgger chunks: no teacher ratings; the net's policy is their target, and the net's
            # values (if cached) give their regret term
            teacher = not d["value_rated"] and not np.isnan(d["rating"]).any()
            rated = teacher or d["value_rated"]
            a_chunk = alpha if teacher else 1.0
            if d["logits"] is None:  # no network target: the chunk's own ratings (alpha 0)
                d["logits"], a_chunk = np.zeros_like(d["rating"]), 0.0
            if not rated:
                d["rating"] = np.zeros_like(d["rating"])  # unused, but NaN must not reach the GPU
            use = (
                "bits",
                "cleared",
                "rating",
                "logits",
                "ncand",
                "off",
                "level",
                "next",
                "dt",
                "tlen",
            )
            g = {k: torch.as_tensor(np.ascontiguousarray(d[k])).to(device) for k in use}
            g["cleared"], g["ncand"] = g["cleared"].long(), g["ncand"].long()
            cmax = int(g["ncand"].max())
            for b in torch.as_tensor(rng.permutation(keep), device=device).split(batch):
                mask, ci = padded_index(g["ncand"][b], g["off"][b], cmax)
                cells = M.unpack_boards(g["bits"][ci]).reshape(len(ci), 200)
                bands = band_t(g["level"][b].long().repeat_interleave(g["ncand"][b]))
                args = (cells, g["cleared"][ci], bands)
                if isinstance(model, Nnue2Rollout):
                    args += (
                        g["next"][b].long().repeat_interleave(g["ncand"][b]),
                        g["dt"][ci],
                        g["tlen"][b].long().repeat_interleave(g["ncand"][b]),
                    )
                s = spread(model(*args), mask)
                tg = target(spread(g["rating"][ci], mask), spread(g["logits"][ci], mask), mask,
                            a_chunk, temp, tau)  # fmt: skip
                loss = listwise_kl(s, tg, mask)
                if regret_w and rated:
                    loss = loss + regret_w * expected_regret(s, spread(g["rating"][ci], mask), mask)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if sched.last_epoch < est:
                    sched.step()
                total, steps = total + loss.item(), steps + 1
        log(f"epoch {ep + 1}/{epochs}: train loss {total / max(steps, 1):.4f}, "
            f"{(time.monotonic() - t0) / 60:.1f} min")  # fmt: skip


def data_tap(dirs) -> list[int]:
    """The timeline lengths in the packed dirs."""
    return sorted(set().union(*(np.unique(np.load(p)["tlen"]).tolist() for p in chunk_paths(dirs))))


def band_t(level: torch.Tensor) -> torch.Tensor:
    return (level >= 19).long() + (level >= 29).long()


def val_set(dirs, cache: Path | None, val_frac=0.05) -> dict:
    """Every validation position of the dirs: candidate arrays concatenated (one chunk at a
    time, so memory is the validation share only)."""
    parts = []
    for p in chunk_paths(dirs):
        d = load_chunk(p, cache)
        sel = is_val(d["seed"], val_frac)
        cm = np.repeat(sel, d["ncand"])
        part = {k: d[k][cm] for k in (*CAND, "depth0") + (("logits",) if cache else ())}
        part["ncand"], part["level_c"] = d["ncand"][sel], np.repeat(d["level"], d["ncand"])[cm]
        part["next_c"] = np.repeat(d["next"], d["ncand"])[cm]
        part["tlen_c"] = np.repeat(d["tlen"], d["ncand"])[cm]
        parts.append(part)
    vs = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    vs["off"] = np.concatenate([[0], np.cumsum(vs["ncand"], dtype=np.int64)[:-1]])
    return vs


def metrics(scores: np.ndarray, vs: dict, tau=4.9, floor=-1000.0) -> dict:
    """Top-1 agreement with the teacher's best, mean regret, blunder rate (regret >= 15) and
    listwise KL to softmax(rating / tau), over the positions whose scores are all finite."""
    nc, off = torch.as_tensor(vs["ncand"].astype(np.int64)), torch.as_tensor(vs["off"])
    mask, ci = padded_index(nc, off, int(nc.max()))
    s = spread(torch.as_tensor(scores)[ci], mask)
    r = spread(torch.as_tensor(vs["rating"].astype(np.float32))[ci], mask)
    ok = ~torch.isnan(s).any(1)
    s, r, mask = s[ok], r[ok], mask[ok]
    best = r.max(1).values
    got = r.gather(1, s.argmax(1, keepdim=True))[:, 0]
    regret = best - got
    return {"positions": int(ok.sum()), "top1": (regret == 0).float().mean().item(),
            "regret": regret.mean().item(), "blunder": (regret >= BLUNDER).float().mean().item(),
            "kl": listwise_kl(s, policy_target(r, mask, tau, floor), mask).item()}  # fmt: skip


def cells_of(vs: dict) -> np.ndarray:
    return np.unpackbits(vs["bits"], axis=1)


def file_scores(path, vs: dict) -> np.ndarray:
    """Scores of a rollout weights file (any kind the driver reads) on the validation set."""
    head = Path(path).read_text().split("\n", 1)[0].strip()
    cl = vs["cleared"].astype(np.int64)
    if head == "own-rollout linear 1":
        return rollout_scores(load_rollout(path), vs["dt"], cl, vs["level_c"])
    if head == "own-rollout nnue 1":
        net = load_nnue(path)
        return np.concatenate([nnue_scores(net, cells_of({"bits": vs["bits"][i : i + 30_000]}),
                                           cl[i : i + 30_000], vs["level_c"][i : i + 30_000])
                               for i in range(0, len(cl), 30_000)])  # fmt: skip
    if head in ("own-rollout nnue 2", "own-rollout nnue 3", "own-rollout nnue 4"):
        net, k = load_nnue2(path), 20_000
        return np.concatenate([nnue2_scores(net, cells_of({"bits": vs["bits"][i : i + k]}),
                                            cl[i : i + k], vs["level_c"][i : i + k],
                                            vs["next_c"][i : i + k], vs["dt"][i : i + k],
                                            vs["tlen_c"][i : i + k])
                               for i in range(0, len(cl), k)])  # fmt: skip
    raise ValueError(f"{path}: unknown rollout kind {head!r}")


def table(vs: dict, files: dict, out: Path | None = None) -> dict:
    """Metrics per rollout file on all validation positions, and on the positions that carry
    StackRabbit's depth-0 rating (StackRabbit's row uses only those)."""
    has = ~np.isnan(np.maximum.reduceat(vs["depth0"], vs["off"]))
    cm = np.repeat(has, vs["ncand"])
    sub = {"rating": vs["rating"][cm], "ncand": vs["ncand"][has]}
    sub["off"] = np.concatenate([[0], np.cumsum(sub["ncand"], dtype=np.int64)[:-1]])
    res = {}
    for name, f in files.items():
        sc = file_scores(f, vs)
        res[name] = metrics(sc, vs) | {"file": str(f), "on_depth0_positions": metrics(sc[cm], sub)}
    res["stackrabbit_depth0"] = {"on_depth0_positions": metrics(vs["depth0"][cm], sub)}
    if "logits" in vs:  # the big network's own policy, the distillation target
        lo = vs["logits"].astype(np.float32)
        res["big_net_policy"] = metrics(lo, vs) | {"on_depth0_positions": metrics(lo[cm], sub)}
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return res


def dagger_collect(out: Path, rollout, records_dir: Path, roots: int, every: int = 4,
                   playouts: int = 8, length: int = 6, seed: int = 0, skip: int = 0,
                   chunk: int = 20000) -> dict:  # fmt: skip
    """DAgger for the rollout: states the rollout itself visits inside own-search playouts.

    Roots: train-split positions (pack.is_val false, never a benchmark position) of a teacher
    dataset's labelled records, so the validation split stays clean. For each root the driver
    plays StackRabbit's 12-pair shortlist (only where the playouts start; no network needed) with
    `rollout` on sampled sequences and logs the states of the first 8 playouts per pair; every
    `every`-th state is kept. Each kept state becomes a packed position (pack.py format, rating
    NaN: labels come from the big network's policy, `distill`), `chunk` positions per file.
    `skip` passes over the first eligible roots (another round, other roots)."""
    from stackkit_net.data.generate import read_records
    from stackkit_net.data.pack import benchmark_keys, candidates, position_key
    from stackkit_net.engine import Afterstates, encode_request
    from stackkit_net.own_search import Driver, board_string, position_seed, sample_sequences

    banned, kept, seen, files, total = benchmark_keys(), 0, 0, 0, [0, 0]
    keys = ("seed", "move", "level", "lines", "cur", "next", "tlen", "ncand")
    pos = {k: [] for k in keys}
    cand = {"bits": [], "cleared": [], "dt": []}
    Path(out).mkdir(parents=True, exist_ok=True)
    types = dict(seed=np.int64, move=np.int32, level=np.uint8, lines=np.int16, cur=np.int8,
                 next=np.int8, tlen=np.int8, ncand=np.uint8)  # fmt: skip

    def flush():
        nonlocal files
        if not pos["ncand"]:
            return
        arrays = {k: np.array(v, dtype=types[k]) for k, v in pos.items()}
        arrays |= {k: np.concatenate(v) for k, v in cand.items()}
        arrays["dt"] = arrays["dt"].astype(np.float16)
        arrays["rating"] = np.full(len(arrays["cleared"]), np.nan, np.float16)
        arrays["round"] = np.zeros(len(arrays["ncand"]), np.uint8)
        np.savez(Path(out) / f"chunk-{files:05d}.npz", **arrays)
        files += 1
        total[0] += len(arrays["ncand"])
        total[1] += len(arrays["cleared"])
        for v in (*pos.values(), *cand.values()):
            v.clear()

    drv = Driver(rollout)
    try:
        with Afterstates() as af:
            for r in read_records(records_dir):
                if kept >= roots:
                    break
                if not r["ratings"] or is_val(np.array([r["seed"]]))[0]:
                    continue
                if position_key(r["board"], r["level"], r["curPiece"], r["nextPiece"]) in banned:
                    continue
                seen += 1
                if seen <= skip:
                    continue
                p = {"board": r["board"], "level": r["level"], "lines": r["lines"],
                     "cur_piece": r["curPiece"], "next_piece": r["nextPiece"],
                     "timeline": r["timeline"]}  # fmt: skip
                seqs = sample_sequences(
                    p["next_piece"], playouts, length + 1, position_seed(p, seed)
                )
                req = encode_request(*(p[k] for k in ("board", "level", "lines", "cur_piece",
                                                      "next_piece", "timeline")),
                                     playouts, length, 12)  # fmt: skip
                rec = drv(req + f"sr|wlog|{''.join(map(str, seqs.ravel().tolist()))}|")
                st = np.array(rec["states"], dtype=np.int64).reshape(-1, 24)[::every]
                for j, s in enumerate(st):
                    board = board_string(s[4:])
                    cs = af(board, int(s[0]), int(s[1]), int(s[2]), r["timeline"])
                    if not cs or s[3] < 0:
                        continue
                    c = candidates({"board": board}, cs)
                    vals = (r["seed"], r["move"] * 1000 + j, s[0], s[1], s[2], s[3],
                            len(r["timeline"]), len(cs))  # fmt: skip
                    for k, v in zip(pos, vals, strict=True):
                        pos[k].append(v)
                    for k in cand:
                        cand[k].append(c[k])
                kept += 1
                if len(pos["ncand"]) >= chunk:
                    flush()
    finally:
        drv.close()
    flush()
    res = {"roots": kept, "skip": skip, "positions": total[0], "rollout": str(rollout),
           "candidates": total[1], "files": files, "every": every, "playouts": playouts,
           "length": length}  # fmt: skip
    (Path(out) / "dagger.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("distill")
    d.add_argument("ckpt")
    d.add_argument("cache", type=Path)
    t = sub.add_parser("train")
    t.add_argument("out", type=Path)
    t.add_argument(
        "--kind",
        choices=("nnue1", "nnue2", "nnue3", "nnue4"),
        default="nnue1",
        help="nnue4 = nnue3 + tap speed (one-hot over the data's timeline lengths)",
    )
    t.add_argument("--hidden", type=int, default=64, help="nnue1 hidden, nnue2 accumulator width")
    t.add_argument("--h2", type=int, default=32, help="nnue2 middle layer (0 = none)")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--alpha", type=float, default=1.0, help="weight of the net's policy target")
    t.add_argument("--temp", type=float, default=1.0, help="temperature on the net's logits")
    t.add_argument("--tau", type=float, default=4.9, help="teacher softmax(rating / tau)")
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--no-val", action="store_true", help="skip validation (use `table`)")
    t.add_argument("--regret", type=float, default=0.0, help="weight of the expected-regret loss")
    g = sub.add_parser("dagger-collect")
    g.add_argument("out", type=Path)
    g.add_argument("--rollout", type=Path, required=True)
    g.add_argument("--records", type=Path, required=True, help="teacher dataset dir (data/v1)")
    g.add_argument("--roots", type=int, default=300)
    g.add_argument("--every", type=int, default=4)
    g.add_argument("--skip", type=int, default=0, help="pass over the first eligible roots")
    g.add_argument("--threads", type=int, default=1)
    b = sub.add_parser("table")
    b.add_argument("out", type=Path)
    b.add_argument("--rollout", action="append", default=[], help="NAME=FILE")
    for p in (d, t, b):
        p.add_argument("--packed", type=Path, action="append", required=True)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--threads", type=int, default=4)
    for p in (t, b):
        p.add_argument("--cache", type=Path, help="dir of per-chunk logits from `distill`")
        p.add_argument("--ens", type=Path, help="ensemble targets .npz (instead of --cache)")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    if a.cmd in ("train", "table") and a.ens:
        a.cache = EnsTargets(a.ens, a.packed, a.cache)
    if a.cmd == "dagger-collect":
        res = dagger_collect(a.out, a.rollout, a.records, a.roots, a.every, skip=a.skip)
        print(json.dumps(res, indent=1))
    elif a.cmd == "distill":
        distill(a.ckpt, a.packed, a.cache, a.device)
    elif a.cmd == "train":
        model = (
            NnueRollout(a.hidden)
            if a.kind == "nnue1"
            else Nnue2Rollout(
                a.hidden, a.h2, int(a.kind[-1]), data_tap(a.packed) if a.kind == "nnue4" else ()
            )
        )
        t0 = time.monotonic()
        train(
            model,
            a.packed,
            a.cache,
            a.epochs,
            a.alpha,
            a.temp,
            a.tau,
            a.lr,
            a.batch,
            a.device,
            regret_w=a.regret,
        )
        (export_nnue if a.kind == "nnue1" else export_nnue2)(model.cpu(), a.out)
        vs = None if a.no_val else val_set(a.packed, None)
        res = {"kind": a.kind, "hidden": a.hidden, "regret": a.regret,
               "h2": a.h2 if a.kind != "nnue1" else None,
               "epochs": a.epochs, "alpha": a.alpha,
               "temp": a.temp, "tau": a.tau, "lr": a.lr, "dirs": [str(x) for x in a.packed],
               "val": metrics(file_scores(a.out, vs), vs) if vs else None,
               "minutes": round((time.monotonic() - t0) / 60, 1)}  # fmt: skip
        Path(str(a.out) + ".json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))
    else:
        files = dict(x.split("=", 1) for x in a.rollout)
        print(json.dumps(table(val_set(a.packed, a.cache), files, a.out), indent=1))


if __name__ == "__main__":
    main()
