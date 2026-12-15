"""Behaviour-cloning training on packed teacher labels (task 3.3; --arch linear is task 3.6).

Loss: listwise KL from softmax(rating / tau) over each position's candidates to the policy,
plus an HL-Gauss (or --value mse) value loss per candidate and optional auxiliary losses.
Ratings are floored at --rating-floor before the softmax, so deaths (-2000) and near-deaths
tie instead of being ranked by playout noise. All data lives on the GPU; candidates are
unpacked per batch. Epochs are drawn with height-balanced resampling that oversamples close
decisions (training-data spec). Split is by game seed (pack.is_val).

Logs one JSON line per epoch to RUN/log.jsonl (val listwise KL, top-1 agreement with the
teacher, mean teacher regret, value rank correlation, seconds per 1M positions, GPU memory)
and saves RUN/model.pt (last) and RUN/best.pt (lowest val KL). Stops early after --patience
epochs without a new best val KL.

--soft-target ENS.npz (from distilling an ensemble: per-candidate mean member log-softmax `logp`,
in load() order, with that data's `ncand` and `rating` for an alignment check) mixes in a second
policy target: policy loss = a * KL(softmax(logp) || student) + (1 - a) * KL(teacher || student),
a = --soft-weight. Validation then also logs val_kl_soft and selects best.pt on the mixed loss.

--init CKPT fine-tunes from a checkpoint: architecture and input normalisation come from it (the
architecture flags are ignored); optimizer and LR schedule start fresh, and epoch 0 logs its
validation before training. With several rounds in the val split (teacher data, DAgger rounds,
self-play), every epoch also logs the validation of each round as r<ROUND>_val_*.

--tap gives the net tap-speed input planes (one-hot over the timeline lengths in the data,
model.add_tap); with --init their weights start at zero, so training starts from the init net.

Usage: python -m stackkit_net.nn.train PACKED [PACKED ...] RUN [--channels 32] [--epochs 10] ...
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from stackkit_net.data.pack import is_val, load
from stackkit_net.nn import model as M

HEIGHT_BANDS = (0, 4, 8, 12, 21)  # stack height bands [lo, hi) of the input board
HEIGHT_SHARES = (0.2, 0.4, 0.25, 0.15)


def padded(values: np.ndarray, off: np.ndarray, ncand: np.ndarray, fill: float) -> np.ndarray:
    """Per-candidate values -> [P, max ncand] with `fill` past each position's candidates."""
    ar = np.arange(ncand.max())
    mask = ar < ncand[:, None]
    out = np.full(mask.shape, fill, dtype=np.float32)
    out[mask] = values[(off[:, None] + ar)[mask]]
    return out


def top_gap(rating, off, ncand) -> np.ndarray:
    """Teacher's top-1 minus top-2 rating per position (inf with one candidate)."""
    r = -np.sort(-padded(rating.astype(np.float32), off, ncand, -np.inf), axis=1)
    return r[:, 0] - r[:, 1] if r.shape[1] > 1 else np.full(len(r), np.inf)


def sample_weights(height, gap, close_gap=5.0, close_boost=2.0, bands=HEIGHT_BANDS,
                   shares=HEIGHT_SHARES) -> np.ndarray:  # fmt: skip
    """Per-position sampling probabilities: each height band gets its share (renormalized over
    non-empty bands); within a band, close decisions (gap < close_gap) weigh close_boost."""
    band = np.digitize(height, bands[1:-1])
    w = np.where(gap < close_gap, close_boost, 1.0)
    for b, s in enumerate(shares):
        m = band == b
        if m.any():
            w[m] *= s / w[m].sum()
    return w / w.sum()


def policy_target(r, mask, tau, floor, argmax=False):
    """Teacher distribution over candidates; r, mask: [B, C]."""
    r = r.clamp(min=floor).masked_fill(~mask, -torch.inf)
    if argmax:
        return torch.nn.functional.one_hot(r.argmax(1), r.shape[1]).float()
    return (r / tau).softmax(1)


def listwise_kl(logits, target, mask):
    """Mean over positions of KL(target || softmax(logits)) over each position's candidates."""
    logp = logits.float().masked_fill(~mask, -torch.inf).log_softmax(1).masked_fill(~mask, 0)
    return (torch.xlogy(target, target) - target * logp).sum(1).mean()


class Data:
    """Packed arrays resident on one device; batches gather and unpack candidates."""

    def __init__(self, d: dict, idx: np.ndarray, device):
        def t(a, dtype=None):
            return torch.as_tensor(a).to(device, dtype)

        self.n = len(idx)
        cmask = np.repeat(np.isin(np.arange(len(d["ncand"])), idx), d["ncand"])
        self.ncand = t(d["ncand"][idx], torch.long)
        self.off = t(np.concatenate([[0], np.cumsum(d["ncand"][idx])[:-1]]), torch.long)
        for k in ("level", "lines", "next", "tlen"):
            setattr(self, k, t(d[k][idx], torch.long))
        for k in ("bits", "cleared", "dt", "rating"):
            setattr(self, k, t(d[k][cmask]))
        self.d0 = None
        if "depth0" in d:  # depth-0 rating minus the position's best depth-0 rating
            d0 = d["depth0"].astype(np.float32)
            gap = d0 - np.repeat(np.maximum.reduceat(d0, d["off"].astype(np.int64)), d["ncand"])
            self.d0 = t(gap[cmask].astype(np.float16))
        self.soft = t(d["soft"][cmask]) if "soft" in d else None
        self.cmax = int(d["ncand"].max())
        self.ar = torch.arange(self.cmax, device=device)

    def batch(self, p: torch.Tensor):
        mask = self.ar < self.ncand[p][:, None]
        ci = (self.off[p][:, None] + self.ar)[mask]
        pi = p.repeat_interleave(self.ncand[p])
        feats = M.candidate_features(
            self.next[pi], self.level[pi], self.lines[pi], self.tlen[pi], self.cleared[ci].long()
        )
        rating = torch.full(mask.shape, -torch.inf, device=p.device)
        rating[mask] = self.rating[ci].float()
        d0 = self.d0[ci] if self.d0 is not None else None
        soft = spread(self.soft[ci], mask) if self.soft is not None else None
        return M.unpack_boards(self.bits[ci]), feats, self.dt[ci], d0, rating, mask, soft


def spread(x, mask, fill=-torch.inf):
    out = torch.full(mask.shape, fill, device=x.device, dtype=torch.float32)
    out[mask] = x.float()
    return out


def policy_losses(lp, rating, mask, soft, a) -> dict:
    """kl (teacher), plus kl_soft and their a.soft_weight mix `policy` with a soft target."""
    target = policy_target(rating, mask, a.tau, a.rating_floor, a.target == "argmax")
    out = {"kl": listwise_kl(lp, target, mask)}
    if soft is not None:
        out["kl_soft"] = listwise_kl(lp, soft.masked_fill(~mask, -torch.inf).softmax(1), mask)
        out["policy"] = a.soft_weight * out["kl_soft"] + (1 - a.soft_weight) * out["kl"]
    return out


def losses(net, batch, a):
    boards, feats, dt, d0, rating, mask, soft = batch
    logits, vout, aux = net(boards, feats, dt, d0)
    out = policy_losses(spread(logits, mask), rating, mask, soft, a)
    total = out.get("policy", out["kl"])
    if vout is not None:
        r = rating[mask]
        if net.value_kind == "hlgauss":
            hl = M.hl_gauss(r, net.vmin, net.vmax, vout.shape[1])
            out["value"] = -(hl * vout.float().log_softmax(1)).sum(1).mean()
        else:
            half = (net.vmax - net.vmin) / 2
            norm = (r.clamp(net.vmin, net.vmax) - net.vmin - half) / half
            out["value"] = ((vout.float()[:, 0] - norm) ** 2).mean()
        total = total + a.value_weight * out["value"]
    if aux is not None:
        idx = list(M.AUX)
        norm = (dt[:, idx].float() - net.dt_mean[idx]) / net.dt_std[idx]
        out["aux"] = ((aux.float() - norm) ** 2).mean()
        total = total + a.aux * out["aux"]
    return total, out


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    rx, ry = x.argsort().argsort().float(), y.argsort().argsort().float()
    return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1])


@torch.no_grad()
def evaluate(net, data: Data, a) -> dict:
    net.eval()
    sums: dict[str, float] = {}
    agree = regret = 0.0
    values, ratings = [], []
    for s in range(0, data.n, a.batch):
        p = torch.arange(s, min(s + a.batch, data.n), device=data.ar.device)
        boards, feats, dt, d0, rating, mask, soft = data.batch(p)
        with autocast(a):
            logits, vout, _ = net(boards, feats, dt, d0)
        lp = spread(logits, mask)
        for k, v in policy_losses(lp, rating, mask, soft, a).items():
            sums[k] = sums.get(k, 0.0) + float(v) * len(p)
        choice = lp.argmax(1)
        best = rating.max(1).values
        agree += float((rating.gather(1, choice[:, None])[:, 0] == best).sum())
        regret += float((best - rating.gather(1, choice[:, None])[:, 0]).sum())
        if vout is not None:
            values.append(net.expected_value(vout))
            ratings.append(rating[mask])
    net.train()
    out = {f"val_{k}": v / data.n for k, v in sums.items()}
    out |= {"val_top1": agree / data.n, "val_regret": regret / data.n}
    if values:
        out["val_value_spearman"] = spearman(torch.cat(values), torch.cat(ratings))
    return out


def autocast(a):
    return torch.autocast("cuda", torch.bfloat16, enabled=a.device == "cuda" and not a.fp32)


def build(a, dt_mean, dt_std, tap=()):
    if a.arch == "linear":
        return M.LinearDT(dt_mean, dt_std)
    return M.Net(
        a.channels, a.blocks, a.hidden, a.bins, a.vmin, a.vmax, a.value, not a.no_dt, a.aux > 0,
        dt_mean, dt_std, a.depth0, tap=tap,
    )  # fmt: skip


def cap_gpu_memory(gb: float) -> None:
    """Cap PyTorch's CUDA cache. Every batch has a different candidate count, so the caching
    allocator fragments and keeps reserving. On Windows the driver backs whatever exceeds VRAM
    with host RAM (sysmem fallback), which grew training to ~13 GB of host commit on a 4 GB card.
    Under the cap the allocator frees cached blocks and retries instead."""
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 2**30 / total))


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("packed", type=Path, nargs="+", help="packed dirs, e.g. teacher + DAgger")
    ap.add_argument("run", type=Path)
    ap.add_argument("--arch", choices=M.ARCHS, default="net")
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--bins", type=int, default=64)
    ap.add_argument("--vmin", type=float, default=-400.0, help="value range clip, rating scale")
    ap.add_argument("--vmax", type=float, default=120.0)
    ap.add_argument("--value", choices=("hlgauss", "mse"), default="hlgauss")
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--aux", type=float, default=0.0, help="aux-head loss weight (0 = no heads)")
    ap.add_argument("--no-dt", action="store_true", help="ablation: no D-T feature inputs")
    ap.add_argument(
        "--depth0", choices=("input", "residual"), default="",
        help="depth-0 rating gap per candidate as an input, or also as a residual logit term",
    )  # fmt: skip
    ap.add_argument("--target", choices=("soft", "argmax"), default="soft")
    ap.add_argument("--tau", type=float, default=4.9, help="rating units; notes/label-noise.md")
    ap.add_argument("--rating-floor", type=float, default=-1000.0)
    ap.add_argument("--soft-target", type=Path, help="ensemble targets .npz; see module doc")
    ap.add_argument("--soft-weight", type=float, default=1.0, help="weight of --soft-target")
    ap.add_argument("--close-gap", type=float, default=5.0)
    ap.add_argument("--close-boost", type=float, default=2.0)
    ap.add_argument("--no-balance", action="store_true", help="uniform sampling")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=0, help="early stop; 0 = never")
    ap.add_argument("--epoch-size", type=int, help="positions per epoch (default: train size)")
    ap.add_argument(
        "--batch", type=int, default=256, help="positions per batch; 512 overflows 4 GB at 1M"
    )
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp32", action="store_true", help="no bf16 autocast")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--gpu-mem-gb", type=float, default=3.5, help="cap on the CUDA cache; see cap_gpu_memory"
    )
    ap.add_argument("--init", type=Path, help="fine-tune from this checkpoint")
    ap.add_argument("--tap", action="store_true", help="tap-speed input planes (see module doc)")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue RUN from its model.pt after the epoch it saved (weights, LR schedule and "
        "best val carried over; the optimizer state restarts)",
    )
    return ap.parse_args(argv)


def resume_state(net, opt, sched, run: Path, batches_per_epoch: int) -> tuple[int, float, int]:
    """Load RUN/model.pt into `net`, fast-forward the LR schedule past its epochs, and return
    (next epoch, best val, best epoch) from RUN/best.pt. The optimizer moments restart."""
    last = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(last["state"])
    with warnings.catch_warnings():  # stepping the scheduler without opt.step() is intended
        warnings.simplefilter("ignore")
        for _ in range(last["epoch"] * batches_per_epoch):
            sched.step()
    b = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    m = b["metrics"]
    return last["epoch"] + 1, m.get("val_policy", m["val_kl"]), b["epoch"]


def main(argv=None) -> None:
    a = parse(argv)
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        cap_gpu_memory(a.gpu_mem_gb)
    a.run.mkdir(parents=True, exist_ok=True)
    d = load(*a.packed)
    if a.depth0 and "depth0" not in d:
        raise SystemExit(f"{a.packed} has no depth0 array; repack it (stackkit_net.data.pack)")
    if a.soft_target:
        z = np.load(a.soft_target)
        if not (
            np.array_equal(z["ncand"], d["ncand"]) and np.array_equal(z["rating"], d["rating"])
        ):
            raise SystemExit(f"{a.soft_target} is not aligned with {a.packed}")
        d["soft"] = z["logp"]
    val = is_val(d["seed"], a.val_frac)
    tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)
    cand_tr = np.repeat(~val, d["ncand"])
    dt_tr = d["dt"][cand_tr].astype(np.float32)
    dt_mean, dt_std = dt_tr.mean(0).tolist(), (dt_tr.std(0) + 1e-3).tolist()
    del dt_tr  # ~0.8 GB of host RAM at 1M positions
    gap = top_gap(d["rating"], d["off"], d["ncand"])
    finite = gap[np.isfinite(gap)]
    header = {
        "args": {k: str(v) for k, v in vars(a).items()},
        "positions": {"train": len(tr_idx), "val": len(va_idx)},
        "games": {"train": len(np.unique(d["seed"][~val])), "val": len(np.unique(d["seed"][val]))},
        "candidates": int(d["ncand"].sum()),
        "positions_by_round": {
            str(r): int(n) for r, n in zip(*np.unique(d["round"], return_counts=True), strict=True)
        },
        "rating_gap_quantiles": {
            str(q): round(float(np.quantile(finite, q)), 2) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
        },
    }
    print(json.dumps(header), flush=True)
    log = open(a.run / "log.jsonl", "a" if a.resume else "w")
    log.write(json.dumps(header) + "\n")

    t0 = time.monotonic()
    train, valid = Data(d, tr_idx, a.device), Data(d, va_idx, a.device)
    rounds = np.unique(d["round"][va_idx])
    by_round = (
        {int(r): Data(d, va_idx[d["round"][va_idx] == r], a.device) for r in rounds}
        if len(rounds) > 1
        else {}
    )
    if a.device == "cuda":
        torch.cuda.synchronize()
    resident_mb = torch.cuda.memory_allocated() / 2**20 if a.device == "cuda" else 0
    load_s = time.monotonic() - t0
    weights = (
        np.full(len(tr_idx), 1 / len(tr_idx))
        if a.no_balance
        else sample_weights(d["height"][tr_idx], gap[tr_idx], a.close_gap, a.close_boost)
    )
    weights = torch.as_tensor(weights, device=a.device)
    tap = sorted(np.unique(d["tlen"]).tolist()) if a.tap else []
    del d, gap  # training reads only the device copies; frees ~1.1 GB of host RAM at 1M

    if a.init:
        net = M.load(a.init, a.device)
        if tap and net.config.get("tap") not in (None, tap):
            raise SystemExit(f"{a.init} has tap {net.config['tap']}, the data {tap}")
        if tap and not net.config.get("tap"):
            net = M.add_tap(net, tap)
        net.train()
    else:
        net = build(a, dt_mean, dt_std, tap).to(a.device)

    def validate() -> dict:
        row = evaluate(net, valid, a)
        for r, v in by_round.items():
            row |= {f"r{r}_{k}": x for k, x in evaluate(net, v, a).items()}
        return row

    if a.init and not a.resume:
        row = {"epoch": 0, **validate()}
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    epoch_size = a.epoch_size or len(tr_idx)
    steps = a.epochs * -(-epoch_size // a.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator(a.device).manual_seed(a.seed)
    best, best_epoch, start = float("inf"), 0, 1
    if a.resume:
        start, best, best_epoch = resume_state(net, opt, sched, a.run, -(-epoch_size // a.batch))
    for epoch in range(start, a.epochs + 1):
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        sums: dict[str, float] = {}
        draw = torch.multinomial(weights, epoch_size, replacement=True, generator=gen)
        for s in range(0, epoch_size, a.batch):
            with autocast(a):
                total, parts = losses(net, train.batch(draw[s : s + a.batch]), a)
            opt.zero_grad(set_to_none=True)
            total.backward()
            opt.step()
            sched.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v.detach()
        if a.device == "cuda":
            torch.cuda.synchronize()
        secs = time.monotonic() - t
        nb = -(-epoch_size // a.batch)
        row = {"epoch": epoch, **{f"train_{k}": float(v) / nb for k, v in sums.items()}}
        row |= validate()
        row |= {"epoch_s": round(secs, 2), "s_per_1M": round(secs / epoch_size * 1e6, 1)}
        if a.device == "cuda":
            row["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
            row["gpu_resident_data_mb"] = round(resident_mb)
        row["load_s"] = round(load_s, 1)
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        M.save(net, a.run / "model.pt", epoch=epoch, metrics=row)
        if row.get("val_policy", row["val_kl"]) < best:
            best, best_epoch = row.get("val_policy", row["val_kl"]), epoch
            M.save(net, a.run / "best.pt", epoch=epoch, metrics=row)
        elif a.patience and epoch - best_epoch >= a.patience:
            break


if __name__ == "__main__":
    main()
