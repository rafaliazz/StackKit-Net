"""Stage-2 training step (task 5.4): the next network from the current best's weights on
self-play data aggregated across iterations, plus a decaying Kickstarting term.

Loss per step, on a batch of self-play positions and a batch of teacher positions:
    KL(improved policy || policy)                     self-play, every candidate
  + value_weight  * HL-Gauss CE of h(z) (n-step)      self-play, the chosen candidate
  + reward_weight * CE(lines cleared)                 every candidate of both batches
  + kl_weight     * KL(StackRabbit soft label || policy)   teacher batch (Kickstarting)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from stackkit_net.data.pack import load as load_packed
from stackkit_net.nn import model as M
from stackkit_net.nn.train import Data, autocast, cap_gpu_memory, listwise_kl, policy_target, spread

SELFPLAY_POS = ("seed", "level", "lines", "next", "tlen", "ncand", "chosen", "z", "vmask")
SELFPLAY_CAND = ("bits", "dt", "cleared", "target")


def load_selfplay(dirs: list[Path], files: list[Path] | None = None) -> dict:
    """All game-*.npz of the given self-play dirs (or exactly `files`), in Data's layout
    (`soft` = log target)."""
    if files is None:
        files = sorted(f for d in dirs for f in Path(d).glob("game-*.npz") if ".tmp" not in f.name)
    if not files:
        raise FileNotFoundError(f"no self-play games in {dirs}")
    out = {}
    for k in SELFPLAY_POS + SELFPLAY_CAND:
        parts = []
        for f in files:
            with np.load(f) as z:
                parts.append(z[k])
        out[k] = np.concatenate(parts)
    out["soft"] = np.log(np.maximum(out.pop("target").astype(np.float32), 1e-30))
    out["rating"] = np.zeros(len(out["bits"]), np.float16)
    out["off"] = np.concatenate([[0], np.cumsum(out["ncand"], dtype=np.int64)[:-1]])
    return out


class SelfPlay(Data):
    def __init__(self, d: dict, device):
        super().__init__(d, np.arange(len(d["ncand"])), device)
        self.chosen = torch.as_tensor(d["chosen"]).to(device, torch.long)
        self.z = torch.as_tensor(d["z"]).to(device)
        self.vmask = torch.as_tensor(d["vmask"]).to(device)

    def batch(self, p):
        boards, feats, dt, _, _, mask, soft = super().batch(p)
        rows = torch.cumsum(self.ncand[p], 0) - self.ncand[p] + self.chosen[p]
        return boards, feats, dt, mask, soft, rows, self.z[p], self.vmask[p]


def reward_loss(rout, feats):
    cleared = feats[:, -5:].argmax(1)  # candidate_features ends with one_hot(cleared, 5)
    return F.cross_entropy(rout.float(), cleared), (rout.argmax(1) == cleared).float().mean()


def step_losses(net, sp, kick, a) -> tuple[torch.Tensor, dict]:
    boards, feats, dt, mask, soft, rows, z, vmask = sp
    logits, vout, rout = net.outputs(net.pooled(boards), feats, dt)
    out = {"kl_search": listwise_kl(spread(logits, mask), soft.softmax(1), mask)}
    target = M.hl_gauss(M.h(z), net.vmin, net.vmax, vout.shape[1])
    ce = -(target * vout[rows].float().log_softmax(1)).sum(1)
    out["value"] = (ce * vmask).sum() / vmask.sum().clamp(min=1)
    out["reward"], out["reward_acc"] = reward_loss(rout, feats)
    total = out["kl_search"] + a.value_weight * out["value"] + a.reward_weight * out["reward"]
    if kick is not None and a.kl_weight > 0:
        kick_total, kick_out = kick_losses(net, kick, a)
        total = total + kick_total
        out |= kick_out
    return total, out


def kick_losses(net, kick, a) -> tuple[torch.Tensor, dict]:
    """The Kickstarting part of step_losses (teacher batch): KL to StackRabbit's soft label plus
    the reward head's loss."""
    kb, kf, kdt, _, rating, kmask, _ = kick
    kl, _, kr = net.outputs(net.pooled(kb), kf, kdt)
    teacher = policy_target(rating, kmask, a.tau, a.rating_floor)
    out = {"kl_teacher": listwise_kl(spread(kl, kmask), teacher, kmask)}
    out["reward_kick"], _ = reward_loss(kr, kf)
    return a.kl_weight * out["kl_teacher"] + a.reward_weight * out["reward_kick"], out


def train(a) -> dict:
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        cap_gpu_memory(a.gpu_mem_gb)
    a.out.mkdir(parents=True, exist_ok=True)
    net = M.load(a.init, a.device).train()
    sp = SelfPlay(load_selfplay(a.selfplay), a.device)
    kick = None
    if a.kick and a.kl_weight > 0:
        d = load_packed(*a.kick)
        kick = Data(d, np.arange(len(d["ncand"])), a.device)
        del d
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    gen = torch.Generator(a.device).manual_seed(a.seed)
    log = open(a.out / "train-log.jsonl", "w")
    header = {"args": {k: str(v) for k, v in vars(a).items()}, "selfplay_positions": sp.n,
              "kick_positions": kick.n if kick else 0}  # fmt: skip
    log.write(json.dumps(header) + "\n")
    print(json.dumps(header), flush=True)
    t0, sums, n = time.monotonic(), {}, 0
    for step in range(1, a.steps + 1):
        p = torch.randint(sp.n, (a.batch,), device=a.device, generator=gen)
        kb = None
        if kick:
            kb = kick.batch(torch.randint(kick.n, (a.batch,), device=a.device, generator=gen))
        with autocast(a):
            total, parts = step_losses(net, sp.batch(p), kb, a)
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        sched.step()
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v.detach()
        n += 1
        if step % a.log_every == 0 or step == a.steps:
            row = {"step": step, **{k: round(float(v) / n, 5) for k, v in sums.items()}}
            row["s"] = round(time.monotonic() - t0, 1)
            if a.device == "cuda":
                row["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            sums, n = {}, 0
    M.save(net.eval(), a.out / "net.pt", steps=a.steps, kl_weight=a.kl_weight)
    return row


def init_stage2(start: Path, out: Path, vmin: float, vmax: float) -> None:
    """Stage-2 network from a stage-1 checkpoint: same trunk, policy and hidden layer; the value
    head re-targeted to h(discounted NES points) and zero-initialised (a constant value until
    trained), plus a zero-initialised reward head."""
    old = M.load(start)
    cfg = old.config | {"value_h": True, "reward": True, "vmin": vmin, "vmax": vmax}
    if old.config.get("depth0") or old.config.get("value") != "hlgauss":
        raise SystemExit("stage 2 needs a Net with an HL-Gauss value head and no depth-0 input")
    net = M.Net(**cfg, dt_mean=old.dt_mean.tolist(), dt_std=old.dt_std.tolist())
    state = {k: v for k, v in old.state_dict().items() if not k.startswith(("value.", "centers"))}
    missing = net.load_state_dict(state, strict=False).missing_keys
    assert set(missing) <= {"value.weight", "value.bias", "reward.weight", "reward.bias",
                            "centers"}, missing  # fmt: skip
    for layer in (net.value, net.reward):
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    out.parent.mkdir(parents=True, exist_ok=True)
    M.save(net, out, start=str(start))
