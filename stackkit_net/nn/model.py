"""StackKit-Net: an afterstate scorer (task 3.1) and the linear D-T baseline (task 3.6).

Each legal placement's resulting board (20x10) goes through a small residual CNN with global
pooling; the pooled features, next-piece one-hot, gravity/level/lines/tap-speed/lines-cleared
features and (optionally) Dellacherie-Thiery features feed a policy logit per candidate, an
HL-Gauss (or MSE) value head on the teacher's rating scale, and optional auxiliary heads
(holes, max height). The engine lists the candidates, so only legal placements are scored.

Agent interface (shared with the benchmark): Agent(checkpoint).score(position) ->
{"rot|x|y": logit} for every legal placement, where position has "board" (200 chars of 0/1,
row-major, row 0 = top), "level", "lines", "cur_piece", "next_piece", "timeline".
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from stackkit_net.data.pack import DT_NAMES, candidates

N_DT = len(DT_NAMES)
N_FEAT = 7 + 3 + 3 + 5  # next piece, gravity class, level/lines/tap, lines cleared
TLEN_COL = 7 + 3 + 2  # candidate_features column of timeline length / 6
SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)
AUX = (DT_NAMES.index("holes"), DT_NAMES.index("max_height"))
NES_POINTS = (0, 40, 100, 300, 1200)  # per clear of 0-4 lines, times (level + 1)
EPS_H = 1e-3


def h(x: torch.Tensor) -> torch.Tensor:
    """MuZero's value rescaling h(x) = sign(x)(sqrt(|x| + 1) - 1) + eps x."""
    return x.sign() * ((x.abs() + 1).sqrt() - 1) + EPS_H * x


def h_inv(y: torch.Tensor) -> torch.Tensor:
    """Inverse of h."""
    t = ((1 + 4 * EPS_H * (y.abs() + 1 + EPS_H)).sqrt() - 1) / (2 * EPS_H)
    return y.sign() * (t**2 - 1)


def points(cleared: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """The game's own score for a clear, in thousands of NES points (stage-2 reward)."""
    table = torch.tensor(NES_POINTS, device=cleared.device, dtype=torch.float32)
    return table[cleared] * (level.float() + 1) / 1000


def unpack_boards(bits: torch.Tensor) -> torch.Tensor:
    """[M, 25] uint8 (np.packbits of 200 cells) -> [M, 1, 20, 10] float."""
    cells = (bits[:, :, None] >> SHIFTS.to(bits.device)) & 1
    return cells.reshape(len(bits), 200).view(-1, 1, 20, 10).float()


def candidate_features(nxt, level, lines, tlen, cleared) -> torch.Tensor:
    """Per-candidate scalar features [M, N_FEAT] from per-candidate long tensors."""
    gravity = (level >= 19).long() + (level >= 29).long()  # NES gravity bands at 18 / 19 / 29
    return torch.cat(
        [
            F.one_hot(nxt, 7),
            F.one_hot(gravity, 3),
            torch.stack([level / 29, (lines + cleared) / 100, tlen / 6], 1),
            F.one_hot(cleared, 5),
        ],
        1,
    ).float()


def hl_gauss(y: torch.Tensor, lo: float, hi: float, bins: int) -> torch.Tensor:
    """HL-Gauss targets [M, bins]: Gaussian mass (sigma = 0.75 bin widths) per bin, clipped."""
    edges = torch.linspace(lo, hi, bins + 1, device=y.device)
    sigma = 0.75 * (hi - lo) / bins
    cdf = torch.special.ndtr((edges - y.clamp(lo, hi)[:, None]) / sigma)
    mass = cdf[:, 1:] - cdf[:, :-1]
    return mass / mass.sum(1, keepdim=True)


class Block(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch)
        self.c2, self.b2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch)

    def forward(self, x):
        return F.relu(x + self.b2(self.c2(F.relu(self.b1(self.c1(x))))))


class Net(nn.Module):
    def __init__(
        self,
        channels: int = 32,
        blocks: int = 2,
        hidden: int = 64,
        bins: int = 64,
        vmin: float = -400.0,
        vmax: float = 120.0,
        value: str = "hlgauss",
        use_dt: bool = True,
        aux: bool = False,
        dt_mean=None,
        dt_std=None,
        depth0: str = "",
        value_h: bool = False,
        reward: bool = False,
        tap: tuple = (),
    ):
        super().__init__()
        self.config = dict(
            channels=channels, blocks=blocks, hidden=hidden, bins=bins, vmin=vmin, vmax=vmax,
            value=value, use_dt=use_dt, aux=aux, depth0=depth0, value_h=value_h, reward=reward,
        ) | ({"tap": list(tap)} if tap else {})  # fmt: skip
        if depth0 not in ("", "input", "residual"):
            raise ValueError(f"depth0 must be '', 'input' or 'residual': {depth0!r}")
        self.depth0 = depth0
        self.use_dt, self.value_kind, self.vmin, self.vmax = use_dt, value, vmin, vmax
        self.value_h = value_h  # stage 2: bins over h(discounted return), not ratings
        rows = torch.linspace(0, 1, 20)[:, None].expand(20, 10)  # absolute height plane
        self.register_buffer("planes", torch.stack([torch.ones(20, 10), rows])[None])
        # tap speed: one constant input plane per timeline length in `tap` (one-hot)
        self.register_buffer("tap", torch.as_tensor(list(tap), dtype=torch.long), persistent=False)
        self.register_buffer("dt_mean", torch.as_tensor(dt_mean or [0.0] * N_DT).float())
        self.register_buffer("dt_std", torch.as_tensor(dt_std or [1.0] * N_DT).float())
        width = (vmax - vmin) / bins
        self.register_buffer("centers", torch.linspace(vmin + width / 2, vmax - width / 2, bins))
        self.stem = nn.Sequential(
            nn.Conv2d(3 + len(tap), channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.mlp = nn.Sequential(
            nn.Linear(2 * channels + N_FEAT + N_DT * use_dt + bool(depth0), hidden), nn.ReLU()
        )
        self.policy = nn.Linear(hidden, 1)
        self.value = nn.Linear(hidden, bins if value == "hlgauss" else 1)
        self.aux = nn.Linear(hidden, len(AUX)) if aux else None
        # stage 2: lines cleared by the placement (0-4), whose NES points are the reward
        self.reward = nn.Linear(hidden, len(NES_POINTS)) if reward else None
        # residual: logit = d0_scale * depth-0 rating gap + network correction; starts at 1/tau
        self.d0_scale = nn.Parameter(torch.tensor(1 / 4.9)) if depth0 == "residual" else None

    def forward(self, boards, feats, dt, d0=None):
        """-> (policy logits [M], value output [M, bins] or [M, 1], aux [M, 2] or None).
        d0: [M] depth-0 rating minus the position's best depth-0 rating (<= 0)."""
        return self.heads(self.pooled(boards, tlen_of(feats)), feats, dt, d0)

    def pooled(self, boards, tlen=None):
        """Board trunk -> global average and max pooled features [M, 2 * channels]. tlen [M]
        (timeline lengths) is needed by nets with tap-speed planes."""
        x = [boards, self.planes.expand(boards.shape[0], -1, -1, -1)]
        if "tap" in self.config:
            oh = (tlen.to(boards.device).long()[:, None] == self.tap).to(boards.dtype)
            x.append(oh[:, :, None, None].expand(-1, -1, 20, 10))
        x = torch.cat(x, 1)
        x = self.trunk(self.stem(x))
        return torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)

    def heads(self, pooled, feats, dt, d0=None):
        """forward() from pooled board features (reused across next-piece variants)."""
        h = self.hidden(pooled, feats, dt, d0)
        logits = self.policy(h)[:, 0]
        if self.d0_scale is not None:
            logits = logits + self.d0_scale * d0.float().clamp(min=-1000)
        return logits, self.value(h), self.aux(h) if self.aux else None

    def hidden(self, pooled, feats, dt, d0=None):
        h = [pooled, feats]
        if self.use_dt:
            h.append((dt.float() - self.dt_mean) / self.dt_std)
        if self.depth0:
            h.append((d0.float().clamp(min=-100) / 20)[:, None])
        return self.mlp(torch.cat(h, 1))

    def outputs(self, pooled, feats, dt):
        """Stage 2 (no depth-0 input): (policy logits, value output, reward logits [M, 5])."""
        h = self.hidden(pooled, feats, dt)
        return self.policy(h)[:, 0], self.value(h), self.reward(h)

    def expected_value(self, out: torch.Tensor) -> torch.Tensor:
        """Value output -> rating-scale value [M]."""
        if self.value_kind == "hlgauss":
            v = out.float().softmax(1) @ self.centers
            return h_inv(v) if self.value_h else v
        half = (self.vmax - self.vmin) / 2
        return out.float()[:, 0] * half + self.vmin + half


def tlen_of(feats: torch.Tensor) -> torch.Tensor:
    """Timeline lengths [M] back from candidate_features."""
    return (feats[:, TLEN_COL].float() * 6).round().long()


def add_tap(net: Net, tap) -> Net:
    """`net` with tap-speed planes for the timeline lengths `tap`: their stem weights are zero, so
    the new net computes exactly what `net` does until it is trained."""
    new = Net(**(net.config | {"tap": list(tap)}))
    state = net.state_dict()
    w = state["stem.0.weight"]
    state["stem.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], len(tap), *w.shape[2:])], 1)
    new.load_state_dict(state)
    return new.to(w.device)


class LinearDT(nn.Module):
    """Linear Dellacherie-Thiery scorer: logit = w . normalized D-T features + b."""

    def __init__(self, dt_mean=None, dt_std=None):
        super().__init__()
        self.config = {}
        self.register_buffer("dt_mean", torch.as_tensor(dt_mean or [0.0] * N_DT).float())
        self.register_buffer("dt_std", torch.as_tensor(dt_std or [1.0] * N_DT).float())
        self.w = nn.Linear(N_DT, 1)

    def forward(self, boards, feats, dt, d0=None):
        return self.w((dt.float() - self.dt_mean) / self.dt_std)[:, 0], None, None


ARCHS = {"net": Net, "linear": LinearDT}


def save(model: nn.Module, path, **extra) -> None:
    arch = next(k for k, v in ARCHS.items() if isinstance(model, v))
    torch.save({"arch": arch, "config": model.config, "state": model.state_dict()} | extra, path)


def load(path, device="cpu") -> nn.Module:
    ck = torch.load(path, map_location=device, weights_only=True)
    model = ARCHS[ck["arch"]](**ck["config"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval()


class Agent:
    """Scores a position's legal placements. Owns an afterstates engine process; close() it."""

    def __init__(self, checkpoint, device: str = "cpu"):
        from stackkit_net.engine import Afterstates, LabelBatch

        self.model, self.device = load(checkpoint, device), device
        self.engine = Afterstates().__enter__()
        self.lookup = LabelBatch().__enter__() if self.model.config.get("depth0") else None

    def close(self) -> None:
        self.engine.__exit__()
        if self.lookup:
            self.lookup.__exit__()

    def depth0(self, position: dict, keys: list[str]) -> np.ndarray:
        """Depth-0 rating gap to the position's best, per key (engine call; timed in latency)."""
        from stackkit_net.engine import depth0_ratings

        p = position
        r = depth0_ratings(self.lookup, p["board"], p["level"], p["lines"], p["cur_piece"],
                           p["next_piece"], p["timeline"])  # fmt: skip
        d0 = np.array([r.get(k, -2000.0) for k in keys], dtype=np.float32)
        return d0 - d0.max()

    def placements(self, position: dict) -> list:
        """Engine enumeration only (timed separately in the latency benchmark)."""
        p = position
        return self.engine(p["board"], p["level"], p["lines"], p["cur_piece"], p["timeline"])

    @torch.inference_mode()
    def evaluate(
        self, position: dict, placements: list, d0: np.ndarray | None = None
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """-> (keys, policy logits, values) for the given placements. Models with a depth-0
        input take `d0` from depth0(), computed here when not given."""
        if not placements:
            return [], np.zeros(0), np.zeros(0)
        c = candidates({"board": position["board"]}, placements)
        m = len(placements)
        dev = self.device
        cleared = torch.as_tensor(c["cleared"], device=dev).long()

        def full(v):
            return torch.full((m,), v, device=dev, dtype=torch.long)

        feats = candidate_features(
            full(position["next_piece"]),
            full(position["level"]),
            full(position["lines"]),
            full(len(position["timeline"])),
            cleared,
        )
        boards = unpack_boards(torch.as_tensor(c["bits"], device=dev))
        if self.lookup and d0 is None:
            d0 = self.depth0(position, c["keys"])
        d0 = torch.as_tensor(d0, device=dev) if d0 is not None else None
        logits, vout, _ = self.model(boards, feats, torch.as_tensor(c["dt"], device=dev), d0)
        values = self.model.expected_value(vout) if vout is not None else torch.zeros(m)
        return c["keys"], logits.float().cpu().numpy(), values.cpu().numpy()

    def score(self, position: dict) -> dict[str, float]:
        keys, logits, _ = self.evaluate(position, self.placements(position))
        return dict(zip(keys, map(float, logits), strict=True))

    __call__ = score  # the benchmark's agent interface is a plain callable

    def value(self, position: dict) -> float:
        """Position value: best candidate value (-inf if no legal placement)."""
        _, _, values = self.evaluate(position, self.placements(position))
        return float(values.max()) if len(values) else -math.inf
