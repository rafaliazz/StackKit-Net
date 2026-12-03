"""Stage-2 Gumbel search with decision, afterstate and chance nodes (task 5.3).

Tree (Stochastic MuZero's structure with the real rules, no learned model):

- Decision node: a position whose current and next piece are known. Its children are the
  engine's legal placements of the current piece, each with a policy logit, a predicted reward
  r(b) (reward head: NES points of the lines it clears) and a network value V(b | next piece)
  of its afterstate. Unexpanded, a child's Q = r(b) + gamma * V(b | next).
- Chance node (an expanded child): the afterstate, whose piece to place is known (the parent's
  next piece) and the piece after it is not. Expanding it lists that piece's placements once
  (one engine call) and builds 7 decision nodes, one per possible next piece p, all evaluated
  by the network in one batch. Its value is sum_p P(p | piece) V(decision_p) with StackRabbit's
  transition table; a piece with no legal placement (top-out) has value 0.
- A decision node's value is the expectation of its children's completed Q under its improved
  policy softmax(logits + sigma(q)) (Gumbel MuZero's completed-Q policy, sigma below).

Root: Gumbel-top-m sampling without replacement from the policy (m = 3), then sequential
halving over the simulation budget; the move is the remaining candidate with the highest
g + logits + sigma(q). Below the root, simulations pick the decision child with
argmax(improved policy - visits / (1 + total visits)) and the chance outcome with
argmax(P(p) - visits / (1 + total visits)) (deterministic, as in Gumbel MuZero's non-root rule).
Every child already has a network Q, so all Q are "completed" without a mixed value.

sigma(q) = (c_visit + max visits) * c_scale * q on min-max normalised q (c_visit 50,
c_scale 0.1: mctx's defaults). The training target is the root's improved policy.

The search is a generator: it yields Requests (enumerate + evaluate) and receives Expansions,
so a driver can batch the requests of many searches into one engine round and one GPU call.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from stackkit_net.nn.search import TRANSITION, level_after, rows_to_board

C_VISIT, C_SCALE = 50.0, 0.1


@dataclass
class Request:
    """Enumerate `piece` on `board` (unless `placements` are given) and evaluate every
    placement once per next piece in `variants`."""

    board: str
    level: int
    lines: int
    piece: int
    timeline: str
    variants: tuple[int, ...]
    placements: list | None = None


@dataclass
class Expansion:
    """A Request's answer. Arrays are [len(variants), M] except keys/cleared/rows ([M])."""

    keys: list[str]
    cleared: np.ndarray
    rows: list
    logits: np.ndarray
    reward: np.ndarray
    value: np.ndarray
    request: Request
    extra: dict = field(default_factory=dict)  # e.g. featurized candidates for recording


@dataclass
class Result:
    choice: int  # index into the root placements
    key: str
    policy: np.ndarray  # improved policy over the root placements (training target)
    q: np.ndarray  # completed Q per root placement
    value: float  # root value (improved-policy expectation of q)
    after_value: float  # value of the chosen afterstate (search estimate; for bootstrapping)
    sims: int
    root: Expansion


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def normalize(q: np.ndarray) -> np.ndarray:
    """Min-max normalisation to [0, 1] (all zeros when q is constant)."""
    lo, hi = q.min(), q.max()
    return (q - lo) / max(hi - lo, 1e-8)


def sigma(qn: np.ndarray, max_visits: float) -> np.ndarray:
    return (C_VISIT + max_visits) * C_SCALE * qn


class Decision:
    def __init__(self, e: Expansion, v: int, gamma: float):
        self.e, self.gamma = e, gamma
        self.nxt = e.request.variants[v]
        self.logits = e.logits[v].astype(np.float64)
        self.reward = e.reward[v].astype(np.float64)
        self.leaf = e.value[v].astype(np.float64)
        self.visits = np.zeros(len(self.logits))
        self.child: dict[int, Chance] = {}
        self.update()

    def q(self) -> np.ndarray:
        after = self.leaf.copy()
        for i, c in self.child.items():
            after[i] = c.value
        return self.reward + self.gamma * after

    def improved(self) -> np.ndarray:
        return self.logits + sigma(normalize(self.q()), self.visits.max())

    def update(self) -> None:
        self.value = float(softmax(self.improved()) @ self.q())

    def request(self, j: int) -> Request:
        r = self.e.request
        c = int(self.e.cleared[j])
        return Request(
            rows_to_board(self.e.rows[j]), level_after(r.level, r.lines, c), r.lines + c,
            self.nxt, r.timeline, tuple(range(7)),
        )  # fmt: skip


class Chance:
    def __init__(self, piece: int, e: Expansion | None, gamma: float):
        self.probs = TRANSITION[piece]
        self.decisions = [Decision(e, p, gamma) for p in range(7)] if e else []
        self.visits = np.zeros(7)
        self.update()

    def update(self) -> None:
        if self.decisions:
            self.value = float(self.probs @ [d.value for d in self.decisions])
        else:
            self.value = 0.0  # the piece cannot be placed: top-out, no further reward


def pick(prior: np.ndarray, visits: np.ndarray) -> int:
    return int(np.argmax(prior - visits / (1 + visits.sum())))


def simulate(root: Decision, a: int, gamma: float):
    """One simulation from root child `a`: descend to an unexpanded afterstate, expand it,
    update values along the path."""
    path, node, j = [], root, a
    while True:
        node.visits[j] += 1
        path.append(node)
        c = node.child.get(j)
        if c is None:
            e = yield node.request(j)
            node.child[j] = Chance(node.nxt, e, gamma)
            break
        if not c.decisions:
            break
        p = pick(c.probs, c.visits)
        c.visits[p] += 1
        path.append(c)
        node = c.decisions[p]
        j = pick(softmax(node.improved()), node.visits)
    for n in reversed(path):
        n.update()


def search(req: Request, sims: int, m: int, gamma: float, gumbel: np.ndarray | None = None):
    """Generator: yields Requests, receives Expansions (None = no legal placement), returns a
    Result (None when the root has no legal placement). gumbel: noise per root placement
    (None = 0, i.e. deterministic play); it must have one entry per root placement."""
    e = yield req
    if e is None:
        return None
    root = Decision(e, 0, gamma)
    base = root.logits + (0 if gumbel is None else gumbel[: len(root.logits)])
    cands = np.argsort(-base, kind="stable")[: max(1, min(m, len(base)))]
    phases = math.ceil(math.log2(len(cands))) if sims else 0
    used = 0
    for _ in range(phases):
        per = max(1, sims // (phases * len(cands)))
        for _ in range(per):
            for a in cands:
                yield from simulate(root, int(a), gamma)
                used += 1
        score = base[cands] + sigma(normalize(root.q()), root.visits.max())[cands]
        cands = cands[np.argsort(-score, kind="stable")[: math.ceil(len(cands) / 2)]]
    choice = int(cands[0])
    q = root.q()
    after = root.child[choice].value if choice in root.child else root.leaf[choice]
    return Result(
        choice, e.keys[choice], softmax(root.logits + sigma(normalize(q), root.visits.max())),
        q, root.value, float(after), used, e,
    )  # fmt: skip


def drive(gens, evaluate, concurrency: int):
    """Run generators (yielding Requests) `concurrency` at a time, batching their requests
    through evaluate(list[Request]) -> list[Expansion | None]. Yields (index, return value)
    as each finishes."""
    gens = iter(enumerate(gens))
    active: dict[int, tuple] = {}

    def start():
        for i, g in gens:
            try:
                active[i] = (g, next(g))
                return
            except StopIteration as s:
                done.append((i, s.value))

    done: list = []
    for _ in range(concurrency):
        start()
    while active or done:
        yield from done
        done.clear()
        if not active:
            break
        items = list(active.items())
        answers = evaluate([r for _, (_, r) in items])
        for (i, (g, _)), ans in zip(items, answers, strict=True):
            try:
                active[i] = (g, g.send(ans))
            except StopIteration as s:
                del active[i]
                done.append((i, s.value))
                start()
