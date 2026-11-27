"""The agent interface shared by the oracle benchmark, games and the model.

An agent is any callable

    score(position: dict) -> dict[str, float]

returning a score per legal first placement, keyed by StackRabbit's lock-position encoding
"rot|x|y" (raw internal x and y, the same keys `engine.label_batch` emits and the oracle
files use). The agent's choice is the argmax (first key wins a tie, as in StackRabbit's
run_agent); an empty dict means "no move". Scores need not be calibrated, only ordered.

`position` has at least:
    board       200-char "0"/"1" string, row-major, row 0 = top (StackRabbit's layout)
    level, lines
    cur_piece, next_piece   StackRabbit piece indices (I O L J T S Z = 0..6)
    timeline    input frame timeline, e.g. "X....."
and may carry extra fields (index, source, ai_mode) an agent must ignore.

An agent may also define `score_many(positions) -> list[dict]` to score a batch in one go;
the benchmark uses it when present.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

from stackkit_net import engine

Agent = Callable[[dict], dict[str, float]]


def choose(scores: dict[str, float]) -> str | None:
    return max(scores, key=scores.get) if scores else None


class StackRabbit:
    """StackRabbit's GET_LOCK_VALUE_LOOKUP through label_batch, one process per batch.

    Depth 0 is eval only. The live config (400 playouts x 6, breadth 12) differs from the
    live server's move on a few positions (see test_label_batch_top_matches_server_move).
    """

    def __init__(self, playout_count: int = 0, playout_length: int = 0, breadth: int = 12):
        self.params = {
            "playout_count": playout_count,
            "playout_length": playout_length,
            "pruning_breadth": breadth,
        }

    def _pipe(self, p: dict) -> str:
        return engine.encode_request(
            p["board"], p["level"], p["lines"], p["cur_piece"], p["next_piece"], p["timeline"],
            **self.params,
        )  # fmt: skip

    def score_many(self, positions: list[dict]) -> list[dict[str, float]]:
        records = engine.label_batch([self._pipe(p) for p in positions])
        for r in records:
            if "error" in r:
                raise engine.EngineError(f"label_batch: {r['error']}")
        return [r["ratings"] for r in records]

    def __call__(self, position: dict) -> dict[str, float]:
        return self.score_many([position])[0]


BUILTIN = {
    "depth0": lambda: StackRabbit(0, 0, 12),
    "live": lambda: StackRabbit(400, 6, 12),
}


def load(spec: str) -> Agent:
    """Agent from a spec: "depth0", "live", "package.module:attr" (an agent), or
    "package.module:attr()" (a zero-arg factory returning one)."""
    if spec in BUILTIN:
        return BUILTIN[spec]()
    module, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"unknown agent {spec!r}: use depth0, live or module:attr")
    obj = getattr(importlib.import_module(module), attr.removesuffix("()"))
    return obj() if attr.endswith("()") else obj
