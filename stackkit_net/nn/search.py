"""Optional search wrapper (task 4.4, move-policy spec): re-rank the policy's top-k placements
with a shallow expectimax over the next piece, using the value head.

For position s (current piece c, known next piece n): keep the k placements a of c with the
highest policy logits; for each, list every placement b of n on the board after a (engine
afterstates driver); the piece after n is a chance node over StackRabbit's piece-transition
probabilities P(p | n):

    score(a) = sum_p P(p | n) * max_b V(b | next piece p)

The argmax over the kept a is the move. A kept a after which n has no placement scores
TERMINAL; placements outside the top-k score below every kept one, in policy order, so the
wrapper only re-ranks the top-k. With k = 1 it is the policy's argmax.

Same interface as model.Agent (score, evaluate, placements, close), so the oracle benchmark,
games and the latency benchmark take it unchanged. It is a separate mode: label its results.
"""

from __future__ import annotations

import numpy as np
import torch

from stackkit_net.data.pack import candidates
from stackkit_net.nn.model import Agent, Net, candidate_features, unpack_boards

# StackRabbit's piece-transition table, verbatim from src/backend/piece_rng.cpp at the pin:
# rows/cols in T J Z O S L I order, entries in 64ths; piece indices are I O L J T S Z.
TABLE_64 = (
    (2, 10, 12, 10, 10, 10, 10),
    (12, 2, 10, 10, 10, 10, 10),
    (10, 12, 2, 10, 10, 10, 10),
    (10, 10, 10, 4, 10, 10, 10),
    (10, 10, 10, 10, 4, 10, 10),
    (12, 10, 10, 10, 10, 2, 10),
    (10, 10, 10, 10, 12, 10, 2),
)
PIECE_TO_TABLE = (6, 3, 5, 1, 0, 4, 2)  # pieceIndexToTableIndex
TABLE_TO_PIECE = (4, 3, 6, 1, 5, 2, 0)  # tableIndexToPieceIndex
# TRANSITION[n, p] = P(next piece p | piece n), piece-index order
TRANSITION = np.zeros((7, 7))
for _n in range(7):
    for _i, _p in enumerate(TABLE_TO_PIECE):
        TRANSITION[_n, _p] = TABLE_64[PIECE_TO_TABLE[_n]][_i] / 64

# StackRabbit's own reward for the root placement's line clears (eval.cpp getLineClearFactor
# with MAIN_WEIGHTS tetrisCoef and the "safe" aggression burnCoef, params.hpp; LINEOUT mode
# ignored). The teacher's ratings, and so V(b), include b's reward but not a's.
TETRIS_REWARD, BURN_PER_LINE = 50.0, -9.0
TERMINAL = -1e6  # a kept placement after which the next piece cannot be placed
OUTSIDE = -1e9  # offset for placements outside the top-k (keeps their policy order)


def level_after(level: int, lines: int, cleared: int) -> int:
    """StackRabbit's getLevelAfterLineClears (src/backend/utils.hpp at the pin), verbatim."""
    # ponytail: mirrored, not called; the afterstates driver does not report the new level
    if level == 18 and lines < 126:
        return 18
    if level == 19 and lines < 136:
        return 19
    if level == 29 and lines < 196:
        return 29
    return level + 1 if lines % 10 + cleared >= 10 else level


def rows_to_board(rows) -> str:
    """20 10-bit rows (bit 9 = column 0) -> 200-char 0/1 board."""
    return "".join(f"{r & 1023:010b}" for r in rows)


def backup(values: np.ndarray, groups: np.ndarray, k: int, nxt: int) -> np.ndarray:
    """values [7, M] (V of afterstate b given next piece p), groups [M] (kept index of b's
    parent) -> score per kept placement [k]: E_p[max_b V]. TERMINAL where a has no b."""
    best = np.full((7, k), -np.inf)
    np.maximum.at(best.T, groups, values.T)
    score = TRANSITION[nxt] @ np.where(np.isinf(best), 0, best)
    return np.where(np.isinf(best[0]), TERMINAL, score)


class Search(Agent):
    """model.Agent plus the expectimax re-ranking of its top-k placements."""

    def __init__(self, checkpoint, k: int = 5, device: str = "cpu", reward: bool = False):
        """reward: add the root placement's own line-clear reward to its backed-up score
        (mode "search-reward-kK"); off = the plain E_p[max_b V] backup ("search-kK")."""
        super().__init__(checkpoint, device)
        if not isinstance(self.model, Net) or self.model.depth0:
            raise ValueError("search needs a Net with a value head and no depth-0 input")
        self.k, self.reward = k, reward

    @torch.inference_mode()
    def evaluate(self, position: dict, placements: list, d0=None):
        """-> (keys, re-ranked scores, policy values); the argmax of the scores is the move."""
        keys, logits, values = super().evaluate(position, placements, d0)
        if len(keys) < 2:
            return keys, logits, values
        kept = np.argsort(-logits, kind="stable")[: self.k]
        p, n = position, position["next_piece"]
        bits, cleared, dt, lv, ln, groups = [], [], [], [], [], []
        for j, i in enumerate(kept):
            _, c, rows, _ = placements[i]
            board = rows_to_board(rows)
            level, lines = level_after(p["level"], p["lines"], c), p["lines"] + c
            after = self.engine(board, level, lines, n, p["timeline"])
            if not after:
                continue
            cand = candidates({"board": board}, after)
            bits.append(cand["bits"])
            cleared.append(cand["cleared"])
            dt.append(cand["dt"])
            m = len(after)
            lv += [level] * m
            ln += [lines] * m
            groups += [j] * m
        k = len(kept)
        if groups:
            v = self.values(np.concatenate(bits), np.concatenate(cleared),
                            np.concatenate(dt), lv, ln, len(p["timeline"]))  # fmt: skip
            score = backup(v, np.array(groups), k, n)
            if self.reward:
                c = np.array([placements[i][1] for i in kept])
                r = np.where(c == 4, TETRIS_REWARD, BURN_PER_LINE * c)
                score = np.where(score == TERMINAL, TERMINAL, score + r)
        else:
            score = np.full(k, TERMINAL)
        out = logits.astype(np.float64) + OUTSIDE
        out[kept] = score + 1e-6 * logits[kept]  # policy breaks exact ties
        return keys, out, values

    def values(self, bits, cleared, dt, level, lines, tlen) -> np.ndarray:
        """V(b | next piece p) for every afterstate b and each of the 7 pieces -> [7, M].
        One trunk pass for all b; the heads run on the 7 next-piece variants."""
        dev, m = self.device, len(bits)
        pooled = self.model.pooled(unpack_boards(torch.as_tensor(bits, device=dev)))
        lt = torch.as_tensor
        cl = lt(cleared, device=dev).long()
        feats = torch.cat([
            candidate_features(torch.full((m,), q, device=dev), lt(level, device=dev),
                               lt(lines, device=dev), torch.full((m,), tlen, device=dev), cl)
            for q in range(7)
        ])  # fmt: skip
        _, vout, _ = self.model.heads(pooled.repeat(7, 1), feats, lt(dt, device=dev).repeat(7, 1))
        return self.model.expected_value(vout).cpu().numpy().reshape(7, m)
