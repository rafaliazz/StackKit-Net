import re

import numpy as np
import pytest
import torch

from stackkit_net.engine import engine_dir
from stackkit_net.nn import model as M
from stackkit_net.nn import search as S

EMPTY = "0" * 200


def test_transition_rows_sum_to_one():
    assert np.allclose(S.TRANSITION.sum(1), 1)
    assert all(sum(r) == 64 for r in S.TABLE_64)
    assert S.TRANSITION[0, 0] == 2 / 64  # I after I is the rare repeat
    assert S.TRANSITION[4, 3] == 10 / 64 and S.TRANSITION[4, 6] == 12 / 64  # T -> J, T -> Z


@pytest.mark.engine
def test_transition_table_matches_engine_source():
    src = (engine_dir() / "src" / "backend" / "piece_rng.cpp").read_text()

    def ints(name):
        body = re.search(name + r"[^=]*=\s*\{(.*?)\};", src, re.S).group(1)
        return [int(x) for x in re.findall(r"\d+", body)]

    assert ints("transitionProbability") == [x for r in S.TABLE_64 for x in r]
    assert tuple(ints("pieceIndexToTableIndex")) == S.PIECE_TO_TABLE
    assert tuple(ints("tableIndexToPieceIndex")) == S.TABLE_TO_PIECE


def test_level_after():
    assert S.level_after(18, 120, 4) == 18  # before the transition
    assert S.level_after(18, 128, 2) == 19
    assert S.level_after(19, 138, 1) == 19
    assert S.level_after(19, 139, 1) == 20
    assert S.level_after(29, 195, 4) == 29


def test_backup_chance_weighting_and_terminal():
    v = np.zeros((7, 3))
    v[:, 0] = 5  # kept 0: one afterstate worth 5 whatever comes next
    v[0, 1] = 100  # kept 1: worth 100 only if an I follows, else max(0, -1) = 0
    v[:, 2] = -1
    groups = np.array([0, 1, 1])
    s = S.backup(v, groups, 3, nxt=4)  # kept 2 has no afterstate -> terminal
    assert s[0] == pytest.approx(5) and s[1] == pytest.approx(100 * 10 / 64)
    assert s[2] == S.TERMINAL


class Fake(S.Search):
    """Search without the engine or network: root logits fixed, afterstates per root board,
    V(b | p) read from a table indexed by b's lines-cleared count."""

    def __init__(self, k, after, vtable, reward=False):
        self.k, self.after, self.vtable, self.reward = k, after, vtable, reward
        self.engine = lambda board, level, lines, cur, tl: self.after[board]

    def values(self, bits, cleared, dt, level, lines, tlen):
        return np.array([self.vtable[c] for c in cleared]).T


@pytest.fixture
def root(monkeypatch):
    rows = [[0] * 19 + [i] for i in range(4)]  # four distinct root afterstates
    placements = [(f"0|{i}|0", 0, rows[i], [0] * 4) for i in range(4)]
    logits = np.array([3.0, 2.0, 1.0, 0.0])

    def evaluate(self, position, pl, d0=None):
        return [p[0] for p in pl], logits, np.zeros(4)

    monkeypatch.setattr(M.Agent, "evaluate", evaluate)
    boards = [S.rows_to_board(r) for r in rows]
    b = ("0|0|0", 0, [0] * 20, [0] * 4)
    after = {
        boards[0]: [b],  # cleared 0: worth 5
        boards[1]: [b[:1] + (1,) + b[2:], b[:1] + (2,) + b[2:]],  # 100 only after an I
        boards[2]: [],  # next piece cannot be placed
        boards[3]: [b[:1] + (3,) + b[2:]],  # best of all, but outside the top-k
    }
    vtable = {0: [5] * 7, 1: [100] + [0] * 6, 2: [-1] * 7, 3: [1000] * 7}
    return placements, after, vtable


def test_rerank_is_limited_to_top_k_and_weighted_by_chance(root):
    placements, after, vtable = root
    pos = {"board": EMPTY, "level": 18, "lines": 0, "cur_piece": 2, "timeline": "X....."}
    for nxt, best in ((0, "0|0|0"), (4, "0|1|0")):  # P(I | I) = 2/64, P(I | T) = 10/64
        keys, scores, _ = Fake(3, after, vtable).evaluate(pos | {"next_piece": nxt}, placements)
        order = [keys[i] for i in np.argsort(-scores)]
        assert order[0] == best
        assert order[2:] == ["0|2|0", "0|3|0"]  # terminal, then outside the top-k
    keys, scores, _ = Fake(1, after, vtable).evaluate(pos | {"next_piece": 4}, placements)
    assert keys[int(np.argmax(scores))] == "0|0|0"  # k = 1 is the policy's argmax


def test_root_reward_counts_the_kept_placements_own_line_clears(root):
    placements, after, vtable = root
    placements = [placements[0], placements[1][:1] + (4,) + placements[1][2:], *placements[2:]]
    pos = {"board": EMPTY, "level": 18, "lines": 0, "cur_piece": 2, "next_piece": 0}
    pos |= {"timeline": "X....."}
    for reward, best in ((False, "0|0|0"), (True, "0|1|0")):  # 3.125 + 50 (tetris) > 5
        keys, scores, _ = Fake(3, after, vtable, reward).evaluate(pos, placements)
        assert keys[int(np.argmax(scores))] == best
        assert scores[2] < -1e5  # terminal stays terminal


@pytest.mark.engine
def test_reward_constants_match_engine_source():
    src = engine_dir() / "src" / "backend" / "params.hpp"
    text = src.read_text()
    main = text[text.index("MAIN_WEIGHTS") :]
    assert float(re.search(r"tetrisCoef= \*/ (-?[\d.]+)", main).group(1)) == S.TETRIS_REWARD
    assert float(re.search(r"case SAFE:\s*return (-?\d+)", text).group(1)) == S.BURN_PER_LINE


@pytest.mark.engine
def test_search_picks_a_legal_placement_and_k1_is_the_policy(tmp_path):
    torch.manual_seed(0)
    M.save(M.Net(channels=8, blocks=1, bins=16), tmp_path / "m.pt")
    board = "0" * 150 + "1111111100" * 3 + "1111111110" * 2
    pos = {"board": board, "level": 18, "lines": 7, "cur_piece": 4, "next_piece": 0}
    policy, k1, k5 = M.Agent(tmp_path / "m.pt"), S.Search(tmp_path / "m.pt", 1), None
    try:
        k5 = S.Search(tmp_path / "m.pt", 5)
        for tl in ("X.....", "X..."):
            p = pos | {"timeline": tl}
            legal = {pl[0] for pl in policy.placements(p)}
            ref = policy.score(p)
            assert set(k5.score(p)) == legal
            assert max(k5.score(p), key=k5.score(p).get) in legal
            assert max(k1.score(p), key=k1.score(p).get) == max(ref, key=ref.get)
    finally:
        for a in (policy, k1, k5):
            if a:
                a.close()
