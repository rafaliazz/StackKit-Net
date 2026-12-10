"""StackRabbit's NES rules in-process: ctypes over engine_drivers/physics.cpp (physics.dll).

States (GAME_STATE) and placements (opaque bytes) are the engine's own structs, so a state
carries exactly what the engine tracks (incremental holes included). Every call takes a batch;
`list_placements` splits big batches over threads (the library call releases the GIL).

Modes: ROOT (root timeline and context: the searched pairs), LEARNED (the state's gravity
timeline, root context: learned rollout steps), SR (StackRabbit's own context per state, and its
pickLockPlacement choice).
"""

from __future__ import annotations

import ctypes
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LIB = "physics.dll" if sys.platform == "win32" else "libphysics.so"
ROOT, LEARNED, SR = 0, 1, 2
GAME_STATE = np.dtype([("board", "<u4", 20), ("surface", "<i4", 10), ("true_holes", "<i4"),
                       ("partial_holes", "<f4"), ("lines", "<i4"), ("level", "<i4")])  # fmt: skip
P = ctypes.c_void_p


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(P)


class Physics:
    """The loaded library. Thread-safe (the engine functions keep no state between calls)."""

    THREADS = 8
    MIN_SPLIT = 256  # states per thread at least

    def __init__(self, path=None):
        path = path or _default_path()
        self.lib = ctypes.CDLL(str(path))
        sizes = np.zeros(3, np.int32)
        self.lib.sk_sizes(_ptr(sizes))
        self.root_size, state_size, self.placement_size = map(int, sizes)
        if state_size != GAME_STATE.itemsize:
            raise RuntimeError(
                f"{path}: GameState is {state_size} bytes, expected {GAME_STATE.itemsize}"
            )
        self.lib.sk_list.restype = ctypes.c_longlong
        self.lib.sk_list.argtypes = [ctypes.c_int, P, P, P, ctypes.c_int, ctypes.c_longlong] + [
            P
        ] * 9
        self.lib.sk_advance.argtypes = [ctypes.c_int, P, P, P, ctypes.c_int, P, P]
        self.lib.sk_root.argtypes = [P, P, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_char_p, P]  # fmt: skip
        self.pool = ThreadPoolExecutor(self.THREADS)

    def root(self, board: str, level: int, lines: int, timeline: str):
        """-> (root bytes, its address, the root state [1], deathCoef)."""
        r = np.zeros(self.root_size, np.uint8)
        s = np.zeros(1, GAME_STATE)
        death = np.zeros(1, np.float32)
        if self.lib.sk_root(_ptr(r), _ptr(s), board.encode(), level, lines, timeline.encode(),
                            _ptr(death)):  # fmt: skip
            raise ValueError(f"bad position: {board!r} {timeline!r}")
        return r, r.ctypes.data, s, float(death[0])

    def _list(self, roots, states, pieces, mode, cap):
        n = len(states)
        out = {"count": np.zeros(n, np.int32), "death": np.zeros(n, np.float32),
               "choice": np.zeros(n, np.int32),
               "placement": np.zeros((cap, self.placement_size), np.uint8),
               "key": np.zeros((cap, 3), np.int8), "after": np.zeros((cap, 20), np.uint16),
               "cleared": np.zeros(cap, np.uint8), "piece": np.zeros((cap, 4), np.uint16),
               "dt": np.zeros((cap, 9), np.float32)}  # fmt: skip
        names = ("count", "death", "choice", "placement", "key", "after", "cleared", "piece", "dt")
        total = self.lib.sk_list(n, _ptr(roots), _ptr(states), _ptr(pieces), mode, cap,
                                 *(_ptr(out[k]) for k in names))  # fmt: skip
        if total < 0:
            return None
        for k in names[3:]:
            out[k] = out[k][:total]
        return out

    def list_placements(self, roots, states, pieces, mode: int) -> dict:
        """Legal placements of pieces[i] on states[i]: per state "count", "death" (deathCoef of
        its context), "choice" (SR: pickLockPlacement's index, else -1); per placement (in state
        order) "placement", "key" (rotation, x, y), "after" (20 rows after clears), "cleared",
        "piece" (4 rows from y), "dt" (9 D-T features). roots: uint64 root address per state."""
        roots = np.ascontiguousarray(roots, np.uint64)
        states = np.ascontiguousarray(states, GAME_STATE)
        pieces = np.ascontiguousarray(pieces, np.int32)
        n = len(states)
        k = max(1, min(self.THREADS, n // self.MIN_SPLIT))
        cuts = [n * t // k for t in range(k + 1)]

        def part(t):
            a, b = cuts[t], cuts[t + 1]
            cap = 64 * (b - a) + 64
            while (r := self._list(roots[a:b], states[a:b], pieces[a:b], mode, cap)) is None:
                cap *= 4
            return r

        parts = list(self.pool.map(part, range(k))) if k > 1 else [part(0)]
        return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}

    def advance(self, roots, states, placements, mode: int):
        """-> (states after the placements [n], line-clear rewards float32 [n])."""
        roots = np.ascontiguousarray(roots, np.uint64)
        states = np.ascontiguousarray(states, GAME_STATE)
        placements = np.ascontiguousarray(placements, np.uint8)
        n = len(states)
        nxt, reward = np.zeros(n, GAME_STATE), np.zeros(n, np.float32)
        self.lib.sk_advance(n, _ptr(roots), _ptr(states), _ptr(placements), mode, _ptr(nxt),
                            _ptr(reward))  # fmt: skip
        return nxt, reward


def _default_path():
    from stackkit_net.engine import engine_dir

    return engine_dir() / "build" / LIB


def available() -> bool:
    return _default_path().exists()
