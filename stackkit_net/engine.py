"""Clients for the pinned StackRabbit engine: HTTP server and the label_batch driver.

Engine dir: $STACKKIT_ENGINE_DIR, else <repo>/.engine. Built by scripts/build_engine.py.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ENGINE_COMMIT = "e173f46ef022223f0314264302db43cdb9a31763"
ENGINE_REPO = "https://github.com/GregoryCannon/StackRabbit.git"
EXE = ".exe" if sys.platform == "win32" else ""
PIECES = "IOLJTSZ"  # StackRabbit piece indices
AGGRESSION = ("safe", "aggro", "hyper")
INITIAL_X = 3  # spawn x; spawn y per piece index (types.hpp, tetrominoes.hpp)
INITIAL_Y = (-2, -1, -1, -1, -1, -1, -1)


class EngineError(RuntimeError):
    pass


def engine_dir() -> Path:
    env = os.environ.get("STACKKIT_ENGINE_DIR")
    return Path(env) if env else Path(__file__).resolve().parent.parent / ".engine"


def stamp_path(root: Path | None = None) -> Path:
    return (root or engine_dir()) / "build" / "stackkit_stamp.txt"


def binary(name: str, root: Path | None = None) -> Path:
    """Path to a built engine binary, after checking the stamp matches the pin."""
    root = root or engine_dir()
    stamp = stamp_path(root)
    if not stamp.exists():
        raise EngineError(f"no engine build at {root}; run scripts/build_engine.py")
    built = stamp.read_text().strip()
    if built != ENGINE_COMMIT:
        raise EngineError(
            f"engine at {root} was built from {built}, pinned commit is {ENGINE_COMMIT}"
        )
    path = root / "build" / (name + EXE)
    if not path.exists():
        raise EngineError(f"missing engine binary {path}; run scripts/build_engine.py")
    return path


BOARD_ENCODING = "abcdefghijklmnopqrstuvwxyzABCDEF"  # 5 bits per char (formatting.hpp)


def decode_board(compressed: str) -> str:
    """StackRabbit's compressed board ("emptyRows,rowChars,rightWellRows", as in
    src/benchmark/data/*.jsonl) -> 200-char 0/1 string, row 0 = top."""
    empty, middle, well = compressed.split(",")
    rows = ["0" * 10] * int(empty)
    for i in range(0, len(middle), 2):
        bits = BOARD_ENCODING.index(middle[i]) << 5 | BOARD_ENCODING.index(middle[i + 1])
        rows.append(f"{bits:010b}")
    rows += ["1" * 9 + "0"] * int(well)
    if len(rows) != 20:
        raise ValueError(f"compressed board has {len(rows)} rows: {compressed!r}")
    return "".join(rows)


def encode_request(
    board: str,
    level: int,
    lines: int,
    cur_piece: int,
    next_piece: int,
    timeline: str = "X.....",
    playout_count: int = 0,
    playout_length: int = 0,
    pruning_breadth: int = 12,
    aggression: str = "safe",
    das_charge: int = -1,
    reaction_time: int | None = None,
    delim: str = "|",
) -> str:
    """Pipe string per docs/engine_endpoints.md. Use delim="," for HTTP `p=`.

    board: 200 chars of 0/1, row 0 = top. next_piece -1 = unknown.
    reaction_time: only for precompute requests (then next_piece must be -1).
    """
    if len(board) != 200 or set(board) - {"0", "1"}:
        raise ValueError("board must be 200 characters of 0/1")
    if not 0 <= cur_piece <= 6 or not -1 <= next_piece <= 6:
        raise ValueError(f"bad piece index: cur={cur_piece} next={next_piece}")
    if not timeline or set(timeline) - {"X", "."} or "X" not in timeline:
        raise ValueError(f"bad input timeline: {timeline!r}")
    if aggression not in AGGRESSION:
        raise ValueError(f"bad aggression: {aggression!r}")
    if not -1 <= das_charge <= 16:
        raise ValueError(f"bad DAS charge: {das_charge}")
    fields = [
        board,
        level,
        lines,
        cur_piece,
        next_piece,
        timeline,
        playout_count,
        playout_length,
        pruning_breadth,
        aggression,
        das_charge,
    ]
    if reaction_time is not None:
        fields.append(reaction_time)
    return delim.join(map(str, fields)) + delim


class Server:
    """Runs live_game_server on a local port. Use as a context manager."""

    def __init__(self, port: int | None = None, timeout: float = 30.0):
        if port is None:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
        self.port, self.timeout = port, timeout
        self.base = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> Server:
        exe = binary("live_game_server")
        self.proc = subprocess.Popen(
            [str(exe), str(self.port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        deadline = time.monotonic() + 30  # startup includes a ~1 s speed calibration
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise EngineError(f"live_game_server exited with code {self.proc.returncode}")
            try:
                if self._get("/ping", 1.0) == "pong":
                    return self
            except (OSError, EngineError):
                time.sleep(0.1)
        self.__exit__()
        raise EngineError("live_game_server did not answer /ping within 30 s")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()

    def _get(self, path: str, timeout: float | None = None) -> str:
        try:
            with urllib.request.urlopen(self.base + path, timeout=timeout or self.timeout) as r:
                return r.read().decode()
        except urllib.error.HTTPError as e:
            raise EngineError(f"{path.split('?')[0]} -> HTTP {e.code}: {e.read().decode()}") from e

    def get_move(self, **request) -> dict | None:
        """/get-move-ab-test, main weights. None if no legal move, else {"key": lock position
        "rot|x|y" (as in label ratings), "rot", "x", "y" (relative to spawn), "inputs",
        "board" (after lock), "level", "lines", "das"}."""
        body = self._get("/get-move-ab-test?p=" + encode_request(**request, delim=","))
        if not body.startswith("["):
            raise EngineError(f"get-move-ab-test: {body}")
        formatted = json.loads(body)[1]
        if formatted == "none":
            return None
        pos, inputs, board, level, lines, das = formatted.split("|")
        rot, x, y = map(int, pos.split(","))
        key = f"{rot}|{x + INITIAL_X}|{y + INITIAL_Y[request['cur_piece']]}"
        return {
            "key": key,
            "rot": rot,
            "x": x,
            "y": y,
            "inputs": inputs,
            "board": board,
            "level": int(level),
            "lines": int(lines),
            "das": int(das),
        }

    def precompute_sync(self, **request) -> str:
        """/precompute-sync; request needs next_piece=-1 and reaction_time. Raw text result."""
        return self._get("/precompute-sync?p=" + encode_request(**request, delim=","))


def label_batch(
    pipes: list[str], timeout: float | None = None, sequence_offset: int = 0
) -> list[dict]:
    """GET_LOCK_VALUE_LOOKUP for each pipe string ("|"-delimited) via the label_batch driver.
    sequence_offset > 0 plays out from that row of the canonical piece-sequence batches
    (independent of the default playouts)."""
    exe = binary("label_batch")
    try:
        out = subprocess.run(
            [str(exe), str(sequence_offset)],
            input="\n".join(pipes) + "\n",
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        ).stdout
    except subprocess.TimeoutExpired as e:
        raise EngineError(f"label_batch timed out after {timeout} s") from e
    except subprocess.CalledProcessError as e:
        raise EngineError(f"label_batch exited {e.returncode}: {e.stderr}") from e
    records = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    if len(records) != len(pipes):
        raise EngineError(f"label_batch returned {len(records)} records for {len(pipes)} inputs")
    return records


class Afterstates:
    """Legal placements and resulting boards from the afterstates driver (engine_patches/).

    One long-lived process; call with a position, get [(key "rot|x|y", lines cleared,
    20 rows after clear, 4 piece rows from y)] with 10-bit rows (bit 9 = column 0, row 0 = top).
    Use as a context manager. Not thread-safe.
    """

    def __enter__(self) -> Afterstates:
        self.proc = subprocess.Popen(
            [str(binary("afterstates"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def __exit__(self, *exc) -> None:
        self.proc.stdin.close()
        self.proc.wait()

    def __call__(
        self, board: str, level: int, lines: int, cur_piece: int, timeline: str
    ) -> list[tuple[str, int, list[int], list[int]]]:
        if len(board) != 200 or set(board) - {"0", "1"}:
            raise ValueError("board must be 200 characters of 0/1")
        self.proc.stdin.write(f"{board}|{level}|{lines}|{cur_piece}|{timeline}|\n")
        out = json.loads(self.proc.stdout.readline() or '{"error":"afterstates exited"}')
        if "error" in out:
            raise EngineError(f"afterstates: {out['error']}")
        return [tuple(c) for c in out["c"]]


class LabelBatch:
    """A long-lived label_batch process: call with one pipe string, get its record.
    Use as a context manager. Not thread-safe."""

    def __enter__(self) -> LabelBatch:
        self.proc = subprocess.Popen(
            [str(binary("label_batch"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def __exit__(self, *exc) -> None:
        self.proc.stdin.close()
        self.proc.wait()

    def __call__(self, pipe: str) -> dict:
        self.proc.stdin.write(pipe + "\n")
        r = json.loads(self.proc.stdout.readline() or '{"error":"label_batch exited"}')
        if "error" in r:
            raise EngineError(f"label_batch: {r['error']}")
        return r


def depth0_ratings(lb: LabelBatch, board, level, lines, cur, nxt, timeline) -> dict[str, float]:
    """StackRabbit's depth-0 (eval only, no playouts) rating of every first placement, at full
    breadth, the same key set as the bulk labels."""
    return lb(encode_request(board, level, lines, cur, nxt, timeline, 0, 0, 1156))["ratings"]
