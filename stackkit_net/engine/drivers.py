"""Clients for our C++ drivers in engine_drivers/ (built against the unmodified engine)."""

from __future__ import annotations

import json
import subprocess

from stackkit_net.engine.build import EngineError, binary
from stackkit_net.engine.protocol import encode_request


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
    """Legal placements and resulting boards from the afterstates driver (engine_drivers/).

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
        self.send(board, level, lines, cur_piece, timeline)
        return self.recv()

    def send(self, board: str, level: int, lines: int, cur_piece: int, timeline: str) -> None:
        """Write one request without waiting, so several processes can work in parallel."""
        if len(board) != 200 or set(board) - {"0", "1"}:
            raise ValueError("board must be 200 characters of 0/1")
        self.proc.stdin.write(f"{board}|{level}|{lines}|{cur_piece}|{timeline}|\n")

    def recv(self) -> list[tuple[str, int, list[int], list[int]]]:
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
