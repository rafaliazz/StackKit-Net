"""HTTP client for StackRabbit's live_game_server (/get-move-ab-test, /precompute-sync)."""

from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.error
import urllib.request

from stackkit_net.engine.build import EngineError, binary
from stackkit_net.engine.protocol import INITIAL_X, INITIAL_Y, encode_request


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
