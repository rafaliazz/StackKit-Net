"""Everything that talks to the pinned StackRabbit engine.

- build: the pinned commit, engine dir and stamp check
- protocol: request encoding and board decoding
- server: HTTP client for live_game_server
- drivers: our engine_drivers/ programs (label_batch, afterstates)
- oracle: generate_oracle in Docker
"""

from stackkit_net.engine.build import (
    ENGINE_COMMIT,
    ENGINE_REPO,
    EXE,
    EngineError,
    binary,
    engine_dir,
    stamp_path,
)
from stackkit_net.engine.drivers import Afterstates, LabelBatch, depth0_ratings, label_batch
from stackkit_net.engine.protocol import (
    AGGRESSION,
    BOARD_ENCODING,
    INITIAL_X,
    INITIAL_Y,
    PIECES,
    decode_board,
    encode_board,
    encode_request,
)
from stackkit_net.engine.server import Server

__all__ = [
    "AGGRESSION",
    "BOARD_ENCODING",
    "ENGINE_COMMIT",
    "ENGINE_REPO",
    "EXE",
    "INITIAL_X",
    "INITIAL_Y",
    "PIECES",
    "Afterstates",
    "EngineError",
    "LabelBatch",
    "Server",
    "binary",
    "decode_board",
    "depth0_ratings",
    "encode_board",
    "encode_request",
    "engine_dir",
    "label_batch",
    "stamp_path",
]
