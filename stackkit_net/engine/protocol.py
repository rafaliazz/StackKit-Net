"""StackRabbit's request and board formats (docs/engine_endpoints.md, formatting.hpp)."""

from __future__ import annotations

PIECES = "IOLJTSZ"  # StackRabbit piece indices
AGGRESSION = ("safe", "aggro", "hyper")
INITIAL_X = 3  # spawn x; spawn y per piece index (types.hpp, tetrominoes.hpp)
INITIAL_Y = (-2, -1, -1, -1, -1, -1, -1)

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


def encode_board(board: str) -> str:
    """200-char 0/1 board (row 0 = top) -> StackRabbit's compressed form (decode_board's inverse:
    leading empty rows, 5-bit char pairs per row, trailing right-well rows)."""
    rows = [board[i : i + 10] for i in range(0, 200, 10)]
    empty = next((i for i, r in enumerate(rows) if "1" in r), 20)
    well = 0
    while well < 20 - empty and rows[19 - well] == "1" * 9 + "0":
        well += 1
    middle = "".join(
        BOARD_ENCODING[int(r, 2) >> 5] + BOARD_ENCODING[int(r, 2) & 31]
        for r in rows[empty : 20 - well]
    )
    return f"{empty},{middle},{well}"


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
