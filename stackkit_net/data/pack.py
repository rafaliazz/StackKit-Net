"""Pack labelled positions into compact arrays for GPU training (incremental).

Every rated placement becomes a candidate: its resulting board (from the engine's afterstates
driver, bit-packed to 25 bytes), lines cleared, Dellacherie-Thiery features and float16 rating.
Positions point at their candidates through `ncand` (offsets = cumsum). Records without ratings
(terminal or `hard`) are skipped, and so is any record whose board, level and pieces match one of
StackRabbit's benchmark positions (leakage check, task 2.4; counted as "benchmark").

Output dir: chunk-NNNNN.npz files plus manifest.json (records consumed per source shard), so a
rerun packs only records added since, and shards still being written are safe to read.
Each run appends its stats to pack-log.jsonl. `depth0` holds StackRabbit's depth-0 rating of each
candidate (eval only, label_batch with no playouts). --until MANIFEST caps the records taken per
shard at another packed dir's counts, to rebuild a frozen snapshot.

Usage: python -m stackkit_net.data.pack SRC DST     (SRC = a generate.py dataset dir)
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import islice
from pathlib import Path

import numpy as np

from stackkit_net.data.generate import read_jsonl
from stackkit_net.engine import Afterstates, LabelBatch, decode_board, depth0_ratings, engine_dir

DT_NAMES = (
    "landing_height",
    "eroded_cells",
    "row_transitions",
    "col_transitions",
    "holes",
    "cum_wells",
    "hole_depth",
    "rows_with_holes",
    "max_height",
)
COLS = 9 - np.arange(10)  # bit of each column in a 10-bit row
BENCHMARKS = ("benchmark_positions.jsonl", "hard_benchmark_positions.jsonl")
POS_FIELDS = ("seed", "move", "level", "lines", "cur", "next", "tlen", "height", "ncand", "round")


def cells(rows: np.ndarray) -> np.ndarray:
    """[..., 20] 10-bit rows -> [..., 20, 10] uint8 cells."""
    return ((rows[..., None] >> COLS) & 1).astype(np.uint8)


def board_rows(board: str) -> np.ndarray:
    return np.array([int(board[r * 10 : r * 10 + 10], 2) for r in range(20)], dtype=np.int64)


def max_height(a: np.ndarray) -> np.ndarray:
    """[n, 20, 10] cells -> [n] height of the tallest column."""
    filled = a.any(axis=2)
    return np.where(filled.any(axis=1), 20 - filled.argmax(axis=1), 0)


def dt_features(after: np.ndarray, piece: np.ndarray, y: np.ndarray, before: np.ndarray):
    """Dellacherie-Thiery features (DT_NAMES order) for n placements on one input board.

    after: [n, 20] rows after clear; piece: [n, 4] piece rows from y; y: [n]; before: [20] rows,
    or [n, 20] for one input board per placement.
    """
    a = cells(after).astype(bool)
    n = len(a)
    rows = y[:, None] + np.arange(4)
    inside = (rows >= 0) & (rows < 20)
    pcnt = np.where(inside, cells(piece).sum(axis=2), 0)  # piece cells per piece row
    landing = 20 - (pcnt * rows).sum(axis=1) / np.maximum(pcnt.sum(axis=1), 1)
    before = np.broadcast_to(before, (n, 20))
    full = inside & ((np.take_along_axis(before, np.clip(rows, 0, 19), 1) | piece) == 1023)
    eroded = full.sum(axis=1) * (pcnt * full).sum(axis=1)
    wall = np.ones((n, 20, 1), dtype=bool)
    row_tr = (np.diff(np.concatenate([wall, a, wall], axis=2), axis=2) != 0).sum(axis=(1, 2))
    floor = np.ones((n, 1, 10), dtype=bool)
    col_tr = (np.diff(np.concatenate([a, floor], axis=1), axis=1) != 0).sum(axis=(1, 2))
    above = np.cumsum(a, axis=1) - a  # filled cells above each cell in its column
    hole = ~a & (above > 0)
    left = np.concatenate([wall, a[:, :, :-1]], axis=2)
    right = np.concatenate([a[:, :, 1:], wall], axis=2)
    well = ~a & left & right
    c = np.cumsum(well, axis=1)
    run = c - np.maximum.accumulate(np.where(well, 0, c), axis=1)  # depth within each well
    wells = run.sum(axis=(1, 2))  # each well of depth d adds 1 + 2 + ... + d
    return np.stack(
        [
            landing,
            eroded,
            row_tr,
            col_tr,
            hole.sum(axis=(1, 2)),
            wells,
            (above * hole).sum(axis=(1, 2)),
            hole.any(axis=2).sum(axis=1),
            max_height(a),
        ],
        axis=1,
    ).astype(np.float32)


def candidates(position: dict, placements: list) -> dict:
    """Arrays for every placement of one position (engine order): keys, bits, cleared, dt."""
    after = np.array([p[2] for p in placements], dtype=np.int64)
    piece = np.array([p[3] for p in placements], dtype=np.int64)
    y = np.array([int(p[0].split("|")[2]) for p in placements])
    return {
        "keys": [p[0] for p in placements],
        "bits": np.packbits(cells(after).reshape(len(after), 200), axis=1),
        "cleared": np.array([p[1] for p in placements], dtype=np.uint8),
        "dt": dt_features(after, piece, y, board_rows(position["board"])),
    }


def position_key(board: str, level: int, cur: int, nxt: int) -> tuple:
    return board, level, cur, nxt


def benchmark_keys(root: Path | None = None) -> set:
    """Keys of StackRabbit's standard and hard benchmark positions (the oracle sets' boards)."""
    keys = set()
    for name in BENCHMARKS:
        for line in open((root or engine_dir()) / "src" / "benchmark" / "data" / name):
            r = json.loads(line)
            if "board" in r:
                keys.add(
                    position_key(
                        decode_board(r["board"]), r["level"], r["curPiece"], r["nextPiece"]
                    )
                )
    return keys


def pack_records(records, af: Afterstates, banned=frozenset(), lb=None) -> tuple[dict, dict]:
    """Records -> (arrays, stats). Candidates = rated placements, in engine order.
    Records whose position_key is in `banned` (benchmark positions) are left out.
    With a LabelBatch `lb`, adds `depth0` per candidate."""
    pos = {k: [] for k in POS_FIELDS}
    cand = {"bits": [], "cleared": [], "dt": [], "rating": []} | ({"depth0": []} if lb else {})
    stats = {"records": 0, "skipped": 0, "benchmark": 0, "unrated": 0, "missing": 0}
    for r in records:
        stats["records"] += 1
        if not r["ratings"]:
            stats["skipped"] += 1
            continue
        if position_key(r["board"], r["level"], r["curPiece"], r["nextPiece"]) in banned:
            stats["benchmark"] += 1
            continue
        placements = af(r["board"], r["level"], r["lines"], r["curPiece"], r["timeline"])
        keys = [p[0] for p in placements]
        stats["missing"] += len(set(r["ratings"]) - set(keys))  # rated but not enumerated
        rated = [p for p in placements if p[0] in r["ratings"]]
        stats["unrated"] += len(placements) - len(rated)
        if not rated:
            stats["skipped"] += 1
            continue
        c = candidates(r, rated)
        cand["bits"].append(c["bits"])
        cand["cleared"].append(c["cleared"])
        cand["dt"].append(c["dt"])
        cand["rating"].append(np.array([r["ratings"][k] for k in c["keys"]], dtype=np.float16))
        if lb:
            d0 = depth0_ratings(lb, *(r[k] for k in ("board", "level", "lines")),
                                r["curPiece"], r["nextPiece"], r["timeline"])  # fmt: skip
            cand["depth0"].append(np.array([d0[k] for k in c["keys"]], dtype=np.float16))
        values = (r["seed"], r["move"], r["level"], r["lines"], r["curPiece"], r["nextPiece"])
        for k, v in zip(POS_FIELDS, values, strict=False):
            pos[k].append(v)
        pos["tlen"].append(len(r["timeline"]))
        pos["height"].append(max_height(cells(board_rows(r["board"]))[None])[0])
        pos["ncand"].append(len(rated))
        pos["round"].append(r.get("dagger_round", 0))  # 0 = teacher games
    dtypes = dict(
        seed=np.int64, move=np.int32, level=np.uint8, lines=np.int16, cur=np.int8, next=np.int8,
        tlen=np.int8, height=np.uint8, ncand=np.uint8, round=np.uint8,
    )  # fmt: skip
    arrays = {k: np.array(v, dtype=dtypes[k]) for k, v in pos.items()}
    for k, v in cand.items():
        arrays[k] = np.concatenate(v) if v else np.zeros((0,), dtype=np.float32)
    arrays["dt"] = arrays["dt"].astype(np.float16)
    return arrays, stats


def pack(src: Path, dst: Path, until: dict | None = None) -> dict:
    """Pack records of src not yet in dst (at most until[shard] per shard). Returns stats."""
    dst.mkdir(parents=True, exist_ok=True)
    mpath = dst / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    total = {"records": 0, "skipped": 0, "benchmark": 0, "unrated": 0, "missing": 0}
    total["positions"] = 0
    banned = benchmark_keys()
    with Afterstates() as af, LabelBatch() as lb:
        for shard in sorted(src.glob("labels-*.jsonl.gz")):
            done = manifest.get(shard.name, 0)
            stop = until.get(shard.name, 0) if until is not None else None
            records = list(islice(read_jsonl(shard), done, stop))
            if not records:
                continue
            arrays, stats = pack_records(records, af, banned, lb)
            if len(arrays["ncand"]):
                np.savez(dst / f"chunk-{len(list(dst.glob('chunk-*.npz'))):05d}.npz", **arrays)
            manifest[shard.name] = done + len(records)
            tmp = mpath.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, indent=1) + "\n")
            tmp.replace(mpath)  # chunk first, then manifest: a kill never loses or repeats
            for k, v in stats.items():
                total[k] += v
            total["positions"] += len(arrays["ncand"])
    return total


def load(*dsts: Path) -> dict:
    """All chunks of one or more packed dirs (e.g. teacher data plus DAgger rounds)
    concatenated, plus `off` (first candidate of each position). Chunks packed before rounds
    existed get round 0. Refuses dirs that share a game seed, so the by-seed split stays by game.
    Reads one array at a time across chunks, so host RAM peaks at the result plus one array's
    chunks (not all chunks plus the result: ~2x the packed size, 1M positions ~ 1.1 GB)."""
    paths, seen = [], set()
    for dst in dsts:
        own = sorted(Path(dst).glob("chunk-*.npz"))
        if not own:
            raise FileNotFoundError(f"no packed chunks in {dst}")
        seeds = set(np.concatenate([_array(p, "seed") for p in own]).tolist())
        if shared := seeds & seen:
            raise ValueError(f"{dst} shares {len(shared)} game seeds with earlier dirs")
        seen |= seeds
        paths += own
    names = []
    for p in paths:
        with np.load(p) as z:
            names.append(list(dict.fromkeys([*z.files, "round"])))
    keys = set.intersection(*map(set, names))  # e.g. depth0 only if every dir has it
    data = {k: np.concatenate([_array(p, k) for p in paths]) for k in names[0] if k in keys}
    data["off"] = np.concatenate([[0], np.cumsum(data["ncand"], dtype=np.int64)[:-1]])
    return data


def _array(path: Path, key: str) -> np.ndarray:
    """One array of a chunk; `round` defaults to 0 (chunks packed before rounds existed)."""
    with np.load(path) as z:
        if key == "round" and key not in z.files:
            return np.zeros(len(z["ncand"]), dtype=np.uint8)
        return z[key]


def is_val(seed, frac: float = 0.05):
    """Split by game seed (stable hash), so no game spans train and val."""
    h = (np.asarray(seed, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    return h % np.uint64(10_000) < np.uint64(round(frac * 10_000))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--until", type=Path, help="manifest.json capping records per shard")
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    stats = pack(a.src, a.dst, json.loads(a.until.read_text()) if a.until else None)
    stats |= {"seconds": round(time.monotonic() - t0, 1), "at": time.strftime("%Y-%m-%d %H:%M %z")}
    stats["src"] = str(a.src.resolve())
    with open(a.dst / "pack-log.jsonl", "a") as f:
        f.write(json.dumps(stats) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
