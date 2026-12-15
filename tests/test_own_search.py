import json
from collections import Counter

import numpy as np
import pytest
import torch

from stackkit_net import engine
from stackkit_net.data.pack import candidates, cells
from stackkit_net.engine import decode_board
from stackkit_net.hybrid import HybridLookup, aggregate
from stackkit_net.nn import model as M
from stackkit_net.nn.search import TRANSITION
from stackkit_net.own_search import (
    Driver,
    LinearRollout,
    Nnue2Rollout,
    NnueRollout,
    OwnSearch,
    board_string,
    column_stats,
    export_nnue,
    export_nnue2,
    export_rollout,
    load_nnue,
    load_nnue2,
    load_rollout,
    nnue2_scores,
    nnue_scores,
    position_seed,
    rollout_scores,
    sample_sequences,
    select_pairs,
)


def test_select_pairs_cap_and_breadth():
    joint = [(-0.1 * i, "a", f"a{i}") for i in range(6)] + [
        (-1.0 - i, "b", f"b{i}") for i in range(6)
    ]
    out = select_pairs(joint, breadth=5, cap=3)
    assert [x[1:] for x in out] == [("a", "a0"), ("a", "a1"), ("a", "a2"), ("b", "b0"), ("b", "b1")]
    assert len(select_pairs(joint, breadth=12, cap=3)) == 6


def test_sampler_matches_transition_table():
    n = 40_000
    for nxt in range(7):
        s = sample_sequences(nxt, n, 3, seed=nxt)
        first = np.bincount(s[:, 0], minlength=7) / n
        assert np.abs(first - TRANSITION[nxt]).max() < 0.012
    s = sample_sequences(0, n, 7, seed=1)
    pairs = Counter(zip(s[:, :-1].ravel().tolist(), s[:, 1:].ravel().tolist(), strict=True))
    for a in range(7):
        tot = sum(pairs[(a, b)] for b in range(7))
        freq = np.array([pairs[(a, b)] for b in range(7)]) / tot
        assert np.abs(freq - TRANSITION[a]).max() < 0.015


def test_sampler_is_deterministic_per_position():
    p = {"board": "0" * 200, "level": 18, "lines": 0, "cur_piece": 1, "next_piece": 2,
         "timeline": "X....."}  # fmt: skip
    a = sample_sequences(2, 50, 7, position_seed(p))
    assert (a == sample_sequences(2, 50, 7, position_seed(p))).all()
    q = dict(p, board="0" * 199 + "1")
    assert not (a == sample_sequences(2, 50, 7, position_seed(q))).all()
    assert not (a == sample_sequences(2, 50, 7, position_seed(p, seed=1))).all()


def test_rollout_export_round_trip(tmp_path):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    m = LinearRollout(
        torch.rand(9, generator=g).tolist(), (torch.rand(9, generator=g) + 0.5).tolist()
    )
    with torch.no_grad():
        m.w.normal_(generator=g)
        m.c.normal_(generator=g)
    export_rollout(m.raw(), tmp_path / "w.txt")
    w = load_rollout(tmp_path / "w.txt")
    assert w.shape == (3, 14)
    dt = torch.rand(40, 9, generator=g) * 20
    cleared = torch.randint(0, 5, (40,), generator=g)
    for level in (18, 19, 29):
        bands = torch.full((40,), (level >= 19) + (level >= 29))
        ref = m(dt, cleared, bands).detach().numpy()
        got = rollout_scores(w, dt.numpy(), cleared.numpy(), level)
        # same scores up to one constant per band (normalization offset), so the same argmax
        assert np.allclose(got - got[0], ref - ref[0], atol=1e-3)
        assert got.argmax() == ref.argmax()
    (tmp_path / "bad.txt").write_text("own-rollout nnue 1\n0\n")
    with pytest.raises(ValueError):
        load_rollout(tmp_path / "bad.txt")


# --- engine tests ------------------------------------------------------------------------------


def positions(n):  # as tests/test_hybrid.py
    path = engine.engine_dir() / "src/benchmark/data/benchmark_positions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()[1 : n + 1]]
    return [
        {"board": decode_board(p["board"]), "level": p["level"], "lines": p["lines"],
         "cur_piece": p["curPiece"], "next_piece": p["nextPiece"],
         "timeline": "X....." if i % 2 else "X..."}
        for i, p in enumerate(rows)
    ]  # fmt: skip


def pipe(p, rest, n=400, length=6, breadth=12):
    keys = ("board", "level", "lines", "cur_piece", "next_piece", "timeline")
    return engine.encode_request(*(p[k] for k in keys), n, length, breadth) + rest


def compare_playouts(ours, ref):
    """Walk both records' playouts; -> number of playouts StackRabbit ended early (killscreen
    transition), where our driver played on. Everything else must be identical."""
    leaf_fields = (("reward", 1), ("fe", 1), ("meta", 5), ("rows", 44))
    i = j = early = 0
    for a, b in zip(ours["s"], ref["s"], strict=True):
        if b is None:
            assert a is None
            for f, w in leaf_fields:
                assert ours[f][i * w : (i + 1) * w] == ref[f][j * w : (j + 1) * w], f
        elif a is not None:
            assert a == b  # a death
        else:
            early += 1
        i += a is None
        j += b is None
    return early


@pytest.mark.engine
def test_golden_against_hybrid_lookup_and_label_batch():
    """With StackRabbit's shortlist, playout policy and canonical sequences switched in, the
    driver reproduces hybrid_lookup's records (except playouts StackRabbit stops early at a
    killscreen transition) and, where there are none, label_batch's ratings."""
    ps = positions(30)
    labels = engine.label_batch([pipe(p, "") for p in ps])
    d = Driver()
    exact = 0
    try:
        with HybridLookup() as hl:
            for p, label in zip(ps, labels, strict=True):
                ref = hl(pipe(p, ""))
                ours = d(pipe(p, "sr|sr|canonical|"))
                assert ours["order"] == ref["order"] and ours["pairs"] == ref["pairs"]
                assert ours["n"] == ref["n"]
                if compare_playouts(ours, ref) == 0:
                    exact += 1
                    fe = np.array(ours["fe"], dtype=np.float32)
                    assert aggregate(ours, fe) == label["ratings"]
    finally:
        d.close()
    assert exact >= 25  # the benchmark positions rarely reach a killscreen transition


@pytest.mark.engine
def test_explicit_pairs_round_trip():
    """StackRabbit's shortlist fed back as explicit pairs gives the same playouts; the pair
    reward drops only StackRabbit's duplicate-piece tiebreak (compared when cur != next)."""
    d = Driver()
    try:
        for p in positions(6):
            sr = d(pipe(p, "sr|sr|canonical|"))
            played = [
                (k, s, r) for (k, r, pl), s in zip(sr["pairs"], sr["second"], strict=True) if pl
            ]
            spec = ";".join(f"{k.replace('|', ',')},{s.replace('|', ',')}" for k, s, _ in played)
            ex = d(pipe(p, f"{spec}|sr|canonical|"))
            assert [x[0] for x in ex["pairs"]] == [k for k, _, _ in played]
            assert ex["s"] == sr["s"] and ex["rows"] == sr["rows"] and ex["fe"] == sr["fe"]
            if p["cur_piece"] != p["next_piece"]:
                assert [x[1] for x in ex["pairs"]] == [r for _, _, r in played]
    finally:
        d.close()


def random_weights(path, seed):
    w = np.random.default_rng(seed).normal(size=(3, 14)).astype(np.float32)
    export_rollout(w, path)
    return load_rollout(path)


def random_nnue(path, seed, hidden=8):
    torch.manual_seed(seed)
    m = NnueRollout(hidden)
    export_nnue(m, path)
    return m, load_nnue(path)


def random_nnue2(path, seed, h1=16, h2=8, version=2):
    torch.manual_seed(seed)
    m = Nnue2Rollout(h1, h2, version)
    with torch.no_grad():
        m.l1.bias.add_(0.3)  # most units active, so heights and holes matter
    export_nnue2(m, path)
    return m, load_nnue2(path)


@pytest.mark.parametrize("h2,version", [(0, 2), (8, 2), (8, 3)])
def test_nnue2_export_round_trip(tmp_path, h2, version):
    m, net = random_nnue2(tmp_path / "b2.txt", 0, 16, h2, version)
    dt = torch.rand(30, 9) * 30
    g = torch.Generator().manual_seed(1)
    board = (torch.rand(30, 200, generator=g) < 0.4).to(torch.uint8)
    cleared = torch.randint(0, 5, (30,), generator=g)
    nxt = torch.randint(0, 7, (30,), generator=g)
    for level in (18, 19, 29):
        bands = torch.full((30,), (level >= 19) + (level >= 29))
        ref = m(board, cleared, bands, nxt, dt).detach().numpy()
        got = nnue2_scores(net, board.numpy(), cleared.numpy(), level, nxt.numpy(), dt.numpy())
        assert np.allclose(got, ref, atol=2e-2)  # the driver's int16 first layer
    with pytest.raises(ValueError):
        load_nnue(tmp_path / "b2.txt")


def test_column_stats():
    cells = torch.zeros(1, 20, 10, dtype=torch.uint8)
    cells[0, 5, 0] = cells[0, 19, 0] = cells[0, 10, 3] = 1  # column 0: top at row 5, 13 holes
    height, holes = column_stats(cells.reshape(1, 200))
    assert height[0].tolist() == [15, 0, 0, 10, 0, 0, 0, 0, 0, 0]
    assert holes[0].tolist() == [13, 0, 0, 9, 0, 0, 0, 0, 0, 0]


def test_nnue_export_round_trip(tmp_path):
    m, net = random_nnue(tmp_path / "b.txt", 0)
    g = torch.Generator().manual_seed(1)
    board = (torch.rand(30, 200, generator=g) < 0.4).float()
    cleared = torch.randint(0, 5, (30,), generator=g)
    for level in (18, 19, 29):
        bands = torch.full((30,), (level >= 19) + (level >= 29))
        ref = m(board, cleared, bands).detach().numpy()
        got = nnue_scores(net, board.numpy(), cleared.numpy(), level)
        assert np.allclose(got, ref, atol=2e-2)  # the driver's int16 first layer
    with pytest.raises(ValueError):
        load_rollout(tmp_path / "b.txt")  # a linear loader refuses an nnue file


@pytest.mark.engine
@pytest.mark.parametrize("kind", ["linear", "nnue", "nnue2", "nnue3"])
def test_learned_rollout_matches_python(tmp_path, kind):
    """A playout of length 1: the C++ rollout's move is the argmax of the same weights on
    Python's inputs of the same candidates (pack.dt_features for linear, cells for nnue)."""
    checked = 0
    for seed in range(3):
        p = positions(3)[seed]
        if kind == "linear":
            w = random_weights(tmp_path / f"w{seed}.txt", seed)
        elif kind == "nnue":
            _, net = random_nnue(tmp_path / f"w{seed}.txt", seed)
        else:
            _, net = random_nnue2(tmp_path / f"w{seed}.txt", seed, version=int(kind[-1]))
        seqs = sample_sequences(p["next_piece"], 8, 2, seed)
        d = Driver(tmp_path / f"w{seed}.txt")
        try:
            sr = d(pipe(p, "sr|sr|canonical|", 8, 1))
            first = next(i for i, x in enumerate(sr["pairs"]) if x[2])
            k, s = sr["pairs"][first][0], sr["second"][first]
            spec = f"{k.replace('|', ',')},{s.replace('|', ',')}"
            rec = d(pipe(p, f"{spec}|w|{''.join(map(str, seqs.ravel()))}|", 8, 1))
        finally:
            d.close()
        rows = np.array(rec["rows"]).reshape(-1, 44)
        meta = np.array(rec["meta"]).reshape(-1, 5)
        assert len(rows) == 8 and rec["scored"] > 0
        with engine.Afterstates() as af:
            for i in range(8):
                board = board_string(rows[i, :20])
                cands = af(board, meta[i, 0], meta[i, 1], int(seqs[i, 0]), p["timeline"])
                c = candidates({"board": board}, cands)
                cl = c["cleared"].astype(np.int64)
                if kind == "linear":
                    sc = rollout_scores(w, c["dt"], cl, meta[i, 0])
                    assert cands[int(np.argmax(sc))][2] == rows[i, 20:40].tolist()
                else:  # float sums differ in order: the chosen one is best up to rounding
                    bits = np.unpackbits(c["bits"], axis=1)
                    if kind == "nnue":
                        sc = nnue_scores(net, bits, cl, meta[i, 0])
                    else:  # the leaf's next piece is the sequence's second piece
                        sc = nnue2_scores(net, bits, cl, meta[i, 0], int(seqs[i, 1]), c["dt"])
                    got = max(s for s, x in zip(sc, cands, strict=True)
                              if x[2] == rows[i, 20:40].tolist())  # fmt: skip
                    assert got >= sc.max() - 1e-4
                checked += 1
    assert checked == 24


@pytest.mark.engine
def test_own_search_agent(tmp_path):
    """Policy shortlist (cap, breadth), legal leaves, deterministic ratings, all keys legal."""
    M.save(M.Net(channels=8, hidden=16), tmp_path / "net.pt")
    random_weights(tmp_path / "w.txt", 0)
    ag = OwnSearch(tmp_path / "net.pt", tmp_path / "w.txt", device="cpu", playouts=20)
    try:
        for p in positions(4):
            r = ag(p)
            rec = ag.last["rec"]
            firsts = [x[0] for x in rec["pairs"]]
            assert len(firsts) <= 12 and max(Counter(firsts).values()) <= 3
            with engine.Afterstates() as af:
                legal = {c[0] for c in af(p["board"], p["level"], p["lines"], p["cur_piece"],
                                          p["timeline"])}  # fmt: skip
            assert set(r) == legal
            assert all(r[k] > -5000 for k in firsts) and np.isfinite(list(r.values())).all()
            meta = np.array(rec["meta"]).reshape(-1, 5)
            rows = np.array(rec["rows"]).reshape(-1, 44)
            before, after, piece = rows[:, :20], rows[:, 20:40], rows[:, 40:]
            filled = [cells(b).sum(axis=(1, 2)) for b in (before, after)]
            assert (filled[1] == filled[0] + 4 - 10 * meta[:, 3]).all()
            rows_y = np.clip(meta[:, 4, None] + np.arange(4), 0, 19)
            assert not (np.take_along_axis(before, rows_y, 1) & piece).any()
            assert r == ag(p)  # determinism (fixed seed per position)
    finally:
        ag.close()
    assert ag.stats["moves"] == 8 and ag.stats["scored"] > 0


def test_rollout_metrics_and_target():
    from stackkit_net.rollout import metrics, target

    # two positions: 3 and 2 candidates; scores pick the best in the first, a -20 one in the second
    vs = {"ncand": np.array([3, 2]), "off": np.array([0, 3]),
          "rating": np.array([1.0, 5.0, 2.0, -15.0, 5.0], np.float32)}  # fmt: skip
    m = metrics(np.array([0, 9, 1, 3, 2], np.float32), vs)
    assert m["positions"] == 2 and m["top1"] == 0.5
    assert m["regret"] == pytest.approx(10.0) and m["blunder"] == 0.5
    mask = torch.tensor([[True, True, False]])
    r, lo = torch.tensor([[0.0, 4.9, -torch.inf]]), torch.tensor([[0.0, 0.0, -torch.inf]])
    t = target(r, lo, mask, alpha=0.5, temp=1.0, tau=4.9)
    e = 1 / (1 + np.e)
    assert torch.allclose(t[0, :2], torch.tensor([0.5 * 0.5 + 0.5 * e, 0.5 * 0.5 + 0.5 * (1 - e)]))
    assert t[0, 2] == 0


@pytest.mark.parametrize("version", [3, 4])
def test_rollout_trains_on_chunks_without_net_logits(tmp_path, version):
    """--ens dirs first, then a dir it does not cover (self-play): that dir has no logits
    (EnsTargets.get -> None) and trains on its own ratings."""
    from test_model import fake_records

    from stackkit_net.data import pack
    from stackkit_net.own_search import Nnue2Rollout
    from stackkit_net.rollout import EnsTargets, chunk_paths, train

    dirs = [tmp_path / "teacher", tmp_path / "selfplay"]
    for i, d in enumerate(dirs):
        records, _, af = fake_records(40, seed=i)
        arrays, _ = pack.pack_records([r | {"seed": r["seed"] + 100 * i} for r in records], af)
        d.mkdir()
        np.savez(d / "chunk-00000.npz", **arrays)
    n = int(np.load(dirs[0] / "chunk-00000.npz")["ncand"].sum())
    np.savez(tmp_path / "ens.npz", dirs=[str(dirs[0])], logp=np.zeros(n, np.float32))
    ens = EnsTargets(tmp_path / "ens.npz", dirs)
    assert ens.get(chunk_paths(dirs)[0]).shape == (n,) and ens.get(chunk_paths(dirs)[1]) is None
    model = Nnue2Rollout(16, 8, version, [4, 6] if version == 4 else ())
    before = [q.detach().clone() for q in model.parameters()]
    train(model, dirs, ens, epochs=1, batch=8, regret_w=0.05)
    assert any(not torch.equal(x, q) for x, q in zip(before, model.parameters(), strict=True))


@pytest.mark.engine
def test_wlog_emits_rollout_states(tmp_path):
    """Rollout "wlog": the states of the first 8 playouts per pair, each a legal position."""
    random_weights(tmp_path / "w.txt", 0)
    p = positions(1)[0]
    seqs = sample_sequences(p["next_piece"], 10, 4, 0)
    d = Driver(tmp_path / "w.txt")
    try:
        rec = d(pipe(p, f"sr|wlog|{''.join(map(str, seqs.ravel()))}|", 10, 3))
    finally:
        d.close()
    st = np.array(rec["states"]).reshape(-1, 24)
    played = sum(x[2] for x in rec["pairs"])
    assert len(st) <= played * 8 * 3 and len(st) >= played * 8  # deaths end playouts early
    assert set(st[:, 2]) <= set(range(7)) and set(st[:, 3]) <= set(range(7))
    assert (st[:, 4:] < 1024).all() and (st[:, 4:] != 1023).all()  # no full rows left


@pytest.mark.engine
@pytest.mark.parametrize("h2", [0, 8])
def test_gpu_lockstep_matches_cpp_rollout(tmp_path, h2):
    """Lockstep with the network scored by GpuRollout (CUDA if present, else CPU torch) gives the
    same records as the driver's own C++ rollout of the same file; gpucheck compares the scores
    of every candidate (max abs difference recorded, argmax equality asserted)."""
    from stackkit_net.own_search import GpuRollout

    random_nnue2(tmp_path / "r.txt", 0, 32, h2, version=3)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = GpuRollout(tmp_path / "r.txt", dev, precision="fp64")
    gpu.CHUNK = 37  # several GPU passes per step, as in big searches
    gpu32 = GpuRollout(tmp_path / "r.txt", dev)  # the fast default: float32 later layers
    cpp, lock, chk = (
        Driver(tmp_path / "r.txt"),
        Driver(None, gpu),
        Driver(tmp_path / "r.txt", gpu),
    )
    chk32 = Driver(tmp_path / "r.txt", gpu32)
    try:
        for p in positions(3):
            seqs = "".join(map(str, sample_sequences(p["next_piece"], 20, 7, 0).ravel()))
            sr = cpp(pipe(p, "sr|sr|canonical|", 20, 6))
            played = [(k, s) for (k, _, pl), s in zip(sr["pairs"], sr["second"], strict=True) if pl]
            spec = ";".join(f"{k.replace('|', ',')},{s.replace('|', ',')}" for k, s in played)
            a = cpp(pipe(p, f"{spec}|w|{seqs}|", 20, 6))
            b = lock(pipe(p, f"{spec}|gpu|{seqs}|", 20, 6))
            c = chk(pipe(p, f"{spec}|gpucheck|{seqs}|", 20, 6))
            chk32(pipe(p, f"{spec}|gpucheck|{seqs}|", 20, 6))  # raises on a non-rounding miss
            for k in ("s", "reward", "meta", "rows", "pairs"):
                assert a[k] == b[k] == c[k], k
    finally:
        for d in (cpp, lock, chk, chk32):
            d.close()
    assert lock.timing["steps"] > 0 and gpu.max_diff < 1e-9 and gpu.flips == 0
    assert gpu32.max_diff < 1e-3


def test_expected_regret():
    from stackkit_net.rollout import expected_regret

    s = torch.tensor([[0.0, 0.0, -torch.inf], [10.0, 0.0, 0.0]])
    r = torch.tensor([[5.0, 1.0, 0.0], [-2000.0, 3.0, 3.0]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    # row 1: p = (.5, .5) over regrets (0, 4) -> 2; row 2: almost all mass on a death (capped 100)
    assert expected_regret(s, r, mask).item() == pytest.approx((2 + 100 * (1 - 2e-4)) / 2, rel=1e-3)


# A level-28 position at 229 lines: a first placement that clears a line reaches level 29, where
# pieces fall faster, so the second piece's legal placements differ from level 28's. The policy
# shortlist used to enumerate them at the root level, and the driver rejected such pairs
# ("illegal second placement"), which killed GPU game threads (12-08).
LEVEL_UP = {"board": "0" * 180 + "11100110001111111110", "level": 28, "lines": 229, "cur_piece": 5,
            "next_piece": 0, "timeline": "X....."}  # fmt: skip


@pytest.mark.engine
def test_level_change_pairs_cpu_and_gpu_agree(tmp_path):
    M.save(M.Net(channels=8, hidden=16), tmp_path / "net.pt")
    random_nnue2(tmp_path / "r.txt", 0, 32, 8, version=3)
    every = dict(device="cpu", playouts=4, length=3, firsts=99, breadth=9999, cap=9999)  # all pairs
    cpu = OwnSearch(tmp_path / "net.pt", tmp_path / "r.txt", **every)
    gpu = OwnSearch(tmp_path / "net.pt", f"gpu:{tmp_path / 'r.txt'}", **every)
    try:
        a, b = cpu(LEVEL_UP), gpu(LEVEL_UP)
        pairs = cpu.last["rec"]["pairs"]
        assert a == b and len(pairs) > 100
        assert any(k == "1|6|17" for k, _, _ in pairs)  # the line clear that reaches level 29
    finally:
        cpu.close()
        gpu.close()


@pytest.mark.engine
def test_gpu_protocol_error_is_reported(tmp_path):
    """A failing GPU request ends with an error header, not a JSON line in the binary stream;
    the driver stays usable."""
    from stackkit_net.engine import EngineError
    from stackkit_net.own_search import GpuRollout

    random_nnue2(tmp_path / "r.txt", 0, 16, 0, version=3)
    d = Driver(None, GpuRollout(tmp_path / "r.txt", "cpu"))
    p = positions(1)[0]
    seqs = "".join(map(str, sample_sequences(p["next_piece"], 5, 4, 0).ravel()))
    try:
        with pytest.raises(EngineError, match="illegal first placement"):
            d(pipe(p, f"3,9,0,0,0,0|gpu|{seqs}|", 5, 3))
        sr = d(pipe(p, "sr|sr|canonical|", 5, 3))  # still answers
        k, s = sr["pairs"][0][0], sr["second"][0]
        rec = d(pipe(p, f"{k.replace('|', ',')},{s.replace('|', ',')}|gpu|{seqs}|", 5, 3))
        assert len(rec["s"]) == 5
    finally:
        d.close()


def constructed_positions(n: int, seed: int = 0) -> list[dict]:
    """Boards at the rule edges: level transitions with faster gravity (18 -> 19 at 130 lines,
    28 -> 29 at 230), killscreen (29), both timelines, low to near-top-out stacks, each row with
    one or two gaps so that placements clear lines."""
    rng = np.random.default_rng(seed)
    cases = [(18, 129), (18, 128), (19, 139), (28, 229), (28, 228), (29, 230), (29, 301), (18, 0)]
    out = []
    for k in range(n):
        level, lines = cases[k % len(cases)]
        height = int(rng.integers(0, 19))
        rows = ["0" * 10] * (20 - height)
        for _ in range(height):
            r = ["1"] * 10
            for c in rng.choice(10, size=int(rng.integers(1, 3)), replace=False):
                r[c] = "0"
            rows.append("".join(r))
        out.append({"board": "".join(rows), "level": level, "lines": lines,
                    "cur_piece": int(rng.integers(7)), "next_piece": int(rng.integers(7)),
                    "timeline": "X....." if k % 2 else "X..."})  # fmt: skip
    return out


def teacher_positions(n: int) -> list[dict]:
    """Up to n positions of the teacher dataset in $STACKKIT_TEACHER_DATA (e.g. data/v1), if set."""
    import os
    from pathlib import Path

    from stackkit_net.data.generate import read_records

    root = os.environ.get("STACKKIT_TEACHER_DATA")
    if not root or not Path(root).exists():
        return []
    out = []
    for r in read_records(Path(root)):
        if len(out) >= n:
            break
        out.append({"board": r["board"], "level": r["level"], "lines": r["lines"],
                    "cur_piece": r["curPiece"], "next_piece": r["nextPiece"],
                    "timeline": r["timeline"]})  # fmt: skip
    return out


@pytest.mark.engine
def test_policy_shortlist_lists_exactly_the_legal_pairs():
    """Over thousands of positions (constructed rule edges, plus teacher positions when
    $STACKKIT_TEACHER_DATA is set): the pairs the driver offers the policy shortlist are exactly
    StackRabbit's own legal pairs (searchDepth2 via the "sr" shortlist), and every pair the
    caller picks is played. Fails on the first mismatch, with the position."""
    seen = {}

    def everything(kind, b):  # expand every first placement, pick every pair
        seen.setdefault(kind, []).append(b)
        if kind == 2:
            return np.arange(len(b["keys"]))
        return [(j, i) for j, c in enumerate(b["counts"]) for i in range(c)]

    ps = constructed_positions(1500) + teacher_positions(2000)
    d = Driver(None, shortlister=everything)
    try:
        for p in ps:
            seen.clear()
            a = d(pipe(p, "policy|sr|" + "0" * 2 + "|", 1, 1, 9999))
            firsts = seen[2][0]["keys"]
            sec = seen[3][0]
            offered, at = set(), 0
            for j, c in enumerate(sec["counts"]):
                offered |= {(firsts[j], k) for k in sec["keys"][at : at + c]}
                at += c
            b = d(pipe(p, "sr|sr|canonical|", 1, 1, 9999))
            legal = {(k, s) for (k, _, _), s in zip(b["pairs"], b["second"], strict=True)}
            assert offered == legal, (p, offered ^ legal)
            assert {(k, s) for (k, _, _), s in zip(a["pairs"], a["second"], strict=True)} == legal
    finally:
        d.close()
    assert len(ps) >= 1500


@pytest.mark.engine
def test_policy_shortlist_plays_at_the_rule_edges(tmp_path):
    """The full own search (policy shortlist, C++ and GPU-lockstep rollouts) on constructed
    rule-edge positions: never an engine error, and both paths give the same ratings."""
    M.save(M.Net(channels=8, hidden=16), tmp_path / "net.pt")
    random_nnue2(tmp_path / "r.txt", 0, 16, 8, version=3)
    kw = dict(device="cpu", playouts=4, length=3)
    cpu = OwnSearch(tmp_path / "net.pt", tmp_path / "r.txt", **kw)
    gpu = OwnSearch(tmp_path / "net.pt", f"gpu:{tmp_path / 'r.txt'}", **kw)
    from stackkit_net.own_search import GpuRollout

    gpu.driver.scorer = GpuRollout(tmp_path / "r.txt", "cpu", precision="fp64")  # exact parity
    try:
        for p in constructed_positions(120, seed=1):
            assert cpu(p) == gpu(p), p
    finally:
        cpu.close()
        gpu.close()


def test_driver_read_times_out_on_a_stall():
    """A driver that stops talking is killed after TIMEOUT_S and the call raises EngineError
    (games.py then replays the game with fresh drivers) instead of hanging."""
    import subprocess
    import sys

    from stackkit_net.engine import EngineError

    d = Driver.__new__(Driver)
    d.proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE)  # fmt: skip
    d.TIMEOUT_S = 1.0
    with pytest.raises(EngineError, match="stalled"):
        d._read(12)
    assert d.proc.wait(timeout=10) is not None


def test_driver_rejects_a_block_without_its_end_word():
    import io

    from stackkit_net.engine import EngineError

    d = Driver.__new__(Driver)
    d.proc = type("P", (), {"stdout": io.BytesIO(np.int32(7).tobytes()), "kill": lambda self: 0})()
    with pytest.raises(EngineError, match="out of step"):
        d._end()
