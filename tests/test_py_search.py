import numpy as np
import pytest
import torch
from test_own_search import constructed_positions, pipe, positions, random_nnue2, teacher_positions

from stackkit_net.nn import model as M
from stackkit_net.own_search import Driver, OwnSearch
from stackkit_net.physics import ROOT, Physics


def legal_pairs(ph: Physics, p: dict) -> set:
    """(first key, second key) of every legal pair, the second on the state after the first."""
    _, addr, s0, _ = ph.root(p["board"], p["level"], p["lines"], p["timeline"])
    F = ph.list_placements([addr], s0, [p["cur_piece"]], ROOT)
    n = len(F["key"])
    a1, _ = ph.advance(np.full(n, addr, np.uint64), np.repeat(s0, n), F["placement"], ROOT)
    S = ph.list_placements(np.full(n, addr, np.uint64), a1, np.full(n, p["next_piece"]), ROOT)
    firsts = np.repeat(np.arange(n), S["count"])
    key = lambda k: "|".join(map(str, k))  # noqa: E731
    return {(key(F["key"][j]), key(s)) for j, s in zip(firsts, S["key"].tolist(), strict=True)}


@pytest.mark.engine
@pytest.mark.physics
def test_physics_lists_exactly_the_drivers_legal_pairs():
    """The 3,500-position legal-pair test (test_own_search) for the physics library: its pairs are
    StackRabbit's own (searchDepth2 via the driver's "sr" shortlist), at the rule edges too."""
    ph = Physics()
    ps = constructed_positions(1500) + teacher_positions(2000)
    d = Driver()
    try:
        for p in ps:
            b = d(pipe(p, "sr|sr|canonical|", 1, 1, 9999))
            legal = {(k, s) for (k, _, _), s in zip(b["pairs"], b["second"], strict=True)}
            assert legal_pairs(ph, p) == legal, p
    finally:
        d.close()
    assert len(ps) >= 1500


def torch_nets(tmp_path):
    """Random small networks, as the reference (own_search) and as py_search callables."""
    from stackkit_net.export import PolicyValueGraph, RolloutGraph

    M.save(M.Net(channels=8, hidden=16), tmp_path / "net.pt")
    random_nnue2(tmp_path / "r.txt", 0, 32, 8, version=3)
    g = RolloutGraph(tmp_path / "r.txt").double()  # the driver's middle layers are float64
    return (lambda c, i: g(c.double(), i.long())), PolicyValueGraph(tmp_path / "net.pt").eval()


@pytest.mark.engine
@pytest.mark.physics
@pytest.mark.parametrize("kind", ["learned", "sr"])
def test_py_search_matches_the_driver(tmp_path, kind):
    """30 benchmark positions plus the rule edges: the Python search's records (pairs, playouts,
    leaves) and ratings equal own_search.OwnSearch's with the driver's rollout ("w" weights file,
    or "sr")."""
    from stackkit_net.py_search import PySearch

    rollout, pv = torch_nets(tmp_path)
    kw = dict(device="cpu", playouts=20, length=3)
    ref = OwnSearch(tmp_path / "net.pt", tmp_path / "r.txt" if kind == "learned" else "sr", **kw)
    py = PySearch(rollout, pv, kind, **kw)
    try:
        for p in positions(30) + constructed_positions(16, seed=2):
            a, b = ref(p), py(p)
            r, q = ref.last["rec"], py.last["rec"]
            assert [x[0] for x in r["pairs"]] == [x[0] for x in q["pairs"]], p
            assert r["second"] == py.last["second"]
            assert np.array_equal(np.float32([x[1] for x in r["pairs"]]),
                                  np.float32([x[1] for x in q["pairs"]]))  # fmt: skip
            assert r["order"] == q["order"]
            assert [x is None for x in r["s"]] == [x is None for x in q["s"]]
            assert np.array_equal(np.float32([x for x in r["s"] if x is not None]),
                                  np.float32([x for x in q["s"] if x is not None]))  # fmt: skip
            assert np.array_equal(np.float32(r["reward"]), q["reward"])
            assert np.array_equal(np.reshape(r["meta"], (-1, 5)), q["meta"])
            assert np.array_equal(np.reshape(r["rows"], (-1, 44)), q["rows"])
            assert a.keys() == b.keys()
            assert max(abs(a[k] - b[k]) for k in a) <= 0.01  # ratings are rounded to 0.01
    finally:
        ref.close()
    assert py.stats["moves"] == ref.stats["moves"] and py.stats["scored"] == ref.stats["scored"]


@pytest.mark.engine
@pytest.mark.physics
def test_leaf_inputs_match_hybrid(tmp_path):
    """The leaves' D-T features (from the physics library) equal hybrid.leaf_inputs'."""
    from stackkit_net.hybrid import leaf_inputs
    from stackkit_net.py_search import PySearch

    rollout, pv = torch_nets(tmp_path)
    py = PySearch(rollout, pv, device="cpu", playouts=10, length=3)
    for p in positions(5):
        py(p)
        rec = py.last["rec"]
        _, _, dt = leaf_inputs({"meta": rec["meta"].ravel(), "rows": rec["rows"].ravel()}, 6)
        assert torch.equal(dt, torch.as_tensor(rec["dt"]))


@pytest.mark.trt
def test_trt_engines_match_torch(tmp_path, monkeypatch):
    """TensorRT FP32 engines of the exported networks score as the torch graphs (float rounding)."""
    from stackkit_net.export import PolicyValueGraph, RolloutGraph, export_all
    from stackkit_net.trt import TrtNet

    monkeypatch.setenv("STACKKIT_TRT_CACHE", str(tmp_path / "cache"))
    M.save(M.Net(channels=8, hidden=16), tmp_path / "net.pt")
    random_nnue2(tmp_path / "r.txt", 0, 32, 8, version=3)
    export_all(tmp_path / "x", tmp_path / "r.txt", tmp_path / "net.pt")
    g = torch.Generator().manual_seed(0)
    cells = (torch.rand(3000, 200, generator=g) < 0.4).float()
    idx = torch.stack([torch.randint(200 + 16 * k, 216 + 16 * k, (3000,), generator=g)
                       for k in range(51)], 1)  # fmt: skip
    r = TrtNet(tmp_path / "x/rollout.onnx", 1024)  # three chunks
    got, ref = r(cells, idx).cpu(), RolloutGraph(tmp_path / "r.txt")(cells, idx)
    assert torch.allclose(got, ref, atol=1e-4)
    boards = (torch.rand(500, 1, 20, 10, generator=g) < 0.4).float()
    feats, dt = torch.rand(500, M.N_FEAT, generator=g), torch.rand(500, 9, generator=g) * 10
    lo, vo = TrtNet(tmp_path / "x/policy_value.onnx", 512)(boards, feats, dt)
    with torch.no_grad():
        lr, vr = PolicyValueGraph(tmp_path / "net.pt")(boards, feats, dt)
    assert torch.allclose(lo.cpu(), lr, atol=1e-3) and torch.allclose(vo.cpu(), vr, atol=1e-2)


@pytest.mark.engine
@pytest.mark.physics
@pytest.mark.parametrize("kind", ["learned", "sr"])
def test_batched_searches_match_one_by_one(tmp_path, kind):
    """Searches run as asyncio tasks sharing network calls (Batcher) rate as each run alone."""
    import asyncio

    from stackkit_net.py_search import Batcher, PySearch

    rollout, pv = torch_nets(tmp_path)
    kw = dict(device="cpu", playouts=20, length=3)
    ps = positions(8) + constructed_positions(8, seed=3)
    alone = [PySearch(rollout, pv, kind, **kw)(p) for p in ps]
    batcher = Batcher()
    agents = [PySearch(rollout, pv, kind, net_call=batcher, **kw) for _ in ps]

    async def all_at_once():
        return await asyncio.gather(*(a.ascore(p) for a, p in zip(agents, ps, strict=True)))

    for got, ref in zip(asyncio.run(all_at_once()), alone, strict=True):
        # batch composition changes float rounding in the networks only
        assert got.keys() == ref.keys() and max(got, key=got.get) == max(ref, key=ref.get)
        assert max(abs(got[k] - ref[k]) for k in ref) <= 0.01
    assert batcher.calls < sum(a.stats["moves"] for a in agents) * 3  # calls were shared
