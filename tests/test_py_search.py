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
    return (lambda c, i: g(c.double(), i)), PolicyValueGraph(tmp_path / "net.pt").eval()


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


@pytest.mark.engine
@pytest.mark.physics
def test_explore_adds_sampled_firsts(tmp_path):
    """explore=2: the same top-12 pairs plus one pair each for up to 2 first placements outside
    the policy's top 8, all rated by playouts."""
    from stackkit_net.py_search import OUTSIDE, PySearch

    rollout, pv = torch_nets(tmp_path)
    kw = dict(device="cpu", playouts=10, length=3)
    base, ex = PySearch(rollout, pv, **kw), PySearch(rollout, pv, explore=2, **kw)
    added = 0
    for p in positions(10):
        a, b = base(p), ex(p)
        pa, pb = base.last["rec"]["pairs"], ex.last["rec"]["pairs"]
        assert [x[0] for x in pb[: len(pa)]] == [x[0] for x in pa]
        new = [x[0] for x in pb[len(pa) :]]
        assert len(new) <= 2 and len(set(new)) == len(new)
        assert not set(new) & set(base.last["rec"]["order"])
        assert all(a[k] < OUTSIDE / 2 < b[k] == ex.last["ratings"][k] for k in new)
        added += len(new)
    assert added > 0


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


@pytest.mark.physics
def test_zero_tap_inputs_search_as_the_plain_nets(tmp_path):
    """Tap-speed inputs with zero weights (v4 rollout, add_tap net): the same choices and ratings
    as the plain nets they came from."""
    from stackkit_net.export import PolicyValueGraph, RolloutGraph
    from stackkit_net.own_search import Nnue2Rollout, export_nnue2
    from stackkit_net.py_search import PySearch

    rollout, pv = torch_nets(tmp_path)
    m3, _ = random_nnue2(tmp_path / "r.txt", 0, 32, 8, version=3)
    m4 = Nnue2Rollout(32, 8, 4, [4, 6])
    state = m3.state_dict()
    state["l1.weight"] = torch.cat([state["l1.weight"], torch.zeros(32, 2)], 1)
    m4.load_state_dict(state)
    export_nnue2(m4, tmp_path / "r4.txt")
    g = RolloutGraph(tmp_path / "r4.txt").double()
    rollout4 = lambda c, i: g(c.double(), i)  # noqa: E731
    rollout4.tap = g.tap
    M.save(M.add_tap(M.load(tmp_path / "net.pt"), [4, 6]), tmp_path / "net4.pt")
    pv4 = PolicyValueGraph(tmp_path / "net4.pt").eval()
    kw = dict(device="cpu", playouts=20, length=3)
    a, b = PySearch(rollout, pv, "learned", **kw), PySearch(rollout4, pv4, "learned", **kw)
    for p in positions(10):
        assert a(p) == b(p), p
        assert a.last["ratings"] == b.last["ratings"]
