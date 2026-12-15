import numpy as np
import pytest
import torch

from stackkit_net.export import load_safetensors, save_safetensors
from stackkit_net.nn import model as M


def test_safetensors_round_trip(tmp_path):
    t = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.array([1, -2], dtype=np.int64)}
    save_safetensors(t, tmp_path / "x.safetensors", {"note": "hi"})
    got, meta = load_safetensors(tmp_path / "x.safetensors")
    assert meta == {"note": "hi"} and all(np.array_equal(got[k], t[k]) for k in t)
    raw = (tmp_path / "x.safetensors").read_bytes()
    assert int.from_bytes(raw[:8], "little") % 8 == 0  # header padded as the format requires


def test_net_state_round_trips_through_safetensors(tmp_path):
    m = M.Net(channels=8, hidden=16)
    sd = {k: v.numpy() for k, v in m.state_dict().items() if v.dtype.is_floating_point}
    save_safetensors(sd, tmp_path / "n.safetensors")
    got, _ = load_safetensors(tmp_path / "n.safetensors")
    m2 = M.Net(channels=8, hidden=16)
    m2.load_state_dict({k: torch.as_tensor(v) for k, v in got.items()}, strict=False)
    m.eval()
    m2.eval()
    x = (torch.rand(5, 1, 20, 10), torch.rand(5, M.N_FEAT), torch.rand(5, M.N_DT))
    assert torch.equal(m(*x)[0], m2(*x)[0])


def test_onnx_exports_match(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from stackkit_net.export import export_all
    from stackkit_net.own_search import (
        Nnue2Rollout,
        band,
        export_nnue2,
        load_nnue2,
        nnue2_scores,
        nnue3_extras,
    )

    torch.manual_seed(0)
    export_nnue2(Nnue2Rollout(32, 8, 3), tmp_path / "r.txt")
    M.save(M.Net(channels=8, hidden=16), tmp_path / "n.pt")
    export_all(tmp_path / "e", tmp_path / "r.txt", tmp_path / "n.pt")
    rng = np.random.default_rng(0)
    n = 50
    cells = (rng.random((n, 200)) < 0.4).astype(np.uint8)
    cl, lv, nx = rng.integers(0, 5, n), rng.choice([18, 19, 29], n), rng.integers(0, 7, n)
    dt = (rng.random((n, 9)) * 20).astype(np.float32)
    idx = nnue3_extras(*(torch.as_tensor(a) for a in (cells, cl, band(lv), nx, dt))).numpy()
    s = ort.InferenceSession(str(tmp_path / "e/rollout.onnx"), providers=["CPUExecutionProvider"])
    got = s.run(None, {"cells": cells.astype(np.float32), "idx": idx})[0]
    net = load_nnue2(tmp_path / "r.txt")
    ref = np.concatenate([nnue2_scores(net, cells[i : i + 1], cl[i : i + 1], lv[i], nx[i : i + 1],
                                       dt[i : i + 1]) for i in range(n)])  # fmt: skip
    assert np.abs(got - ref).max() < 1e-4
    pv = ort.InferenceSession(
        str(tmp_path / "e/policy_value.onnx"), providers=["CPUExecutionProvider"]
    )
    boards = cells.reshape(n, 1, 20, 10).astype(np.float32)
    feats = np.zeros((n, M.N_FEAT), np.float32)
    lo, va = pv.run(None, {"boards": boards, "feats": feats, "dt": dt})
    m = M.load(tmp_path / "n.pt")
    with torch.no_grad():
        l2, v2, _ = m(*(torch.as_tensor(a) for a in (boards, feats, dt)))
    assert (
        np.abs(lo - l2.numpy()).max() < 1e-3
        and np.abs(va - m.expected_value(v2).numpy()).max() < 1e-2
    )


def test_onnx_v4_rollout_and_tap_net(tmp_path):
    """v4 rollout (v3 + tap-speed one-hot) and a tap-plane net: ONNX matches the file / torch."""
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from stackkit_net.export import export_all
    from stackkit_net.own_search import (
        Nnue2Rollout,
        band,
        export_nnue2,
        load_nnue2,
        nnue2_scores,  # fmt: skip
        nnue3_extras,
        tap_column,
    )

    torch.manual_seed(0)
    model = Nnue2Rollout(32, 8, 4, tap=[4, 6])
    with torch.no_grad():
        model.l1.weight[:, -2:] = torch.randn(32, 2)  # tap rows matter
    export_nnue2(model, tmp_path / "r.txt")
    net = M.add_tap(M.Net(channels=8, hidden=16), [4, 6])
    with torch.no_grad():
        net.stem[0].weight[:, 3:] = torch.randn_like(net.stem[0].weight[:, 3:])
    M.save(net, tmp_path / "n.pt")
    man = export_all(tmp_path / "e", tmp_path / "r.txt", tmp_path / "n.pt")
    assert man["rollout"]["tap"] == "[4, 6]"
    rng = np.random.default_rng(0)
    n = 40
    cells = (rng.random((n, 200)) < 0.4).astype(np.uint8)
    cl, lv, nx = rng.integers(0, 5, n), rng.choice([18, 19, 29], n), rng.integers(0, 7, n)
    dt = (rng.random((n, 9)) * 20).astype(np.float32)
    tl = rng.choice([4, 6], n)
    tt = torch.as_tensor
    idx = torch.cat([nnue3_extras(*(tt(a) for a in (cells, cl, band(lv), nx, dt))),
                     tap_column([4, 6], tt(tl))], 1).numpy()  # fmt: skip
    s = ort.InferenceSession(str(tmp_path / "e/rollout.onnx"), providers=["CPUExecutionProvider"])
    got = s.run(None, {"cells": cells.astype(np.float32), "idx": idx})[0]
    f = load_nnue2(tmp_path / "r.txt")
    ref = np.concatenate([nnue2_scores(f, cells[i : i + 1], cl[i : i + 1], lv[i], nx[i : i + 1],
                                       dt[i : i + 1], tl[i]) for i in range(n)])  # fmt: skip
    with torch.no_grad():
        trained = model(tt(cells), tt(cl), tt(band(lv)), tt(nx), tt(dt), tt(tl)).numpy()
    assert np.abs(got - ref).max() < 1e-4 and np.abs(trained - ref).max() < 1e-2
    feats = M.candidate_features(tt(nx), tt(lv), torch.zeros(n), tt(tl), tt(cl)).numpy()
    boards = cells.reshape(n, 1, 20, 10).astype(np.float32)
    pv = ort.InferenceSession(
        str(tmp_path / "e/policy_value.onnx"), providers=["CPUExecutionProvider"]
    )
    lo, _ = pv.run(None, {"boards": boards, "feats": feats, "dt": dt})
    with torch.no_grad():
        l2 = M.load(tmp_path / "n.pt")(*(tt(a) for a in (boards, feats, dt)))[0].numpy()
    assert np.abs(lo - l2).max() < 1e-3
