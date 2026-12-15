import numpy as np
import pytest
import torch

from stackkit_net.data import pack
from stackkit_net.engine import encode_request, label_batch
from stackkit_net.nn import model as M
from stackkit_net.nn import train

EMPTY = "0" * 200


def fake_records(n_pos=40, seed=0):
    """Records plus a fake afterstates engine: random boards, some unrated placements."""
    rng = np.random.default_rng(seed)
    records, table = [], {}
    for i in range(n_pos):
        board = "".join(rng.choice(["0", "1"], 200, p=[0.8, 0.2]))
        board = "0" * 100 + board[100:]
        n = int(rng.integers(2, 12))
        placements = [
            (f"0|{k}|{i % 18}", int(rng.integers(0, 3)), rng.integers(0, 1024, 20).tolist(),
             [0, 0, 7 << k % 7, 0])
            for k in range(n)
        ]  # fmt: skip
        table[board] = placements
        ratings = {p[0]: float(rng.normal(0, 50)) for p in placements[: n - 1]}
        records.append(
            {
                "seed": 1000 + i // 4, "move": i, "board": board, "level": 18 + i % 12,
                "lines": i, "curPiece": i % 7, "nextPiece": (i + 1) % 7, "timeline": "X.....",
                "ratings": ratings,
            }
        )  # fmt: skip
    records.append(records[0] | {"ratings": {}})  # terminal: skipped

    def af(board, level, lines, cur, timeline):
        return table[board]

    return records, table, af


def test_pack_round_trip(tmp_path):
    records, table, af = fake_records()
    arrays, stats = pack.pack_records(records, af)
    assert stats["skipped"] == 1 and stats["missing"] == 0 and stats["unrated"] == 40
    np.savez(tmp_path / "chunk-00000.npz", **arrays)
    d = pack.load(tmp_path)
    assert len(d["ncand"]) == 40
    for i, r in enumerate(records[:40]):
        rated = [p for p in table[r["board"]] if p[0] in r["ratings"]]
        sl = slice(d["off"][i], d["off"][i] + d["ncand"][i])
        cells = np.unpackbits(d["bits"][sl], axis=1).reshape(-1, 20, 10)
        assert (cells == pack.cells(np.array([p[2] for p in rated]))).all()
        want = np.array([r["ratings"][p[0]] for p in rated], dtype=np.float16)
        assert (d["rating"][sl] == want).all()
        assert (d["cleared"][sl] == [p[1] for p in rated]).all()
    torch_cells = M.unpack_boards(torch.as_tensor(d["bits"]))[:, 0].numpy()
    assert (torch_cells == np.unpackbits(d["bits"], axis=1).reshape(-1, 20, 10)).all()


def test_benchmark_positions_are_left_out():
    records, _, af = fake_records()
    leak = records[5]
    banned = {pack.position_key(leak["board"], leak["level"], leak["curPiece"], leak["nextPiece"])}
    clean, _ = pack.pack_records(records, af)
    arrays, stats = pack.pack_records(records, af, banned)
    assert stats["benchmark"] == 1 and len(arrays["ncand"]) == len(clean["ncand"]) - 1
    assert leak["move"] not in arrays["move"]


@pytest.mark.engine
def test_benchmark_keys_cover_both_sets():
    keys = pack.benchmark_keys()
    assert 300 < len(keys) <= 400  # 200 standard + 200 hard, some boards and pieces repeat
    assert all(len(k[0]) == 200 for k in keys)


def test_dt_features_known_boards():
    empty = np.zeros((1, 20), dtype=np.int64)
    f = dict(
        zip(
            pack.DT_NAMES,
            pack.dt_features(empty, empty[:, :4], np.array([16]), empty[0])[0],
            strict=True,
        )
    )
    assert f["row_transitions"] == 40 and f["col_transitions"] == 10 and f["holes"] == 0
    # column 0 filled at rows 17 and 19, hole at row 18; one-wide well at column 9 rows 17-19
    rows = np.zeros((1, 20), dtype=np.int64)
    rows[0, 17], rows[0, 18], rows[0, 19] = 0b1111111110, 0b0111111110, 0b1111111110
    f = dict(
        zip(
            pack.DT_NAMES,
            pack.dt_features(rows, rows[:, :4], np.array([16]), rows[0])[0],
            strict=True,
        )
    )
    assert f["holes"] == 1 and f["hole_depth"] == 1 and f["rows_with_holes"] == 1
    assert f["max_height"] == 3 and f["cum_wells"] >= 1 + 2 + 3


def test_split_by_seed_is_leak_free():
    seeds = np.repeat(np.arange(10_000), 3)  # 3 positions per game
    val = pack.is_val(seeds)
    per_game = val.reshape(-1, 3)
    assert (per_game.all(1) | ~per_game.any(1)).all()  # no game in both splits
    assert 0.04 < val.mean() < 0.06
    assert (pack.is_val(seeds) == val).all()  # stable


def test_hl_gauss_sums_to_one_and_centres_on_target():
    y = torch.tensor([-2000.0, -100.0, 0.0, 33.3, 500.0])
    t = M.hl_gauss(y, -400, 120, 64)
    assert torch.allclose(t.sum(1), torch.ones(5))
    centers = M.Net(bins=64).centers
    assert abs(float(t[2] @ centers)) < 1.0 and abs(float(t[3] @ centers) - 33.3) < 1.0


def test_listwise_kl_toy():
    r = torch.tensor([[10.0, 5.0, -2000.0, -torch.inf], [1.0, 2.0, -torch.inf, -torch.inf]])
    mask = torch.isfinite(r)
    target = train.policy_target(r, mask, tau=2.0, floor=-1000.0)
    assert torch.allclose(target.sum(1), torch.ones(2)) and (target[~mask] == 0).all()
    perfect = (r.clamp(min=-1000) / 2.0).masked_fill(~mask, 0)
    assert float(train.listwise_kl(perfect, target, mask)) < 1e-6
    garbage = perfect + torch.tensor([[0.0, 0.0, 0.0, 99.0], [0.0, 0.0, 99.0, 99.0]])
    assert float(train.listwise_kl(garbage, target, mask)) < 1e-6  # padding is ignored
    assert float(train.listwise_kl(-perfect, target, mask)) > 0.1
    one_hot = train.policy_target(r, mask, 2.0, -1000.0, argmax=True)
    assert one_hot.tolist() == [[1, 0, 0, 0], [0, 1, 0, 0]]


def test_height_balanced_sampling_matches_shares():
    rng = np.random.default_rng(0)
    height = np.minimum(rng.geometric(0.15, 50_000), 20)
    gap = rng.exponential(10, 50_000)
    w = train.sample_weights(height, gap)
    draw = rng.choice(len(w), 200_000, p=w)
    band = np.digitize(height[draw], train.HEIGHT_BANDS[1:-1])
    shares = np.bincount(band, minlength=4) / len(draw)
    assert np.abs(shares - train.HEIGHT_SHARES).max() < 0.02
    assert (gap[draw] < 5).mean() > (gap < 5).mean()  # close decisions oversampled


@pytest.mark.parametrize("value,vdim", [("hlgauss", 48), ("mse", 1)])
def test_model_shapes(value, vdim):
    net = M.Net(channels=8, blocks=1, bins=48, value=value, aux=True)
    m = 13
    feats = M.candidate_features(*(torch.randint(0, 5, (m,)) for _ in range(5)))
    assert feats.shape == (m, M.N_FEAT)
    logits, vout, aux = net(torch.zeros(m, 1, 20, 10), feats, torch.zeros(m, M.N_DT))
    assert logits.shape == (m,) and vout.shape == (m, vdim) and aux.shape == (m, 2)
    assert net.expected_value(vout).shape == (m,)
    lin_logits, _, _ = M.LinearDT()(None, None, torch.zeros(m, M.N_DT))
    assert lin_logits.shape == (m,)


def _toy_training(device, depth0=""):
    records, _, af = fake_records(80)
    d, _ = pack.pack_records(records, af)
    d["off"] = np.concatenate([[0], np.cumsum(d["ncand"])[:-1]])
    if depth0:  # a noisy copy of the teacher's ratings
        noise = np.random.default_rng(1).normal(0, 20, len(d["rating"]))
        d["depth0"] = (d["rating"] + noise).astype(np.float16)
    data = train.Data(d, np.arange(len(d["ncand"])), device)
    if depth0:
        gaps = data.d0.float()
        assert (gaps <= 0).all() and (gaps == 0).sum() >= data.n  # each position's best is 0
    a = train.parse(["x", "y", "--device", device])
    net = M.Net(channels=8, blocks=1, bins=16, depth0=depth0).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    p = torch.arange(data.n, device=device)
    first = None
    for _ in range(60):
        with train.autocast(a):
            loss, parts = train.losses(net, data.batch(p), a)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or float(loss.detach())
    metrics = train.evaluate(net, data, a)
    assert 0 <= metrics["val_top1"] <= 1 and metrics["val_regret"] >= 0
    return first, float(loss)


@pytest.mark.parametrize("depth0", ["", "input", "residual"])
def test_training_reduces_loss_on_toy_data(depth0):
    first, last = _toy_training("cpu", depth0)
    assert last < first


def test_soft_target_mixes_policy_loss():
    records, _, af = fake_records(40)
    d, _ = pack.pack_records(records, af)
    d["off"] = np.concatenate([[0], np.cumsum(d["ncand"])[:-1]])
    net = M.Net(channels=8, blocks=1, bins=16)
    p = torch.arange(len(d["ncand"]))
    with torch.no_grad():
        plain = train.Data(d, p.numpy(), "cpu").batch(p)
        logits, _, _ = net(*plain[:4])
    d["soft"] = (logits.numpy() + 3.0).astype(np.float32)  # student's own policy, shifted
    batch = train.Data(d, p.numpy(), "cpu").batch(p)
    a = train.parse(["x", "y", "--device", "cpu", "--fp32"])
    _, base = train.losses(net, plain, a)
    a.soft_weight = 0.0  # reproduces the teacher-only loss
    _, parts = train.losses(net, batch, a)
    assert torch.allclose(parts["policy"], base["kl"]) and torch.allclose(parts["kl"], base["kl"])
    a.soft_weight = 1.0  # pure ensemble target: zero when the student already matches it
    _, parts = train.losses(net, batch, a)
    assert float(parts["policy"]) < 1e-5 < float(base["kl"])
    a.soft_weight = 0.5
    _, parts = train.losses(net, batch, a)
    assert torch.allclose(parts["policy"], 0.5 * parts["kl_soft"] + 0.5 * base["kl"])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_training_on_gpu():
    first, last = _toy_training("cuda")
    assert last < first


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_gpu_cache_cap_refuses_instead_of_spilling():
    """Past the cap PyTorch raises OOM instead of growing into host-backed memory. Subprocess:
    the cap is process-wide."""
    import subprocess
    import sys

    code = (
        "import torch; from stackkit_net.nn.train import cap_gpu_memory; cap_gpu_memory(0.5)\n"
        "try: torch.empty(2**30, dtype=torch.uint8, device='cuda'); print('allocated')\n"
        "except torch.OutOfMemoryError: print('refused')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "refused"


@pytest.mark.engine
def test_afterstates_match_engine_labels_and_boards():
    from stackkit_net.engine import Afterstates

    board = "0" * 170 + "1111111100" + "1111111110" + "1111111110"
    with Afterstates() as af:
        for cur in range(7):
            for timeline in ("X.....", "X..."):
                got = af(board, 18, 0, cur, timeline)
                rec = label_batch([encode_request(board, 18, 0, cur, 0, timeline, 0, 0, 1156)])[0]
                assert {p[0] for p in got} == set(rec["ratings"])
        assert af(EMPTY.replace("0", "1", 200), 18, 0, 0, "X.....") == []  # no legal move
        # vertical I down the right well clears rows 18-19; its top cells drop onto row 17
        tetris = [p for p in af(board, 18, 0, 0, "X.....") if p[1] == 2]
        assert len(tetris) == 1
        assert tetris[0][2] == [0] * 18 + [0b0000000001, 0b1111111101]


@pytest.mark.engine
@pytest.mark.parametrize("depth0", ["", "residual"])
def test_agent_scores_only_legal_placements_deterministically(tmp_path, depth0):
    torch.manual_seed(0)
    M.save(M.Net(channels=8, blocks=1, bins=16, depth0=depth0), tmp_path / "m.pt")
    agent = M.Agent(tmp_path / "m.pt")
    try:
        pos = {"board": EMPTY, "level": 19, "lines": 0, "cur_piece": 2, "next_piece": 4}
        for timeline in ("X.....", "X..."):
            p = pos | {"timeline": timeline}
            scores = agent.score(p)
            assert set(scores) == {pl[0] for pl in agent.placements(p)} and scores
            assert agent.score(p) == scores  # deterministic
            assert np.isfinite(agent.value(p))
    finally:
        agent.close()


def test_resume_state_continues_after_the_saved_epoch(tmp_path):
    net = M.Net(channels=8, blocks=1, bins=16)
    M.save(net, tmp_path / "model.pt", epoch=2, metrics={"val_kl": 0.5})
    M.save(net, tmp_path / "best.pt", epoch=1, metrics={"val_kl": 0.4})
    fresh = M.Net(channels=8, blocks=1, bins=16)
    opt = torch.optim.AdamW(fresh.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4 * 5)  # 4 epochs x 5 batches
    ref = torch.optim.lr_scheduler.CosineAnnealingLR(
        torch.optim.AdamW(M.Net(channels=8, blocks=1, bins=16).parameters(), lr=1e-2), 20
    )
    for _ in range(10):  # where an uninterrupted run would be after 2 epochs
        ref.step()
    start, best, best_epoch = train.resume_state(fresh, opt, sched, tmp_path, 5)
    assert (start, best, best_epoch) == (3, 0.4, 1)
    assert sched.last_epoch == 10 and sched.get_last_lr() == ref.get_last_lr()
    for p, q in zip(net.state_dict().values(), fresh.state_dict().values(), strict=True):
        assert torch.equal(p, q)


def test_init_fine_tune_logs_epoch_0_and_each_round(tmp_path):
    """--init: starts from the checkpoint (epoch 0 = its validation), logs val per round."""
    import json

    for name, rnd, base in (("teacher", 0, 0), ("selfplay", 7, 500)):
        records, _, af = fake_records(80, seed=rnd)
        recs = [r | {"seed": r["seed"] + base, "dagger_round": rnd} for r in records]
        arrays, _ = pack.pack_records(recs, af)
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "chunk-00000.npz", **arrays)
    M.save(M.Net(channels=8, hidden=16), tmp_path / "init.pt")
    dirs = [str(tmp_path / n) for n in ("teacher", "selfplay")]
    train.main([*dirs, str(tmp_path / "run"), "--init", str(tmp_path / "init.pt"),
                "--epochs", "1", "--val-frac", "0.5", "--device", "cpu", "--fp32"])  # fmt: skip
    rows = [json.loads(x) for x in open(tmp_path / "run" / "log.jsonl")][1:]
    assert [r["epoch"] for r in rows] == [0, 1]
    assert all("r0_val_kl" in r and "r7_val_kl" in r for r in rows)
    assert M.load(tmp_path / "run" / "best.pt").config["channels"] == 8


def test_tap_planes_start_as_the_init_net(tmp_path):
    """add_tap: zero stem weights for the tap planes, so the outputs are the init net's; --tap
    fine-tunes from --init with the planes (epoch 0 = the init net's validation)."""
    import json

    torch.manual_seed(0)
    old = M.Net(channels=8, hidden=16).eval()
    new = M.add_tap(old, [4, 6]).eval()
    boards = (torch.rand(30, 1, 20, 10) < 0.4).float()
    tlen = torch.tensor([4, 6] * 15)
    feats = M.candidate_features(torch.arange(30) % 7, torch.full((30,), 19), torch.zeros(30),
                                 tlen, torch.arange(30) % 5)  # fmt: skip
    assert torch.equal(M.tlen_of(feats), tlen)
    dt = torch.rand(30, M.N_DT)
    with torch.no_grad():
        assert all(
            torch.equal(a, b)
            for a, b in zip(old(boards, feats, dt)[:2], new(boards, feats, dt)[:2], strict=True)
        )
        new.stem[0].weight[:, 3:] += 1  # the planes do reach the trunk
        assert not torch.equal(old(boards, feats, dt)[0], new(boards, feats, dt)[0])

    records, _, af = fake_records(80)
    recs = [r | {"timeline": "X..." if r["seed"] % 2 else "X....."} for r in records]
    arrays, _ = pack.pack_records(recs, af)
    (tmp_path / "d").mkdir()
    np.savez(tmp_path / "d" / "chunk-00000.npz", **arrays)
    M.save(old, tmp_path / "init.pt")
    for run, extra in (("plain", []), ("tap", ["--tap"])):
        train.main([str(tmp_path / "d"), str(tmp_path / run), "--init", str(tmp_path / "init.pt"),
                    "--epochs", "1", "--val-frac", "0.5", "--device", "cpu", "--fp32",
                    *extra])  # fmt: skip
    first = [json.loads(open(tmp_path / r / "log.jsonl").readlines()[1]) for r in ("plain", "tap")]
    assert first[0]["epoch"] == 0 and first[0]["val_kl"] == first[1]["val_kl"]
    assert M.load(tmp_path / "tap" / "best.pt").config["tap"] == [4, 6]
