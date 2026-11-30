import json

import pytest

from stackkit_net.engine import ENGINE_COMMIT, EngineError, engine_dir, oracle

HEADER = json.dumps({"type": "oracle", "engineCommit": ENGINE_COMMIT})


def test_done_indices_skips_finished_and_drops_partial_line(tmp_path):
    out = tmp_path / "oracle.jsonl"
    out.write_text(
        f'{HEADER}\n{{"index":3,"best":null}}\n{{"index":7,"best":null}}\n{{"index":9,"be'
    )
    assert oracle.done_indices(out) == {3, 7}
    assert out.read_text().endswith('{"index":7,"best":null}\n')  # partial line removed
    assert oracle.done_indices(tmp_path / "missing.jsonl") == set()


def test_done_indices_refuses_other_engine_commit(tmp_path):
    out = tmp_path / "oracle.jsonl"
    out.write_text('{"type":"oracle","engineCommit":"677afdf"}\n')
    with pytest.raises(EngineError):
        oracle.done_indices(out)


def test_read_positions(tmp_path):
    src = tmp_path / "pos.jsonl"
    src.write_text('{"type":"header","timeline":"X.."}\n{"index":2,"board":"b"}\n\n{"index":5}\n')
    header, positions = oracle.read_positions(src)
    assert header == '{"type":"header","timeline":"X.."}'
    assert [i for i, _ in positions] == [2, 5]
    src.write_text('{"index":2}\n{"index":2}\n')
    with pytest.raises(ValueError):
        oracle.read_positions(src)


def test_per_position_timeline_extras_and_reseed_command():
    pos = '{"index":4,"board":"20,,0","timeline":"X...","source":"student","seed":6000001}'
    assert json.loads(oracle.job_header('{"timeline":"X....."}', pos)) == {"timeline": "X..."}
    assert oracle.job_header("H", '{"index":1}') == "H"  # no own timeline: the file header
    line = '{"index":4,"board":"20,,0","bestRating":31.40}'
    out = oracle.with_extras(line, pos)
    assert out.startswith(line[:-1]) and "31.40" in out  # engine text kept
    want = {"index": 4, "board": "20,,0", "bestRating": 31.4}
    assert json.loads(out) == want | {"timeline": "X...", "source": "student", "seed": 6000001}
    assert oracle.with_extras(line, '{"index":4}') == line
    assert 'generate_oracle "$1"' in oracle.job_script(None)
    assert 'oracle_reseed 7 "$1"' in oracle.job_script(7)


@pytest.mark.docker
def test_docker_matches_published_oracle(tmp_path):
    # Position 200 of the standard set: 36 pairs, about 1 s.
    data = engine_dir() / "src/benchmark/data"
    if not data.exists():
        pytest.skip(f"no StackRabbit clone at {engine_dir()} (set STACKKIT_ENGINE_DIR)")
    src = (data / "benchmark_positions.jsonl").read_text().splitlines()
    (tmp_path / "in.jsonl").write_text(src[0] + "\n" + src[200] + "\n")
    out = tmp_path / "out.jsonl"
    assert oracle.main([str(tmp_path / "in.jsonl"), str(out), "--workers", "1"]) == 0
    header, line = map(json.loads, out.read_text().splitlines())
    published = json.loads((data / "oracle_positions.jsonl").read_text().splitlines()[200])
    assert header["engineCommit"] == ENGINE_COMMIT
    assert line["index"] == published["index"] == 200
    assert line["best"] == published["best"]
    assert oracle.main([str(tmp_path / "in.jsonl"), str(out)]) == 0  # resume: nothing to do
    assert len(out.read_text().splitlines()) == 2
