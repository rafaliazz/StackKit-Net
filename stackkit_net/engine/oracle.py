"""Run StackRabbit's generate_oracle in the Linux Docker image, one position per container.

Input: a StackRabbit benchmark-format JSONL (optional header line with "timeline", then one line
per position with an explicit "index"; a position's own "timeline" overrides the header's).
Output: oracle JSONL per StackRabbit's src/benchmark/oracle_format.md, with the full pinned
engine commit in the header. Input fields the engine does not echo (e.g. "timeline", "source")
are appended to each position line, so lines stay self-contained. Position lines
are appended as they finish (completion order, keyed by "index"). Re-running skips positions
already in the output. A failed job is retried once, then recorded in OUT.failed.jsonl and the run
exits 1; failed positions are retried on the next run.

--sequence-seed S rates on independent playout sequences (engine_drivers/oracle_reseed, drawn
from StackRabbit's transition table by mt19937(S)) instead of the canonical batches; the header
records "sequenceSeed". Used for the oracle self-agreement (ceiling) run.

Build the image first: docker build -f docker/oracle.Dockerfile -t stackkit-oracle .
Usage: uv run python -m stackkit_net.engine.oracle IN.jsonl OUT.jsonl [--workers N] [--image NAME]
       [--sequence-seed S]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from stackkit_net.engine import ENGINE_COMMIT, EngineError

IMAGE = "stackkit-oracle"
STAMP = "/opt/stackrabbit/stackkit_stamp.txt"
# generate_oracle reads and appends to fixed paths relative to its working directory.
JOB = (
    "set -e; mkdir -p src/benchmark/data; "
    "cat > src/benchmark/data/hard_benchmark_positions.jsonl; "
    '{cmd} "$1" "$1" >&2; '
    "cat src/benchmark/data/oracle_positions.jsonl"
)


def job_script(sequence_seed: int | None) -> str:
    cmd = "generate_oracle" if sequence_seed is None else f"oracle_reseed {int(sequence_seed)}"
    return JOB.format(cmd=cmd)


def with_extras(line: str, position: str) -> str:
    """Engine position line + the input fields it does not echo, keeping the engine's text."""
    engine_keys = json.loads(line).keys()
    extras = {k: v for k, v in json.loads(position).items() if k not in engine_keys}
    if not extras:
        return line
    return line[:-1] + "," + json.dumps(extras, separators=(",", ":"))[1:]


def job_header(header: str, position: str) -> str:
    timeline = json.loads(position).get("timeline")
    # compact: StackRabbit's extractStringField expects the value right after `"timeline":`
    return header if timeline is None else json.dumps({"timeline": timeline}, separators=(",", ":"))


def read_positions(path: Path) -> tuple[str, list[tuple[int, str]]]:
    """(header line or a default one, [(index, raw line)]) from a benchmark-format JSONL."""
    header, positions, seen = '{"timeline":"X....."}', [], set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if "index" not in record:
            header = line
            continue
        index = record["index"]
        if not isinstance(index, int) or index < 1 or index in seen:
            raise ValueError(f"{path}: bad or duplicate index {index!r}")
        seen.add(index)
        positions.append((index, line))
    return header, positions


def done_indices(out: Path) -> set[int]:
    """Indices already in the output. Drops a trailing partial line left by an interrupted run.
    Refuses output written by a different engine commit."""
    if not out.exists():
        return set()
    text = out.read_text()
    if not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
        out.write_text(text, newline="\n")
    done = set()
    for line in text.splitlines():
        record = json.loads(line)
        if "index" in record:
            done.add(record["index"])
        elif record.get("engineCommit") != ENGINE_COMMIT:
            raise EngineError(
                f"{out} was made by engine {record.get('engineCommit')}, pin is {ENGINE_COMMIT}"
            )
    return done


def check_image(image: str) -> None:
    cmd = ["docker", "run", "--rm", image, "cat", STAMP]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise EngineError(
            f"cannot run image {image} (exit {r.returncode}): {r.stderr.strip()}\n"
            "build it: docker build -f docker/oracle.Dockerfile -t stackkit-oracle ."
        )
    if r.stdout.strip() != ENGINE_COMMIT:
        raise EngineError(f"image {image} built from {r.stdout.strip()}, pin is {ENGINE_COMMIT}")


def run_job(image: str, header: str, index: int, line: str, timeout: float, script: str = ""):
    """(oracle header dict, raw oracle line, seconds) for one position; EngineError on failure."""
    name = f"stackkit-oracle-{os.getpid()}-{index}-{time.monotonic_ns()}"
    script = script or job_script(None)
    cmd = ["docker", "run", "--rm", "-i", "--name", name, image, "sh", "-c", script, "job"]
    cmd.append(str(index))
    start = time.monotonic()
    try:
        r = subprocess.run(
            cmd, input=f"{header}\n{line}\n", capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as e:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        raise EngineError(f"position {index}: timed out after {timeout} s") from e
    seconds = time.monotonic() - start
    if r.returncode != 0:
        raise EngineError(f"position {index}: exit {r.returncode}: {r.stderr.strip()[-500:]}")
    # Keep the engine's own text for position lines: it prints ratings with %.2f.
    try:  # any bad output is this position's failure (retried, logged), never the whole run's
        records = [(raw, json.loads(raw)) for raw in r.stdout.splitlines() if raw.strip()]
    except ValueError as e:
        raise EngineError(f"position {index}: unparsable output ({e}): {r.stdout[:300]!r}") from e
    lines = [raw for raw, rec in records if rec.get("index") == index]
    headers = [rec for _, rec in records if rec.get("type") == "oracle"]
    if len(lines) != 1 or len(headers) != 1:
        raise EngineError(f"position {index}: unexpected output: {r.stdout[:300]!r}")
    return headers[0], with_extras(lines[0], line), seconds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("positions", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per position")
    ap.add_argument("--sequence-seed", type=int, help="independent playout sequences (ceiling)")
    args = ap.parse_args(argv)

    header, positions = read_positions(args.positions)
    done = done_indices(args.out)
    todo = [(i, line) for i, line in positions if i not in done]
    print(f"{len(positions)} positions, {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return 0
    check_image(args.image)
    script = job_script(args.sequence_seed)
    per_position = any("timeline" in json.loads(line) for _, line in positions)

    def attempt(index, line):
        job = (args.image, job_header(header, line), index, line, args.timeout, script)
        try:
            return run_job(*job)
        except EngineError as e:
            print(f"retrying: {e}", file=sys.stderr, flush=True)
            return run_job(*job)

    failed = []
    fail_path = args.out.with_name(args.out.name + ".failed.jsonl")
    with (
        ThreadPoolExecutor(args.workers) as pool,
        args.out.open("a", newline="\n") as out,
    ):
        jobs = {pool.submit(attempt, i, line): i for i, line in todo}
        for job in as_completed(jobs):
            index = jobs[job]
            try:
                oracle_header, line, seconds = job.result()
            except EngineError as e:
                failed.append(index)
                with fail_path.open("a", newline="\n") as fail_log:
                    fail_log.write(json.dumps({"index": index, "error": str(e)}) + "\n")
                print(f"FAILED {e}", file=sys.stderr, flush=True)
                continue
            if out.tell() == 0:
                oracle_header |= {
                    "source": str(args.positions),
                    "engineCommit": ENGINE_COMMIT,
                    "date": time.strftime("%Y-%m-%d"),
                    "notes": "generate_oracle in docker/oracle.Dockerfile (Linux g++)",
                }
                if per_position:
                    oracle_header["timeline"] = "per-position"
                if args.sequence_seed is not None:
                    oracle_header["sequenceSeed"] = args.sequence_seed
                    oracle_header["notes"] = (
                        "engine_drivers/oracle_reseed (generate_oracle on independent playout "
                        f"sequences, mt19937({args.sequence_seed})) in docker/oracle.Dockerfile"
                    )
                out.write(json.dumps(oracle_header, separators=(",", ":")) + "\n")
            out.write(line + "\n")
            out.flush()
            print(f"[pos {index}] {seconds:.1f} s, best {json.loads(line)['best']}", flush=True)
    if failed:
        print(f"{len(failed)} failed: {sorted(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
