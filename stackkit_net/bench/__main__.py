"""Oracle benchmark CLI.

    uv run python -m stackkit_net.bench --agent depth0 --set standard
    uv run python -m stackkit_net.bench --agent mypkg.policy:agent --set both
    uv run python -m stackkit_net.bench --agent depth0 --set all --published DIR --extended DIR

--published DIR reads the standard/hard oracle files from DIR (re-rated at the pin) instead of
StackRabbit's; --extended DIR adds the extended set (complete batches, in pre-registered order).

The first --agent is the subject; the depth-0 and live StackRabbit baselines are added (unless
--no-baselines) and every other agent is compared with it on the same positions. Sets are
reported separately, never pooled. Writes a JSON report and prints a table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stackkit_net import engine
from stackkit_net.bench import agent as agents
from stackkit_net.bench import oracle

RERATE_NOTE = (
    "not available: StackRabbit's generate_oracle has no per-pair re-rating mode, so "
    "under-sampled choices (fewer playouts than the oracle best) are scored on their "
    "published rating and counted in n_undersampled"
)


def load(name: str, args) -> tuple[str, dict, list[dict]]:
    if name == "extended":
        return str(args.extended), *oracle.load_extended(args.extended)
    where = args.published / Path(oracle.SETS[name]).name if args.published else oracle.SETS[name]
    return str(where), *oracle.load_set(name, args.published)


def bench_set(name: str, specs: list[str], built: dict, args) -> dict:
    where, header, records = load(name, args)
    labels = oracle.strata(records)
    report = {
        "oracle_file": where,
        "oracle_engine_commit": header["engineCommit"],
        "regret_basis": f"oracle ratings from StackRabbit {header['engineCommit']}; agents on "
        f"{engine.ENGINE_COMMIT[:7]}",
        "oracle_ceiling": None,  # filled once the extended set's self-agreement run exists
        "n": len(records),
        "agents": {},
        "paired": {},
    }
    results = {}
    for spec in specs:
        print(f"[{name}] running {spec} on {len(records)} positions", file=sys.stderr)
        results[spec] = res = oracle.run(built[spec], records)
        strata = {}
        for dim, lab in labels.items():
            strata[dim] = {}
            for value in sorted(set(lab)):
                keep = [i for i, x in enumerate(lab) if x == value]
                strata[dim][value] = oracle.summarize(
                    [records[i] for i in keep], [res[i] for i in keep]
                )
        report["agents"][spec] = {
            "overall": oracle.summarize(records, res),
            "strata": strata,
            "positions": res,
        }
    for other in specs[1:]:
        report["paired"][f"{specs[0]} vs {other}"] = oracle.compare(
            results[specs[0]], results[other]
        )
    return report


def fmt(m: dict, pct: bool = True) -> str:
    if m["mean"] is None:
        return "-"
    k = 100 if pct else 1
    lo, hi = (x * k for x in m["ci"])
    return f"{m['mean'] * k:.1f} [{lo:.1f},{hi:.1f}]"


def table(name: str, rep: dict) -> str:
    out = [f"\n== {name} set (n={rep['n']}), {rep['regret_basis']} =="]
    cols = "match%", "rank1%", "decisive%", "regret", "blunder%", "top3%", "MRR"
    out.append(f"{'agent':<14}" + "".join(f"{c:>22}" for c in cols) + f"{'undersampled':>14}")
    for spec, a in rep["agents"].items():
        o = a["overall"]
        cells = [fmt(o["match"]), fmt(o["rank1"]), fmt(o["decisive_match"]),
                 fmt(o["regret"], False), fmt(o["blunder_rate"]), fmt(o["top3"]),
                 fmt(o["mrr"], False)]  # fmt: skip
        out.append(
            f"{spec:<14}" + "".join(f"{c:>22}" for c in cells) + f"{o['n_undersampled']:>14}"
        )
    for dim in ("level", "difficulty", "source"):
        for spec, a in rep["agents"].items():
            row = "  ".join(
                f"{v} n={s['n']}: {fmt(s['match'])} / {fmt(s['regret'], False)}"
                for v, s in a["strata"][dim].items()
            )
            out.append(f"  {dim:<10} {spec:<12} match / regret: {row}")
    for pair, c in rep["paired"].items():
        mc, ci = c["mcnemar"], c["regret_diff_ci"]
        out.append(
            f"  {pair}: match {c['match_diff'] * 100:+.1f} pts"
            f" (McNemar {mc['only_a']}/{mc['only_b']}, p={mc['p']:.3g},"
            f" one-sided p={mc['p_greater']:.3g}); regret {c['regret_diff']:+.2f}"
            f" [{ci[0]:+.2f},{ci[1]:+.2f}] (one-sided p={c['regret_p_lower']:.3g})"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(prog="python -m stackkit_net.bench", description=__doc__)
    p.add_argument("--agent", action="append", required=True, help="depth0, live, module:attr")
    p.add_argument(
        "--set", choices=["standard", "hard", "both", "extended", "all"], default="standard"
    )
    p.add_argument("--published", type=Path, help="dir of re-rated published oracle files")
    p.add_argument("--extended", type=Path, help="dir of extended-set oracle batch files")
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--rerate", action="store_true", help="equal-precision re-rating (no-op)")
    p.add_argument("--out", type=Path, help="JSON report path (default runs/bench/...)")
    args = p.parse_args(argv)

    specs = list(dict.fromkeys(args.agent + ([] if args.no_baselines else ["depth0", "live"])))
    built = {s: agents.load(s) for s in specs}
    sets = {"both": ["standard", "hard"], "all": ["standard", "hard", "extended"]}.get(
        args.set, [args.set]
    )
    if "extended" in sets and not args.extended:
        p.error("--set extended/all needs --extended DIR")
    if args.rerate:
        print(f"warning: --rerate is a no-op, re-rating {RERATE_NOTE}", file=sys.stderr)
    report = {
        "engine_commit": engine.ENGINE_COMMIT,
        "agents": specs,
        "rerating": RERATE_NOTE,
        "sets": {s: bench_set(s, specs, built, args) for s in sets},
    }
    stem = specs[0].replace(":", "_").replace("()", "").replace(".", "_")
    out = args.out or Path("runs/bench") / f"oracle_{stem}_{args.set}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    for s, rep in report["sets"].items():
        print(table(s, rep))
    print(f"\nreport: {out}")
    return report


if __name__ == "__main__":
    main()
