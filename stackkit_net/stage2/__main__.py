"""Stage 2 (tasks 5.1-5.5) command line. One step per subcommand, so a chain can run them
detached and resume after a kill (every step skips work already on disk).

  gate      --report R --subject A [--baseline depth0] --games-subject G --games-baseline G0
            [--waive regret]    exit 1 (and print every number) when the gate is not met
  init      START OUT           stage-2 net (reward head, h-scaled outcome value) from stage 1
  selfplay  NET OUTDIR          seeded games with the search, recording training targets
  train     INIT OUT --selfplay DIR... [--kick PACKED...]
  eval      NET OUTDIR          oracle sets + 150 held-out games, 1-ply and with search
  promote   NEW_EVAL BEST_EVAL OUT.json   exit 0 either way; the decision is in OUT.json
  table     ROOT                results table over ROOT/iter-*
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from stackkit_net.stage2 import gate as G

GAMMA = 0.995


def selfplay_games(seed_base: int, n: int) -> list[dict]:
    from stackkit_net.stage2.play import CELLS

    return [{"seed": seed_base + i, "level": CELLS[i % 6][0], "timeline": CELLS[i % 6][1]}
            for i in range(n)]  # fmt: skip


def cmd_gate(a) -> int:
    rep = json.loads(a.report.read_text())
    g = G.gate(G.positions(rep, a.subject), G.positions(rep, a.baseline),
               G.games(a.games_subject), G.games(a.games_baseline), set(a.waive))  # fmt: skip
    g["standard_set_match"] = {
        k: rep["sets"]["standard"]["agents"][k]["overall"]["match"]["mean"]
        for k in (a.subject, a.baseline) if "standard" in rep["sets"]
    }  # fmt: skip
    print(G.describe_gate(g))
    print(f"(standard-set match, reported only: {g['standard_set_match']})")
    if a.out:
        a.out.write_text(json.dumps(g, indent=1))
    return 0 if g["pass"] else 1


def cmd_init(a) -> int:
    from stackkit_net.stage2.train import init_stage2

    init_stage2(a.start, a.out, a.vmin, a.vmax)
    return 0


def play_cfg(a, sims: int, mode: str) -> dict:
    return {"sims": sims, "m": a.m, "gamma": GAMMA, "noise": getattr(a, "noise", False),
            "max_moves": a.max_moves, "mode": mode, "nstep": getattr(a, "nstep", 0),
            "no_bootstrap": getattr(a, "no_bootstrap", False),
            "level_cap": getattr(a, "level_cap", None)}  # fmt: skip


def cmd_selfplay(a) -> int:
    from stackkit_net.stage2.play import play_games

    a.out.mkdir(parents=True, exist_ok=True)
    cfg = play_cfg(a, a.sims, f"selfplay-n{a.sims}")
    (a.out / "config.json").write_text(
        json.dumps(cfg | {"net": str(a.net), "games": a.games, "seed_base": a.seed_base}, indent=1)
    )
    s = play_games(a.net, selfplay_games(a.seed_base, a.games), a.out / "games.jsonl", cfg,
                   a.out / "data", a.concurrency, a.workers)  # fmt: skip
    with open(a.out / "speed.jsonl", "a") as f:
        f.write(json.dumps(s) + "\n")
    print(json.dumps(s))
    return 0


def cmd_train(a) -> int:
    from stackkit_net.stage2.train import train

    train(a)
    return 0


def cmd_eval(a) -> int:
    from stackkit_net.bench.__main__ import bench_set, table
    from stackkit_net.bench.oracle import compare
    from stackkit_net.stage2.play import HELD_OUT, SearchAgent, play_games

    a.out.mkdir(parents=True, exist_ok=True)
    modes = {"1ply": 0, "search": a.sims} | {f"search-n{n}": n for n in a.oracle_sims}
    rpath = a.out / "oracle.json"
    if not rpath.exists():
        built = {k: SearchAgent(a.net, n, a.m, GAMMA) for k, n in modes.items()}
        args = SimpleNamespace(published=a.published, extended=a.extended)
        rep = {"net": str(a.net), "modes": modes,
               "sets": {s: bench_set(s, list(built), built, args)
                        for s in ("standard", "hard", "extended")}}  # fmt: skip
        for b in built.values():
            b.close()
        rpath.write_text(json.dumps(rep, indent=1))
        (a.out / "oracle.txt").write_text("\n".join(table(s, r) for s, r in rep["sets"].items()))
    rep = json.loads(rpath.read_text())
    speed = {}
    for mode in ("1ply", "search"):
        out = a.out / f"games-{mode}.jsonl"
        cfg = play_cfg(a, modes[mode], f"{mode}-n{modes[mode]}" if modes[mode] else "1ply")
        held = HELD_OUT[: a.games]
        speed[mode] = play_games(a.net, held, out, cfg, None, a.concurrency, a.workers)
        if not {g["seed"] for g in held} <= set(G.games(out)):
            raise SystemExit(f"{out}: some of the {len(held)} held-out games are missing")
    summary = {"net": str(a.net), "modes": modes, "game_speed": speed, "oracle": {},
               "games": {}, "vs_baselines": {}}  # fmt: skip
    base = json.loads(a.baseline_report.read_text()) if a.baseline_report else None
    for mode in modes:
        summary["oracle"][mode] = {
            s: {k: r["agents"][mode]["overall"][k]["mean"] for k in ("match", "regret")}
            for s, r in rep["sets"].items()
        }  # fmt: skip
        if base:
            summary["vs_baselines"][mode] = {
                f"{s} vs {b}": compare(r["agents"][mode]["positions"],
                                       base["sets"][s]["agents"][b]["positions"])
                for s, r in rep["sets"].items() for b in a.baselines
            }  # fmt: skip
    for mode in ("1ply", "search"):
        gm = G.games(a.out / f"games-{mode}.jsonl")
        summary["games"][mode] = {
            "mean_lines": sum(g["lines"] for g in gm.values()) / len(gm),
            "topout": sum(g["reason"] == "topout" for g in gm.values()),
            "capped_share": sum(g["reason"] != "topout" for g in gm.values()) / len(gm),
            "survival": G.survival(gm),
        }
        for tl in sorted({g["timeline"] for g in gm.values()}):
            sub = {s: g for s, g in gm.items() if g["timeline"] == tl}
            summary["games"][mode][f"by_timeline {tl}"] = {
                "mean_lines": sum(g["lines"] for g in sub.values()) / len(sub),
                "capped_share": sum(g["reason"] != "topout" for g in sub.values()) / len(sub),
                "survival": G.survival(sub),
            }
        for name, path in a.baseline_games:
            summary["games"][mode][f"vs {name}"] = G.lines_diff(gm, G.games(Path(path)))
    (a.out / "eval.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({m: summary["oracle"][m]["extended"] for m in modes}))
    print(json.dumps({m: {k: v for k, v in g.items() if not k.startswith("vs")}
                      for m, g in summary["games"].items()}))  # fmt: skip
    return 0


def load_eval(d: Path) -> dict:
    rep = json.loads((d / "oracle.json").read_text())
    out = {}
    for mode in ("1ply", "search"):
        ag = rep["sets"]["extended"]["agents"]
        gp = d / f"games-{mode}.jsonl"
        if mode in ag and gp.exists():
            out[mode] = {"extended": ag[mode]["positions"], "games": G.games(gp)}
    return out


def cmd_promote(a) -> int:
    d = G.promote(load_eval(a.new), load_eval(a.best))
    d |= {"new": str(a.new), "best": str(a.best)}
    a.out.write_text(json.dumps(d, indent=1))
    for mode, m in d["modes"].items():
        if "regret" in m:
            r, g = m["regret"], m["games"]
            print(
                f"{mode}: regret {r['a']:.2f} vs {r['b']:.2f} diff {r['diff']:+.2f} "
                f"[{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}] < {r['threshold']:+.2f}? "
                f"{r['pass']} | lines {g['a']:.1f} vs {g['b']:.1f} diff {g['diff']:+.1f} "
                f"[{g['ci'][0]:+.1f},{g['ci'][1]:+.1f}] > {g['threshold']:+.1f}? {g['pass']}"
            )
        else:
            print(f"{mode}: {m['why']}")
    print("PROMOTE" if d["promote"] else "REJECT")
    return 0


def cmd_table(a) -> int:
    rows = [
        "| iter | mode | ext match | ext regret | std match | hard match | lines/game "
        "| top-outs | decision | self-play | cost (h) |",
        "|" + "---|" * 11,
    ]
    for it in sorted(a.root.glob("iter-*"), key=lambda p: int(p.name.split("-")[1])):
        ev = it / "eval" / "eval.json"
        if not ev.exists():
            continue
        e = json.loads(ev.read_text())
        dec = it / "decision.json"
        decision = (("accepted" if json.loads(dec.read_text())["promote"] else "rejected")
                    if dec.exists() else "-")  # fmt: skip
        cost = json.loads((it / "cost.json").read_text()) if (it / "cost.json").exists() else {}
        sp = json.loads((it / "selfplay" / "config.json").read_text()) if (
            it / "selfplay" / "config.json").exists() else {}  # fmt: skip
        for mode in ("1ply", "search"):
            o, g = e["oracle"][mode], e["games"][mode]
            rows.append(
                f"| {it.name} | {mode} (n={e['modes'][mode]}) | "
                f"{o['extended']['match'] * 100:.1f} | {o['extended']['regret']:.2f} | "
                f"{o['standard']['match'] * 100:.1f} | {o['hard']['match'] * 100:.1f} | "
                f"{g['mean_lines']:.1f} | {g['topout']} | {decision} | "
                f"{sp.get('games', '-')} games, n={sp.get('sims', '-')} | "
                f"{sum(cost.values()) / 3600:.2f} |"
            )
    print("\n".join(rows))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m stackkit_net.stage2",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gate")
    p.add_argument("--report", type=Path, required=True, help="bench report with --set all")
    p.add_argument("--subject", required=True)
    p.add_argument("--baseline", default="depth0")
    p.add_argument("--games-subject", type=Path, required=True)
    p.add_argument("--games-baseline", type=Path, required=True)
    p.add_argument("--waive", action="append", default=[], choices=("match", "regret", "games"))
    p.add_argument("--out", type=Path)
    p = sub.add_parser("init")
    p.add_argument("start", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--vmin", type=float, default=-1.0, help="value range in h(x) units")
    p.add_argument("--vmax", type=float, default=30.0)

    def play_args(p):
        p.add_argument("--m", type=int, default=3, help="root candidates (Gumbel top-m)")
        p.add_argument("--max-moves", type=int, default=1000)
        p.add_argument("--level-cap", type=int, help="end a game when this level is reached "
                       "(49: the community-standard format)")  # fmt: skip
        p.add_argument("--concurrency", type=int, default=64)
        p.add_argument("--workers", type=int, default=12, help="afterstates processes")

    p = sub.add_parser("selfplay")
    p.add_argument("net", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--seed-base", type=int, required=True)
    p.add_argument("--sims", type=int, default=8)
    p.add_argument("--noise", action="store_true", help="Gumbel noise at the root (training)")
    p.add_argument("--nstep", type=int, default=20, help="0 = until the game ends")
    p.add_argument("--no-bootstrap", action="store_true", help="value head not trained yet")
    play_args(p)
    p = sub.add_parser("train")
    p.add_argument("init", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--selfplay", type=Path, nargs="+", required=True)
    p.add_argument("--kick", type=Path, nargs="*", default=[])
    p.add_argument("--kl-weight", type=float, default=1.0)
    p.add_argument("--value-weight", type=float, default=0.5)
    p.add_argument("--reward-weight", type=float, default=0.1)
    p.add_argument("--tau", type=float, default=4.9)
    p.add_argument("--rating-floor", type=float, default=-1000.0)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--gpu-mem-gb", type=float, default=3.5)
    p = sub.add_parser("eval")
    p.add_argument("net", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sims", type=int, default=8)
    p.add_argument("--oracle-sims", type=int, nargs="*", default=[], help="extra oracle modes")
    p.add_argument("--games", type=int, default=150, help="first N held-out seeds (smoke tests)")
    p.add_argument("--published", type=Path, required=True)
    p.add_argument("--extended", type=Path, required=True)
    p.add_argument("--baseline-report", type=Path, help="bench report with the baselines")
    p.add_argument("--baselines", nargs="*", default=["depth0", "live"])
    p.add_argument("--baseline-games", nargs=2, action="append", default=[],
                   metavar=("NAME", "JSONL"))  # fmt: skip
    play_args(p)
    p = sub.add_parser("promote")
    p.add_argument("new", type=Path)
    p.add_argument("best", type=Path)
    p.add_argument("out", type=Path)
    p = sub.add_parser("table")
    p.add_argument("root", type=Path)
    a = ap.parse_args(argv)
    return globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    sys.exit(main())
