"""Stage-2 entry gate (task 5.1) and the per-iteration promotion rule (task 5.4).

Gate (self-improvement spec), subject vs depth-0 on the same positions and seeds:
  match   one-sided exact McNemar at alpha = 0.05, applied sequentially over the extended set's
          pre-ordered batches of 200: a look after every complete batch, each at alpha / 10
          (Bonferroni over the at most 10 looks, valid whatever look stops it)
  regret  paired-bootstrap 95% interval of (subject - depth-0) regret entirely below 0
  games   lines per game non-inferior: the paired-bootstrap 95% interval of (subject -
          baseline) mean lines lies above -10% of the baseline's mean (the 10% difference the
          game-evaluation spec sizes its seed count for)
A criterion may be waived only explicitly (--waive), and the waiver is printed and recorded.

Promotion: a new iteration replaces the best only if, in every play mode evaluated for the
best (1-ply and search), it is non-inferior on the extended set's paired regret (95% interval
of new - best below +10% of the best's mean regret) and on the held-out games (as above). A
mode with no results for the new network counts as a failure.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from stackkit_net.bench import stats

ALPHA, LOOKS, BATCH, MARGIN = 0.05, 10, 200, 0.10


def sequential_mcnemar(a: list[dict], b: list[dict], alpha=ALPHA, looks=LOOKS, batch=BATCH):
    """Looks after each complete batch of the pre-ordered set (by oracle index)."""
    idx = np.array([r["index"] for r in a])
    if [r["index"] for r in b] != idx.tolist():
        raise ValueError("results are not paired position by position")
    ma, mb = (np.array([r["match"] for r in x], bool) for x in (a, b))
    out = []
    for k in range(1, looks + 1):
        keep = idx <= k * batch  # extended-set indices run 1..2000 in batch order
        if keep.sum() == 0 or (k > 1 and keep.sum() == out[-1]["n"]):
            break
        mc = stats.mcnemar(ma[keep], mb[keep])
        out.append({"look": k, "n": int(keep.sum()), "p_greater": mc["p_greater"],
                    "only_a": mc["only_a"], "only_b": mc["only_b"]})  # fmt: skip
    passed = next((o["look"] for o in out if o["p_greater"] < alpha / looks), None)
    return {"looks": out, "threshold": alpha / looks, "pass": passed is not None,
            "stopped_at_look": passed, "match_diff": float(ma.mean() - mb.mean())}  # fmt: skip


def regret_diff(a: list[dict], b: list[dict]) -> dict:
    d = np.array([x["regret"] - y["regret"] for x, y in zip(a, b, strict=True)])
    ra, rb = (float(np.mean([r["regret"] for r in x])) for x in (a, b))
    return {"diff": float(d.mean()), "ci": stats.ci(d), "a": ra, "b": rb}


def lines_diff(a: dict, b: dict) -> dict:
    """a, b: seed -> game-end record. Paired by seed."""
    seeds = sorted(set(a) & set(b))
    x = np.array([b[s]["lines"] for s in seeds], float)
    y = np.array([a[s]["lines"] for s in seeds], float)
    return {"n": len(seeds), "a": float(y.mean()), "b": float(x.mean()),
            "diff": float((y - x).mean()), "ci": stats.ci(y - x)}  # fmt: skip


def games_noninferior(a: dict, b: dict, margin=MARGIN) -> dict:
    g = lines_diff(a, b)
    g["threshold"] = -margin * g["b"]
    g["pass"] = g["n"] > 0 and g["ci"][0] > g["threshold"]
    return g


def regret_noninferior(a: list[dict], b: list[dict], margin=MARGIN) -> dict:
    r = regret_diff(a, b)
    r["threshold"] = margin * r["b"]
    r["pass"] = r["ci"][1] < r["threshold"]
    return r


def positions(report: Path | dict, agent: str, oracle_set: str = "extended") -> list[dict]:
    rep = json.loads(Path(report).read_text()) if not isinstance(report, dict) else report
    return rep["sets"][oracle_set]["agents"][agent]["positions"]


def games(path: Path) -> dict:
    return {r["seed"]: r for r in map(json.loads, open(path))}


def gate(ext_subject, ext_baseline, games_subject, games_baseline, waive=()) -> dict:
    out = {
        "match": sequential_mcnemar(ext_subject, ext_baseline),
        "regret": regret_diff(ext_subject, ext_baseline),
        "games": games_noninferior(games_subject, games_baseline),
    }
    out["regret"] |= {"threshold": 0.0, "pass": out["regret"]["ci"][1] < 0}
    out["waived"] = sorted(waive)
    out["pass"] = all(out[k]["pass"] or k in waive for k in ("match", "regret", "games"))
    return out


def promote(new: dict, best: dict, margin=MARGIN) -> dict:
    """new/best: {mode: {"extended": positions, "games": seed -> record}}. Every mode of the
    best must be non-inferior in the new network."""
    out, ok = {}, True
    for mode, b in best.items():
        n = new.get(mode)
        if not n:
            out[mode] = {"pass": False, "why": "not evaluated"}
            ok = False
            continue
        r = regret_noninferior(n["extended"], b["extended"], margin)
        g = games_noninferior(n["games"], b["games"], margin)
        out[mode] = {"regret": r, "games": g, "pass": r["pass"] and g["pass"]}
        ok &= out[mode]["pass"]
    return {"modes": out, "promote": bool(ok), "margin": margin}


def describe_gate(g: dict) -> str:
    m, r, s = g["match"], g["regret"], g["games"]
    look = m["looks"][-1]
    lines = [
        f"match: {m['match_diff'] * 100:+.1f} pts, McNemar {look['only_a']}/{look['only_b']} "
        f"at n={look['n']}, one-sided p={look['p_greater']:.3g} (threshold per look "
        f"{m['threshold']:.3g}; passed at look {m['stopped_at_look']}) -> "
        f"{'PASS' if m['pass'] else 'FAIL'}",
        f"regret: {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] (must lie below 0) -> "
        f"{'PASS' if r['pass'] else 'FAIL'}",
        f"games: lines {s['a']:.1f} vs {s['b']:.1f}, diff {s['diff']:+.1f} "
        f"[{s['ci'][0]:+.1f}, {s['ci'][1]:+.1f}] (lower bound must exceed "
        f"{s['threshold']:+.1f}) -> {'PASS' if s['pass'] else 'FAIL'}",
    ]
    if g["waived"]:
        lines.append(f"WAIVED by explicit flag: {', '.join(g['waived'])}")
    lines.append(f"gate: {'MET' if g['pass'] else 'NOT MET'}")
    return "\n".join(lines)
