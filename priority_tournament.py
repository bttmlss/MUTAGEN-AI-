#!/usr/bin/env python3
"""Priority tournament.

Candidates are rewritten priority equations. The old equation is the
opponent, not a checksum. A candidate wins only when a search that
uses it names a champion with more repeats than the search that uses
bounty - avg_cost. If none do, the checkpoint / scorched-earth race
breaks the tie. Calculus is not in this tournament.
"""
import random

from abc_tournament import evaluate_candidate
from code_eval import eval_prog
from expr import Add, Const, Mul, Pow, Var, normalize, render
from fitback_gate import ORIGINAL_PRIORITY
from layer1_repeat_round import race_after_tie, score_one, spawn
from marketplace import Marketplace
from moves import apply_sequence
from mutation import point_edit
from run_design_b import build_probes

PARENT = ("EXPAND_POW", "DISTRIBUTE", "SUM_CUBES")


def fat_priority():
    """Same value as bounty - avg_cost, written so algebra moves have
    a power to expand. (b+1)^2 - b^2 - 2b - 1 + b - c."""
    b, c = Var("bounty"), Var("avg_cost")
    neg = lambda x: Mul((Const(-1), x))
    return normalize(Add((
        Pow(Add((b, Const(1))), 2),
        neg(Pow(b, 2)),
        Mul((Const(-2), b)),
        Const(-1),
        b,
        neg(c),
    )))


def priority_value(tree, bounty, cost):
    return float(eval_prog(tree, {"bounty": bounty, "avg_cost": cost}))


def same_value(tree, points=((0, 1), (1, 1), (2, 1.4), (4, 3))):
    for b, c in points:
        if abs(priority_value(tree, b, c) - (b - c)) > 1e-9:
            return False
    return True


def changed_trees(base, rng, n=12):
    """Apply algebra sequences. Keep trees that actually change."""
    out = []
    seen = set()
    fuel = list(PARENT)
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        seq = tuple(point_edit(fuel, rng))
        tr = apply_sequence(base, seq, random.Random(tries))
        tree = tr["states"][-1]
        if tree == base or not tr["steps"]:
            continue
        key = render(tree)
        if key in seen:
            continue
        seen.add(key)
        try:
            priority_value(tree, 1, 1)
        except Exception:
            continue
        out.append((seq, tree, [s["move"] for s in tr["steps"] if s["changed"]]))
    return out


def name_one(rows, key):
    best = max(r[key] for r in rows)
    winners = [r for r in rows if r[key] == best]
    if len(winners) != 1:
        return None, winners
    return winners[0], winners


def main():
    probes = build_probes()
    base = fat_priority()
    print("old:", render(ORIGINAL_PRIORITY))
    print("fat:", render(base))
    print("fat equals old", same_value(base))
    field = spawn(PARENT, 40, 11)
    market = Marketplace()
    for seq in field:
        market.record(tuple(seq))
    live = []
    for seq in field:
        s = score_one(seq, probes)
        if s["out"]:
            continue
        ev = evaluate_candidate(tuple(seq), probes)
        s["bounty"] = float(ev["total_bounty_6"])
        s["cost"] = market.avg_cost(tuple(seq))
        s["old"] = s["bounty"] - s["cost"]
        live.append(s)
    print(f"live {len(live)}")
    old, _old_tied = name_one(live, "old")
    if old is None:
        print("old priority did not name one champion")
        old_reps = max(r["repeats"] for r in live)
    else:
        old_reps = old["repeats"]
        print(f"old names repeats {old_reps}  {old['seq']}")
    best = None
    rng = random.Random(7)
    for seq, tree, fired in changed_trees(base, rng):
        for row in live:
            row["new"] = priority_value(tree, row["bounty"], row["cost"])
        picked, winners = name_one(live, "new")
        reps = winners[0]["repeats"]
        upgraded = picked is not None and reps > old_reps
        print(f"  changed {not same_value(tree)} reps {reps} "
              f"named {len(winners)} upgrade {upgraded}  "
              f"fired {fired}  {list(seq)}")
        if upgraded and (best is None or reps > best[0]):
            best = (reps, list(seq), render(tree), picked["seq"])
    if best is None:
        print("no upgrade")
        top = max(r["repeats"] for r in live)
        tied = [tuple(r["seq"]) for r in live if r["repeats"] == top]
        winner, info = race_after_tie(PARENT, tied, probes)
        print("tiebreaker", {k: info[k] for k in info if k != "varied"})
        if info.get("varied"):
            print("varied", info["varied"])
        print("champion", winner)
        return
    print("UPGRADE")
    print(" repeats", best[0], "was", old_reps)
    print(" sequence", best[1])
    print(" equation", best[2])
    print(" search champion", best[3])


if __name__ == "__main__":
    main()
