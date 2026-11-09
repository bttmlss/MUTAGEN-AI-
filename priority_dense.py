#!/usr/bin/env python3
"""priority_dense: a denser, VALUE-IDENTICAL writing of the search-priority
equation, built only from Const/Var/Add/Mul/Pow (no new node types).

    priority = wh*dc + wg*ng - lift - wdh*dh       (lift is an atomic Var)

Every piece below is an exact polynomial identity (checked by random
substitution in the self-check), so the dense form equals the original
for ALL inputs. Nothing is added to or removed from the value.

  1. weighted part   wh*dc + wg*ng
        = (wh+wg)*(dc+ng) - wh*ng - wg*dc
  2. lift part       -lift
        = -3*lift + (lift+1)^2 - lift^2 - 1
  3. penalty part    -wdh*dh
        = -wdh*(dh^2 + 2*dh + 1) + wdh*dh^2 + wdh*dh + wdh

Does NOT touch expr.py, moves.py, detectors, gate, loop, or any probe.
Drop in next to seed_probe_clones(); run this file for the self-check.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "mutagen-bundle"))
sys.path.insert(0, "mutagen-bundle")

from expr import Add, Const, Mul, Pow, Var, normalize, render
from mutation import Clone


def priority_dense():
    wh, dc, wg, ng = Var("wh"), Var("dc"), Var("wg"), Var("ng")
    lift, dh, wdh = Var("lift"), Var("dh"), Var("wdh")
    neg = lambda x: Mul((Const(-1), x))

    weighted = [
        Mul((Add((wh, wg)), Add((dc, ng)))),   # sum inside a product
        neg(Mul((wh, ng))),
        neg(Mul((wg, dc))),
    ]
    lift_part = [
        Mul((Const(-3), lift)),                # coefficient > 1
        Pow(Add((lift, Const(1))), 2),         # squared sum
        neg(Pow(lift, 2)),
        Const(-1),
    ]
    penalty = [
        Mul((Const(-1), wdh,
             Add((Pow(dh, 2), Mul((Const(2), dh)), Const(1))))),  # perfect-square trinomial in a product
        Mul((wdh, Pow(dh, 2))),
        Mul((wdh, dh)),
        wdh,
    ]
    return Clone(normalize(Add(tuple(weighted + lift_part + penalty))), "PRIORITY_DENSE")


# ------------------------------------------------------------ self-check
def _val(e, env):
    if isinstance(e, Const): return e.n
    if isinstance(e, Var): return env[e.name]
    if isinstance(e, Add): return sum(_val(t, env) for t in e.terms)
    if isinstance(e, Mul):
        p = 1
        for f in e.factors: p *= _val(f, env)
        return p
    return _val(e.base, env) ** e.exp


if __name__ == "__main__":
    from detectors import assess_trace
    from fastmoves import actions_for, apply_sequence_fast
    from moves import MOVE_ORDER

    c = priority_dense()
    e = c.equation
    print("dense:", render(e))
    names = "wh dc wg ng lift dh wdh".split()
    same = all(
        _val(e, env) == env["wh"]*env["dc"] + env["wg"]*env["ng"] - env["lift"] - env["wdh"]*env["dh"]
        for env in ({n: random.randint(-20, 20) for n in names} for _ in range(5000)))
    print("value identical on 5000 random inputs:", same)
    print("\nlegal sites per single:")
    for m in MOVE_ORDER:
        print(f"  {m:20s} {len(actions_for(e, m))}")
    M0 = ["EXPAND_POW", "DISTRIBUTE", "COLLECT"]
    print("\nM0 over 300 seeds:")
    tally = {}
    for s in range(300):
        a = assess_trace(apply_sequence_fast(e, M0, random.Random(s)), M0)
        k = (a["pass"], a["bounty"], a["stopped"])
        tally[k] = tally.get(k, 0) + 1
    print("  (pass, bounty, stalled-early):count ->", tally)
    tr = apply_sequence_fast(e, M0, random.Random(0))
    a = assess_trace(tr, M0)
    print("\nM0 trace, seed 0:")
    for i, r in enumerate(tr["rendered"]): print(f"  [{i}] {r}")
    print("  distinct:", a["distinct"], "pass:", a["pass"], "bounty:", a["bounty"], "complex:", a["complex"])
