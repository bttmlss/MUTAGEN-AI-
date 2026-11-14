#!/usr/bin/env python3
"""Equations pulled out of the code, written so a move can touch them.

Value-identical to the arithmetic already in the code. Const/Var/Add/Mul/Pow
only. Nothing else is modified.

  price   = base + usage * step          marketplace price
  profit  = bounty - cost                code ranking, math reports it
  total   = bounty + cost                math ranking
  calc2   = res * passed + res * shrink  twice the calculus score
            (the live score is this, split in half; Const cannot hold 1/2)

Each one is rewritten denser than the one-line form, by an identity,
so it is the same value with sites a move can land on. The thin
priority equation was inert. These are not the thin form.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from expr import Add, Const, Mul, Pow, Var, normalize, render
from mutation import Clone


def _neg(x):
    return Mul((Const(-1), x))


def price_equation():
    """base + usage*step
    = (base + usage)*(1 + step) - usage - base*step
    """
    base, usage, step = Var("base"), Var("usage"), Var("step")
    terms = [
        Mul((Add((base, usage)), Add((Const(1), step)))),
        _neg(usage),
        _neg(Mul((base, step))),
    ]
    return Clone(normalize(Add(tuple(terms))), "PRICE")


def profit_equation():
    """bounty - cost
    = bounty - 3*cost + (cost + 1)^2 - cost^2 - 1
    """
    bounty, cost = Var("bounty"), Var("cost")
    terms = [
        bounty,
        Mul((Const(-3), cost)),
        Pow(Add((cost, Const(1))), 2),
        _neg(Pow(cost, 2)),
        Const(-1),
    ]
    return Clone(normalize(Add(tuple(terms))), "PROFIT")


def total_equation():
    """bounty + cost
    = (bounty + 1)*(cost + 1) - bounty*cost - 1
    """
    bounty, cost = Var("bounty"), Var("cost")
    terms = [
        Mul((Add((bounty, Const(1))), Add((cost, Const(1))))),
        _neg(Mul((bounty, cost))),
        Const(-1),
    ]
    return Clone(normalize(Add(tuple(terms))), "TOTAL")


def calc_equation():
    """res*passed + res*shrink, which is twice the calculus score.
    = (res + passed)*(res + shrink) - res^2 - passed*shrink
    """
    res, passed, shrink = Var("res"), Var("passed"), Var("shrink")
    terms = [
        Mul((Add((res, passed)), Add((res, shrink)))),
        _neg(Pow(res, 2)),
        _neg(Mul((passed, shrink))),
    ]
    return Clone(normalize(Add(tuple(terms))), "CALC2")


EQUATIONS = {
    "price": (price_equation, lambda e: e["base"] + e["usage"] * e["step"]),
    "profit": (profit_equation, lambda e: e["bounty"] - e["cost"]),
    "total": (total_equation, lambda e: e["bounty"] + e["cost"]),
    "calc2": (calc_equation, lambda e: e["res"] * e["passed"] + e["res"] * e["shrink"]),
}


def _val(e, env):
    if isinstance(e, Const):
        return e.n
    if isinstance(e, Var):
        return env[e.name]
    if isinstance(e, Add):
        return sum(_val(t, env) for t in e.terms)
    if isinstance(e, Mul):
        p = 1
        for f in e.factors:
            p *= _val(f, env)
        return p
    return _val(e.base, env) ** e.exp


def _env(names, rng):
    return {n: rng.randint(-6, 6) for n in names}


def check(trials=2000, seed=11):
    from fastmoves import actions_for
    from moves import MOVE_ORDER

    rng = random.Random(seed)
    names = {
        "price": ["base", "usage", "step"],
        "profit": ["bounty", "cost"],
        "total": ["bounty", "cost"],
        "calc2": ["res", "passed", "shrink"],
    }
    report = {}
    for key, (build, formula) in EQUATIONS.items():
        clone = build()
        eq = clone.equation
        bad = 0
        for _ in range(trials):
            env = _env(names[key], rng)
            if _val(eq, env) != formula(env):
                bad += 1
        sites = {}
        for move in MOVE_ORDER:
            n = len(actions_for(eq, move))
            if n:
                sites[move] = n
        report[key] = {
            "render": render(eq),
            "mismatches": bad,
            "trials": trials,
            "moves_with_sites": len(sites),
            "sites": sites,
        }
    return report


if __name__ == "__main__":
    rep = check()
    for key, row in rep.items():
        print(f"{key}: mismatches {row['mismatches']}/{row['trials']}, "
              f"moves with a site {row['moves_with_sites']}")
        print(f"  {row['render']}")
        print(f"  sites {row['sites']}")
