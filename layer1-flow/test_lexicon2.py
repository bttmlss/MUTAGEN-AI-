#!/usr/bin/env python3
"""Lexicon second-batch tests: 2 new primitives (POW_PRODUCT, POW_POW)
+ 2 new macros (MACRO7, MACRO8).

Coverage:
  - per-primitive concrete cases: build the equation, apply the move
    via moves.apply_step, assert the rendered result, assert the
    numeric value is unchanged (small recursive evaluator), and assert
    fastmoves.apply_unchecked gives the identical result.
  - site enumeration: each move finds its site (root and nested).
  - negative sites: moves that must NOT be legal where the identity
    does not apply (POW_PRODUCT on Pow(Add, n); POW_POW on Pow(Var,
    n); POW_PRODUCT on (x*y)^1, below the exp>=2 floor).
  - macros: expansion + one applied trace each.
  - fast/slow equivalence: 10 random traces (fixed seed) over a
    synthetic probe that admits the new moves; identical rendered
    states and steps, and value preserved end to end.
"""

import random
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from expr import Add, Const, Mul, Pow, Var, normalize, render
from moves import (
    MOVE_ORDER, MACROS, VOCAB, apply_step, enumerate_legal_actions,
    expand_sequence, apply_sequence, legal_names,
)
from fastmoves import apply_unchecked, apply_sequence_fast

NEW_MOVES = ("POW_PRODUCT", "POW_POW")
NEW_MACROS = ("MACRO7", "MACRO8")

VALS = {"x": 3, "y": 2, "z": 5, "w": 1, "a": 2, "b": 3}


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def eval_expr(e, vals):
    if isinstance(e, Const):
        return e.n
    if isinstance(e, Var):
        return vals[e.name]
    if isinstance(e, Add):
        return sum(eval_expr(t, vals) for t in e.terms)
    if isinstance(e, Mul):
        out = 1
        for f in e.factors:
            out *= eval_expr(f, vals)
        return out
    if isinstance(e, Pow):
        return eval_expr(e.base, vals) ** e.exp
    raise TypeError(f"cannot eval {e!r}")


def synthetic_probe():
    """An equation that admits both new moves at the top level:
    POW_PRODUCT on (x*y)^2 and POW_POW on (z^2)^2 (-> z^4)."""
    x, y, z = Var("x"), Var("y"), Var("z")
    return normalize(Add((
        Pow(Mul((x, y)), 2),
        Pow(Pow(z, 2), 2),
    )))


def run_case(name, eq, move, p, expected, vals, n_actions=None):
    """Apply one (move, k=0, p) action; assert render, fast==slow,
    and numeric value preserved."""
    acts = [a for a in enumerate_legal_actions(eq) if a[0] == move]
    if n_actions is not None:
        check(len(acts) == n_actions,
              f"{name}: expected {n_actions} {move} actions, got {len(acts)}: {acts}")
    check(len(acts) > p, f"{name}: no {move} action at p={p}: {acts}")
    action = acts[p]
    check(action[1] == 0, f"{name}: expected root site k=0, got {action}")
    out_slow = apply_step(eq, action)
    check(out_slow is not None, f"{name}: apply_step returned None for {action}")
    check(render(out_slow) == expected,
          f"{name}: expected {expected!r}, got {render(out_slow)!r}")
    out_fast = apply_unchecked(eq, *action)
    check(out_fast == out_slow,
          f"{name}: fast != slow: {render(out_fast)!r} vs {render(out_slow)!r}")
    check(eval_expr(eq, vals) == eval_expr(out_slow, vals),
          f"{name}: value changed: {eval_expr(eq, vals)} -> "
          f"{eval_expr(out_slow, vals)}")
    return f"{render(eq)} --{move}--> {render(out_slow)}"


# ---------------------------------------------------------------- vocab


def t_vocab():
    # Batch 3 (2026-11-05) added EXPAND_SQUARE + FACTOR_SQUARE and MACRO9/10:
    # 15 singles + 9 macros = 24 VOCAB items (was 13 + 7 = 20).
    # Batch 4 (2026-11-05) added EXPAND_PRODUCT + EXPAND_SQUARE_PROD
    # and MACRO11/12: 17 singles + 11 macros = 28 VOCAB items.
    # Counts moved on since (calculus, Engine E, Engine G, exp):
    # 27 singles + 13 macros = 40 VOCAB items (2026-11-09).
    # Batch 5 (2026-11-13): 30 singles + 11 macros = 41 VOCAB items.
    # Batch 6 (2026-11-13): 39 singles + 11 macros = 50 VOCAB items.
    check(len(MOVE_ORDER) == 39, f"MOVE_ORDER must have 39, got {len(MOVE_ORDER)}")
    check(len(MACROS) == 11, f"MACROS must have 11, got {len(MACROS)}")
    check(len(VOCAB) == 50, f"VOCAB must have 50, got {len(VOCAB)}")
    for m in NEW_MOVES:
        check(m in MOVE_ORDER, f"{m} missing from MOVE_ORDER")
    for m in NEW_MACROS:
        check(m in MACROS, f"{m} missing from MACROS")
    return "39 singles + 11 macros = 50 VOCAB items"


def t_macros_new():
    check(expand_sequence(["MACRO7"]) == ["POW_PRODUCT", "DISTRIBUTE"],
          "MACRO7 expansion")
    check(expand_sequence(["MACRO8"]) == ["POW_POW", "EXPAND_POW"],
          "MACRO8 expansion")
    x, y, a, b = Var("x"), Var("y"), Var("a"), Var("b")
    e7 = normalize(Mul((Pow(Mul((x, y)), 2), Add((a, b)))))
    tr7 = apply_sequence(e7, ["MACRO7"], random.Random(0))
    check([s["move"] for s in tr7["steps"]] == ["POW_PRODUCT", "DISTRIBUTE"],
          f"MACRO7 steps wrong: {tr7['steps']}")
    check(not tr7["stopped"], "MACRO7 must run to the end here")
    check(tr7["rendered"][-1] == "a*x^2*y^2 + b*x^2*y^2",
          f"MACRO7 final form wrong: {tr7['rendered'][-1]}")
    e8 = Pow(Pow(x, 2), 2)
    tr8 = apply_sequence(e8, ["MACRO8"], random.Random(0))
    check([s["move"] for s in tr8["steps"]] == ["POW_POW", "EXPAND_POW"],
          f"MACRO8 steps wrong: {tr8['steps']}")
    check(not tr8["stopped"], "MACRO8 must run to the end here")
    check(tr8["rendered"][-1] == "x*x*x*x",
          f"MACRO8 final form wrong: {tr8['rendered'][-1]}")
    check(eval_expr(e7, VALS) == eval_expr(tr7["states"][-1], VALS),
          "MACRO7 trace changed the value")
    check(eval_expr(e8, VALS) == eval_expr(tr8["states"][-1], VALS),
          "MACRO8 trace changed the value")
    return ("MACRO7/8 expand; MACRO7 runs end to end on "
            "(a+b)*(x*y)^2; MACRO8 runs end to end on (x^2)^2")


# ---------------------------------------------------------------- primitives


def t_pow_product():
    x, y, z = Var("x"), Var("y"), Var("z")
    out = []
    out.append(run_case(
        "PP1", Pow(Mul((x, y)), 2),
        "POW_PRODUCT", 0, "x^2*y^2",
        {"x": 3, "y": 2}, n_actions=1))
    out.append(run_case(
        "PP2", Pow(Mul((x, y, z)), 2),
        "POW_PRODUCT", 0, "x^2*y^2*z^2",
        {"x": 3, "y": 2, "z": 5}, n_actions=1))
    out.append(run_case(
        "PP3", Pow(Mul((Const(2), x)), 2),
        "POW_PRODUCT", 0, "4*x^2",
        {"x": 3}, n_actions=1))
    out.append(run_case(
        "PP4", Pow(Mul((x, y)), 3),
        "POW_PRODUCT", 0, "x^3*y^3",
        {"x": 2, "y": 2}, n_actions=1))
    return " | ".join(out)


def t_pow_pow():
    x = Var("x")
    out = []
    out.append(run_case(
        "PWP1", Pow(Pow(x, 3), 1),
        "POW_POW", 0, "x^3",
        {"x": 3}, n_actions=1))
    out.append(run_case(
        "PWP2", Pow(Pow(x, 2), 2),
        "POW_POW", 0, "x^4",
        {"x": 3}, n_actions=1))
    # Over the cap: (x^2)^3 would collapse to x^6, past MAX_EXP (4),
    # so the site is not offered at all.
    e_cap = Pow(Pow(x, 2), 3)
    acts_cap = [a for a in enumerate_legal_actions(e_cap) if a[0] == "POW_POW"]
    check(len(acts_cap) == 0,
          f"(x^2)^3 must have NO POW_POW action (2*3=6 > MAX_EXP 4): {acts_cap}")
    out.append("cap: (x^2)^3 has no POW_POW site")
    return " | ".join(out)


def t_sites():
    x, y, z = Var("x"), Var("y"), Var("z")
    # Root site, each move.
    e1 = Pow(Mul((x, y)), 2)
    acts1 = [a for a in enumerate_legal_actions(e1) if a[0] == "POW_PRODUCT"]
    check(len(acts1) == 1 and acts1[0] == ("POW_PRODUCT", 0, 0),
          f"(x*y)^2 must have exactly one POW_PRODUCT action: {acts1}")
    e2 = Pow(Pow(x, 2), 2)
    acts2 = [a for a in enumerate_legal_actions(e2) if a[0] == "POW_POW"]
    check(len(acts2) == 1 and acts2[0] == ("POW_POW", 0, 0),
          f"(x^2)^2 must have exactly one POW_POW action: {acts2}")
    # Nested site: (x*y)^2 inside an Add; POW_PRODUCT finds it, and
    # POW_POW has no site there (neither Pow has a Pow base).
    e3 = normalize(Add((Pow(Mul((x, y)), 2), Pow(z, 2))))
    check("POW_PRODUCT" in legal_names(e3),
          f"nested (x*y)^2 must admit POW_PRODUCT: {legal_names(e3)}")
    check("POW_POW" not in legal_names(e3),
          f"nested expr must not admit POW_POW: {legal_names(e3)}")
    # Both moves on the synthetic probe.
    synth = synthetic_probe()
    check("POW_PRODUCT" in legal_names(synth),
          f"synth probe must admit POW_PRODUCT: {legal_names(synth)}")
    check("POW_POW" in legal_names(synth),
          f"synth probe must admit POW_POW: {legal_names(synth)}")
    return "sites found (root, nested, synthetic probe)"


def t_negative_sites():
    x, y = Var("x"), Var("y")
    # (x+y)^2: base is an Add, not a Mul -> no POW_PRODUCT.
    e1 = Pow(Add((x, y)), 2)
    check("POW_PRODUCT" not in legal_names(e1),
          f"(x+y)^2 must not admit POW_PRODUCT: {legal_names(e1)}")
    check("EXPAND_POW" in legal_names(e1),
          f"(x+y)^2 must still admit EXPAND_POW: {legal_names(e1)}")
    # x^2: base is a Var, not a Pow -> no POW_POW.
    e2 = Pow(x, 2)
    check("POW_POW" not in legal_names(e2),
          f"x^2 must not admit POW_POW: {legal_names(e2)}")
    check("EXPAND_POW" in legal_names(e2),
          f"x^2 must still admit EXPAND_POW: {legal_names(e2)}")
    # (x*y)^1: below the exp>=2 floor -> no POW_PRODUCT.
    e3 = Pow(Mul((x, y)), 1)
    check("POW_PRODUCT" not in legal_names(e3),
          f"(x*y)^1 must not admit POW_PRODUCT: {legal_names(e3)}")
    # A bare Var admits nothing.
    check(enumerate_legal_actions(Var("x")) == [],
          "bare Var must have no actions")
    return "non-sites correctly rejected ((x+y)^2, x^2, (x*y)^1)"


# ---------------------------------------------------------------- fast/slow


def t_fast_slow_traces():
    rng = random.Random(20261105)
    synth = synthetic_probe()
    n = 0
    for i in range(10):
        seq = tuple(rng.choice(VOCAB) for _ in range(rng.randrange(3, 9)))
        r1 = random.Random(2000 + i)
        r2 = random.Random(2000 + i)
        slow = apply_sequence(synth, list(seq), r1)
        fast = apply_sequence_fast(synth, list(seq), r2,
                                   policy="random", illegal="stop")
        check(slow["rendered"] == fast["rendered"],
              f"synth trace {i} rendered mismatch: {seq}")
        check(slow["steps"] == fast["steps"],
              f"synth trace {i} steps mismatch: {seq}")
        check(slow["stopped"] == fast["stopped"] and
              slow["stopped_at"] == fast["stopped_at"],
              f"synth trace {i} stop mismatch: {seq}")
        check(eval_expr(slow["states"][0], VALS) ==
              eval_expr(slow["states"][-1], VALS),
              f"synth trace {i} value changed: {seq}")
        n += 1
    return f"{n} traces (synth probe) fast==slow, value preserved"


TESTS = [
    ("vocab", t_vocab),
    ("macros_new", t_macros_new),
    ("pow_product", t_pow_product),
    ("pow_pow", t_pow_pow),
    ("sites", t_sites),
    ("negative_sites", t_negative_sites),
    ("fast_slow_traces", t_fast_slow_traces),
]


def main():
    results = []
    for name, fn in TESTS:
        try:
            detail = fn()
            results.append({"test": name, "passed": True, "detail": detail})
            print(f"PASS {name}: {detail}", flush=True)
        except Exception as exc:
            results.append({"test": name, "passed": False,
                            "detail": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL {name}: {type(exc).__name__}: {exc}", flush=True)
    n_pass = sum(1 for r in results if r["passed"])
    print(f"LEXICON2 {n_pass}/{len(results)} passed", flush=True)
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
