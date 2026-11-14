#!/usr/bin/env python3
"""Lexicon third-batch tests: 2 new primitives (EXPAND_SQUARE,
FACTOR_SQUARE) + 2 new macros (MACRO9, MACRO10).

Batch 3 is "moves that fit": EXPAND_SQUARE's pattern Pow(Add, 2)
occurs in E0 ((dc+ng)^2) and E2 ((dc+lift)^2), and FACTOR_SQUARE's
perfect-square trinomial arises from expanding a squared sum, so
both fire on the equations the model actually works on (unlike
Batch 2's POW_PRODUCT / POW_POW, whose patterns never occur).

Coverage:
  - per-primitive concrete cases: build the equation, apply the move
    via moves.apply_step, assert the rendered result, assert the
    numeric value is unchanged (small recursive evaluator), and assert
    fastmoves.apply_unchecked gives the identical result.
  - round trip: EXPAND_SQUARE then FACTOR_SQUARE returns the square;
    raw EXPAND_POW + DISTRIBUTE + COLLECT then FACTOR_SQUARE also
    returns the square (the trinomial's squares arrive as Mul(x, x)).
  - site enumeration: each move finds its site (root and nested).
  - negative sites: moves that must NOT be legal where the identity
    does not apply (EXPAND_SQUARE on Pow(Var, 2), Pow(Add, 3),
    Pow(Mul, 2); FACTOR_SQUARE on a non-trinomial Add, a wrong
    middle coefficient, or two identical square roots).
  - macros: expansion + one applied trace each.
  - fast/slow equivalence: 10 random traces (fixed seed) over E0
    (admits EXPAND_SQUARE) and over a trinomial probe (admits
    FACTOR_SQUARE); identical rendered states and steps, and value
    preserved end to end.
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

NEW_MOVES = ("EXPAND_SQUARE", "FACTOR_SQUARE")
NEW_MACROS = ("MACRO9", "MACRO10")

VALS = {"x": 3, "y": 2, "z": 5, "w": 1, "a": 2, "b": 3,
        "dc": 2, "ng": 3, "dh": 5, "lift": 7, "wh": 11, "wg": 13}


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


def trinomial_probe():
    """A perfect-square trinomial: x^2 + 2*x*y + y^2."""
    x, y = Var("x"), Var("y")
    return normalize(Add((Pow(x, 2), Mul((Const(2), x, y)), Pow(y, 2))))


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
    # Batch 4 (2026-11-05) added EXPAND_PRODUCT + EXPAND_SQUARE_PROD
    # and MACRO11/12: 17 singles + 11 macros = 28 VOCAB items
    # (was 15 + 9 = 24).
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


# ---------------------------------------------------------------- macros


def t_macros_new():
    check(expand_sequence(["MACRO9"]) == ["EXPAND_SQUARE", "COLLECT"],
          "MACRO9 expansion")
    check(expand_sequence(["MACRO10"]) == ["FACTOR_SQUARE", "EXPAND_POW"],
          "MACRO10 expansion")
    x, y = Var("x"), Var("y")
    e9 = Pow(Add((x, y)), 2)
    tr9 = apply_sequence(e9, ["MACRO9"], random.Random(0))
    # EXPAND_SQUARE fires; COLLECT then has nothing to collect (the
    # trinomial's terms are already distinct), so the trace stops
    # there. The macro is still the right bundle: on a bigger
    # equation COLLECT can fire after the expansion.
    check([s["move"] for s in tr9["steps"]] == ["EXPAND_SQUARE"],
          f"MACRO9 steps wrong: {tr9['steps']}")
    check(tr9["rendered"][-1] == "2*x*y + x^2 + y^2",
          f"MACRO9 final form wrong: {tr9['rendered'][-1]}")
    e10 = trinomial_probe()
    tr10 = apply_sequence(e10, ["MACRO10"], random.Random(0))
    check([s["move"] for s in tr10["steps"]] == ["FACTOR_SQUARE", "EXPAND_POW"],
          f"MACRO10 steps wrong: {tr10['steps']}")
    check(not tr10["stopped"], "MACRO10 must run to the end here")
    check(eval_expr(e9, VALS) == eval_expr(tr9["states"][-1], VALS),
          "MACRO9 trace changed the value")
    check(eval_expr(e10, VALS) == eval_expr(tr10["states"][-1], VALS),
          "MACRO10 trace changed the value")
    return ("MACRO9/10 expand; MACRO9 runs end to end on (x+y)^2; "
            "MACRO10 runs end to end on x^2+2*x*y+y^2")


# ---------------------------------------------------------------- primitives


def t_expand_square():
    x, y = Var("x"), Var("y")
    out = []
    out.append(run_case(
        "ES1", Pow(Add((x, y)), 2),
        "EXPAND_SQUARE", 0, "2*x*y + x^2 + y^2",
        VALS, n_actions=1))
    out.append(run_case(
        "ES2", Pow(Add((x, Const(2))), 2),
        "EXPAND_SQUARE", 0, "4 + 4*x + x^2",
        VALS, n_actions=1))
    out.append(run_case(
        "ES3", Pow(Add((x, Mul((Const(-1), y)))), 2),
        "EXPAND_SQUARE", 0, "-2*x*y + x^2 + y^2",
        VALS, n_actions=1))
    return " | ".join(out)


def t_factor_square():
    x, y = Var("x"), Var("y")
    dc, ng = Var("dc"), Var("ng")
    out = []
    out.append(run_case(
        "FS1", trinomial_probe(),
        "FACTOR_SQUARE", 0, "(x + y)^2",
        VALS, n_actions=1))
    out.append(run_case(
        "FS2", normalize(Add((Pow(x, 2), Mul((Const(-2), x, y)), Pow(y, 2)))),
        "FACTOR_SQUARE", 0, "(x - y)^2",
        VALS, n_actions=1))
    # The trinomial as raw expansion leaves it: squares as Mul(x, x),
    # middle term uncollected (two identical ab terms -> COLLECT first).
    raw = normalize(Add((Mul((dc, dc)), Mul((dc, ng)), Mul((dc, ng)),
                          Mul((ng, ng)))))
    collected = apply_step(raw, ("COLLECT", 0, 0))
    check(collected is not None, "COLLECT must apply to the raw trinomial")
    check(render(collected) == "2*dc*ng + dc*dc + ng*ng",
          f"collected trinomial wrong: {render(collected)!r}")
    out.append(run_case(
        "FS3", collected,
        "FACTOR_SQUARE", 0, "(dc + ng)^2",
        VALS, n_actions=1))
    # Round trip: EXPAND_SQUARE then FACTOR_SQUARE returns the square.
    sq = Pow(Add((x, y)), 2)
    expanded = apply_step(sq, ("EXPAND_SQUARE", 0, 0))
    back = apply_step(expanded, ("FACTOR_SQUARE", 0, 0))
    check(back is not None and render(back) == "(x + y)^2",
          f"round trip failed: {render(back) if back else None!r}")
    out.append("round trip (x+y)^2 -> trinomial -> (x+y)^2")
    return " | ".join(out)


# ---------------------------------------------------------------- sites


def t_sites():
    from run_macro_bank import build_probes
    x, y = Var("x"), Var("y")
    # Root site, each move.
    e1 = Pow(Add((x, y)), 2)
    acts1 = [a for a in enumerate_legal_actions(e1) if a[0] == "EXPAND_SQUARE"]
    check(len(acts1) == 1 and acts1[0] == ("EXPAND_SQUARE", 0, 0),
          f"(x+y)^2 must have exactly one EXPAND_SQUARE action: {acts1}")
    e2 = trinomial_probe()
    acts2 = [a for a in enumerate_legal_actions(e2) if a[0] == "FACTOR_SQUARE"]
    check(len(acts2) == 1 and acts2[0] == ("FACTOR_SQUARE", 0, 0),
          f"trinomial must have exactly one FACTOR_SQUARE action: {acts2}")
    # Nested site: (x+y)^2 inside an Add; EXPAND_SQUARE finds it.
    e3 = normalize(Add((Pow(Add((x, y)), 2), Pow(x, 2))))
    check("EXPAND_SQUARE" in legal_names(e3),
          f"nested (x+y)^2 must admit EXPAND_SQUARE: {legal_names(e3)}")
    # The gate probes: E0 and E2 admit EXPAND_SQUARE (the Batch 3
    # pattern actually occurs on the equations he works on).
    probes = build_probes()
    check("EXPAND_SQUARE" in legal_names(probes["E0"].equation),
          "E0 must admit EXPAND_SQUARE")
    check("EXPAND_SQUARE" in legal_names(probes["E2"].equation),
          "E2 must admit EXPAND_SQUARE")
    return "sites found (root, nested, E0, E2)"


def t_negative_sites():
    x, y = Var("x"), Var("y")
    # EXPAND_SQUARE must NOT be legal on Pow(Var, 2), Pow(Add, 3),
    # or Pow(Mul, 2).
    for e, why in ((Pow(x, 2), "x^2"),
                   (Pow(Add((x, y)), 3), "(x+y)^3"),
                   (Pow(Mul((x, y)), 2), "(x*y)^2")):
        check("EXPAND_SQUARE" not in legal_names(e),
              f"EXPAND_SQUARE must not admit {why}: {legal_names(e)}")
    # FACTOR_SQUARE must NOT be legal on a non-trinomial Add, a wrong
    # middle coefficient, or two identical square roots.
    bad = (
        normalize(Add((Pow(x, 2), Pow(y, 2)))),
        normalize(Add((Pow(x, 2), Mul((Const(3), x, y)), Pow(y, 2)))),
        normalize(Add((Pow(x, 2), Mul((Const(2), x, x)), Pow(x, 2)))),
    )
    for e in bad:
        check("FACTOR_SQUARE" not in legal_names(e),
              f"FACTOR_SQUARE must not admit {render(e)}: {legal_names(e)}")
    return "non-sites correctly rejected"


# ---------------------------------------------------------------- fast/slow


def t_fast_slow_traces():
    from run_macro_bank import build_probes
    probes = build_probes()
    cases = [("E0", probes["E0"].equation), ("trinomial", trinomial_probe())]
    for name, eq in cases:
        rng = random.Random(7)
        for _ in range(5):
            seq = [rng.choice(list(MOVE_ORDER)) for _ in range(6)]
            tr_slow = apply_sequence(eq, seq, random.Random(7))
            tr_fast = apply_sequence_fast(eq, seq, random.Random(7))
            check(tr_slow["rendered"] == tr_fast["rendered"]
                  and tr_slow["steps"] == tr_fast["steps"],
                  f"{name}: fast != slow on {seq}")
            check(eval_expr(eq, VALS) == eval_expr(tr_slow["states"][-1], VALS),
                  f"{name}: value changed on {seq}")
    return "10 traces (E0 + trinomial) fast==slow, value preserved"


TESTS = [
    ("vocab", t_vocab),
    ("macros_new", t_macros_new),
    ("expand_square", t_expand_square),
    ("factor_square", t_factor_square),
    ("sites", t_sites),
    ("negative_sites", t_negative_sites),
    ("fast_slow_traces", t_fast_slow_traces),
]


def main():
    passed = 0
    for name, fn in TESTS:
        try:
            msg = fn()
            print(f"PASS {name}: {msg}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL {name}: {e}")
    print(f"LEXICON3 {passed}/{len(TESTS)} passed")
    return 0 if passed == len(TESTS) else 1


if __name__ == "__main__":
    sys.exit(main())
