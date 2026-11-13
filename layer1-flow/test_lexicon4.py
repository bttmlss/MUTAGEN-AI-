#!/usr/bin/env python3
"""Lexicon fourth-batch tests: 2 new primitives (EXPAND_PRODUCT,
EXPAND_SQUARE_PROD) + 2 new macros (MACRO11, MACRO12).

Batch 4 is "more operations": the model used the Batch 2/3 moves only
in a minority of micro-champ rounds and never banked or crowned them,
so it likely did not find them useful — give it more tools, but only
ones whose patterns occur (gap analysis first). EXPAND_PRODUCT's
pattern Mul(>=2 Add) occurs on E1 (3*(dc+ng)*(lift-dh)) and 74 times
across micro-champ traces; EXPAND_SQUARE_PROD's pattern
Mul(Add, Pow(Add,2)) occurs on E0 itself ((wg+wh)*(dc+ng)^2) and 536
times across micro-champ traces. Rejected after measurement: SPLIT_SUM
(normalize flattens nested Adds, so it would be a no-op), GROUP_FACTOR
(0 hits), two-variable non-square quadratics (0 hits), EXPAND_CUBE /
Pow(Add,3) (0 hits), combining powers of the same base with different
exponents (0 hits, even though COMBINE_POW does not handle x^2*x^3),
non-monic quadratics (0 hits), conjugate products (9 hits, but already
covered by EXPAND_PRODUCT).

Coverage:
  - per-primitive concrete cases: build the equation, apply the move
    via moves.apply_step, assert the rendered result, assert the
    numeric value is unchanged (small recursive evaluator), and assert
    fastmoves.apply_unchecked gives the identical result.
  - p-index: EXPAND_SQUARE_PROD on a product with two squared sums
    expands the one p selects.
  - macros: expansion + one applied trace each (MACRO11 on a
    conjugate product reaches a difference of squares via COLLECT).
  - site enumeration: each move finds its site (root, nested, E1, E0).
  - negative sites: moves that must NOT be legal where the pattern
    does not apply (EXPAND_PRODUCT on a Mul with <2 Add factors;
    EXPAND_SQUARE_PROD on a Mul with no Add factor or no squared sum).
  - fast/slow equivalence: 10 random traces (fixed seed) over E1
    (admits EXPAND_PRODUCT) and E0 (admits EXPAND_SQUARE_PROD);
    identical rendered states and steps, and value preserved end to
    end.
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
from run_design_b import build_probes

NEW_MOVES = ("EXPAND_PRODUCT", "EXPAND_SQUARE_PROD")
NEW_MACROS = ("MACRO11", "MACRO12")

VALS = {"x": 3, "y": 2, "z": 5, "w": 1, "a": 2, "b": 3,
        "c": 5, "d": 7, "e": 11, "f": 13,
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


def t_vocab():
    # Counts moved on since Batch 4 (calculus, Engine E, Engine G, exp):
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
    check(expand_sequence(["MACRO11"]) == ["EXPAND_PRODUCT", "COLLECT"],
          "MACRO11 expansion")
    check(expand_sequence(["MACRO12"]) == ["EXPAND_SQUARE_PROD", "COLLECT"],
          "MACRO12 expansion")
    a, b = Var("a"), Var("b")
    # MACRO11 on a conjugate product: expand, then COLLECT cancels
    # the cross terms, leaving a difference of squares.
    e11 = normalize(Mul((Add((a, b)), Add((a, Mul((Const(-1), b)))))))
    tr11 = apply_sequence(e11, ["MACRO11"], random.Random(0))
    check([s["move"] for s in tr11["steps"]] == ["EXPAND_PRODUCT", "COLLECT"],
          f"MACRO11 steps wrong: {tr11['steps']}")
    check(not tr11["stopped"], "MACRO11 must run to the end here")
    check(tr11["rendered"][-1] == "-b*b + a*a",
          f"MACRO11 final form wrong: {tr11['rendered'][-1]}")
    # MACRO12 on (wg+wh)*(dc+ng)^2: COLLECT has nothing to collect
    # after the expansion (terms are distinct), so only the first
    # step fires — same as Batch 3's MACRO9 note.
    wg, wh, dc, ng = Var("wg"), Var("wh"), Var("dc"), Var("ng")
    e12 = normalize(Mul((Add((wg, wh)), Pow(Add((dc, ng)), 2))))
    tr12 = apply_sequence(e12, ["MACRO12"], random.Random(0))
    check([s["move"] for s in tr12["steps"]] == ["EXPAND_SQUARE_PROD"],
          f"MACRO12 steps wrong: {tr12['steps']}")
    # COLLECT has no legal action after the expansion (the three
    # terms have distinct monomials), so the trace stops there —
    # expected, same as Batch 3's MACRO9 note. The macro still
    # did its work: the square-product is expanded.
    check(tr12["stopped"] and tr12["stopped_at"] == ("MACRO12", "COLLECT"),
          f"MACRO12 should stop at COLLECT (nothing to collect): {tr12.get('stopped_at')}")
    check(tr12["rendered"][-1] ==
          "(wg + wh)*dc^2 + (wg + wh)*ng^2 + 2*dc*ng*(wg + wh)",
          f"MACRO12 final form wrong: {tr12['rendered'][-1]}")
    check(eval_expr(e11, VALS) == eval_expr(tr11["states"][-1], VALS),
          "MACRO11 trace changed the value")
    check(eval_expr(e12, VALS) == eval_expr(tr12["states"][-1], VALS),
          "MACRO12 trace changed the value")
    return ("MACRO11/12 expand; MACRO11 reaches a difference of "
            "squares on (a+b)(a-b); MACRO12 runs on (wg+wh)*(dc+ng)^2")


def t_expand_product():
    a, b, c, d, e, f = (Var(n) for n in "abcdef")
    dc, ng, lift, dh = Var("dc"), Var("ng"), Var("lift"), Var("dh")
    out = []
    out.append(run_case(
        "EP1", normalize(Mul((Add((a, b)), Add((c, d))))),
        "EXPAND_PRODUCT", 0, "a*c + a*d + b*c + b*d",
        VALS, n_actions=1))
    out.append(run_case(
        "EP2", normalize(Mul((Const(3), Add((dc, ng)),
                              Add((lift, Mul((Const(-1), dh))))))),
        "EXPAND_PRODUCT", 0, "-3*dc*dh - 3*dh*ng + 3*dc*lift + 3*lift*ng",
        VALS, n_actions=1))
    out.append(run_case(
        "EP3", normalize(Mul((Add((a, b)), Add((c, d)), Add((e, f))))),
        "EXPAND_PRODUCT", 0,
        "a*c*e + a*c*f + a*d*e + a*d*f + b*c*e + b*c*f + b*d*e + b*d*f",
        VALS, n_actions=1))
    return " | ".join(out)


def t_expand_square_prod():
    a, b, c, d, e, f = (Var(n) for n in "abcdef")
    x, y = Var("x"), Var("y")
    wg, wh, dc, ng = Var("wg"), Var("wh"), Var("dc"), Var("ng")
    out = []
    out.append(run_case(
        "SP1", normalize(Mul((Add((wg, wh)), Pow(Add((dc, ng)), 2)))),
        "EXPAND_SQUARE_PROD", 0,
        "(wg + wh)*dc^2 + (wg + wh)*ng^2 + 2*dc*ng*(wg + wh)",
        VALS, n_actions=1))
    out.append(run_case(
        "SP2", normalize(Mul((Add((x, y)),
                              Pow(Add((x, Mul((Const(-1), y)))), 2)))),
        "EXPAND_SQUARE_PROD", 0,
        "(x + y)*x^2 + (x + y)*y^2 - 2*x*y*(x + y)",
        VALS, n_actions=1))
    # p-index: two squared sums; p selects which one expands.
    eq3 = normalize(Mul((Add((a, b)), Pow(Add((c, d)), 2),
                         Pow(Add((e, f)), 2))))
    out.append(run_case(
        "SP3a", eq3, "EXPAND_SQUARE_PROD", 0,
        "(a + b)*(e + f)^2*c^2 + (a + b)*(e + f)^2*d^2 + "
        "2*c*d*(a + b)*(e + f)^2",
        VALS, n_actions=2))
    out.append(run_case(
        "SP3b", eq3, "EXPAND_SQUARE_PROD", 1,
        "(a + b)*(c + d)^2*e^2 + (a + b)*(c + d)^2*f^2 + "
        "2*e*f*(a + b)*(c + d)^2",
        VALS, n_actions=2))
    return " | ".join(out)


def t_sites():
    a, b, c, d = Var("a"), Var("b"), Var("c"), Var("d")
    x, y = Var("x"), Var("y")
    probes = build_probes()
    # EXPAND_PRODUCT on E1 (3*(dc+ng)*(lift-dh)); EXPAND_SQUARE_PROD
    # on E0 ((wg+wh)*(dc+ng)^2).
    check("EXPAND_PRODUCT" in legal_names(probes["E1"].equation),
          f"E1 must admit EXPAND_PRODUCT: {legal_names(probes['E1'].equation)}")
    check("EXPAND_SQUARE_PROD" in legal_names(probes["E0"].equation),
          f"E0 must admit EXPAND_SQUARE_PROD: {legal_names(probes['E0'].equation)}")
    # Nested site: (a+b)(c+d) inside an Add.
    e3 = normalize(Add((Pow(x, 2), Mul((Add((a, b)), Add((c, d)))))))
    check("EXPAND_PRODUCT" in legal_names(e3),
          f"nested (a+b)(c+d) must admit EXPAND_PRODUCT: {legal_names(e3)}")
    # Both moves on a synthetic probe carrying both patterns.
    synth = normalize(Add((
        Mul((Const(3), Add((a, b)), Add((c, d)))),
        Mul((Add((x, y)), Pow(Add((Var("dc"), Var("ng"))), 2))))))
    check("EXPAND_PRODUCT" in legal_names(synth),
          f"synth probe must admit EXPAND_PRODUCT: {legal_names(synth)}")
    check("EXPAND_SQUARE_PROD" in legal_names(synth),
          f"synth probe must admit EXPAND_SQUARE_PROD: {legal_names(synth)}")
    return "sites found (E1, E0, nested, synthetic probe)"


def t_negative_sites():
    a, b, c, d = Var("a"), Var("b"), Var("c"), Var("d")
    x = Var("x")
    # EXPAND_PRODUCT needs >=2 Add factors.
    e1 = normalize(Mul((Add((a, b)), x)))
    check("EXPAND_PRODUCT" not in legal_names(e1),
          f"(a+b)*x must not admit EXPAND_PRODUCT: {legal_names(e1)}")
    e2 = normalize(Mul((x, Var("y"))))
    check("EXPAND_PRODUCT" not in legal_names(e2),
          f"x*y must not admit EXPAND_PRODUCT: {legal_names(e2)}")
    # EXPAND_SQUARE_PROD needs an Add factor AND a squared sum.
    e3 = normalize(Mul((Const(2), Pow(Add((a, b)), 2))))
    check("EXPAND_SQUARE_PROD" not in legal_names(e3),
          f"2*(a+b)^2 must not admit EXPAND_SQUARE_PROD: {legal_names(e3)}")
    e4 = normalize(Mul((Add((a, b)), Add((c, d)))))
    check("EXPAND_SQUARE_PROD" not in legal_names(e4),
          f"(a+b)(c+d) must not admit EXPAND_SQUARE_PROD: {legal_names(e4)}")
    e5 = Pow(Add((a, b)), 2)
    check("EXPAND_SQUARE_PROD" not in legal_names(e5),
          f"(a+b)^2 alone must not admit EXPAND_SQUARE_PROD: {legal_names(e5)}")
    return "non-sites correctly rejected"


def t_fast_slow_traces():
    probes = build_probes()
    fired = {"EXPAND_PRODUCT": 0, "EXPAND_SQUARE_PROD": 0}
    for pn in ("E1", "E0"):
        for seed in range(5):
            rng = random.Random(seed)
            seq = ["EXPAND_PRODUCT", "EXPAND_SQUARE_PROD", "DISTRIBUTE",
                   "EXPAND_POW", "COLLECT", "MACRO11", "MACRO12"]
            tr_slow = apply_sequence(probes[pn].equation, seq, random.Random(seed))
            tr_fast = apply_sequence_fast(probes[pn].equation, seq, random.Random(seed))
            check(tr_slow["rendered"] == tr_fast["rendered"],
                  f"{pn} seed {seed}: fast != slow rendered")
            check([s["move"] for s in tr_slow["steps"]] ==
                  [s["move"] for s in tr_fast["steps"]],
                  f"{pn} seed {seed}: fast != slow steps")
            check(eval_expr(probes[pn].equation, VALS) ==
                  eval_expr(tr_slow["states"][-1], VALS),
                  f"{pn} seed {seed}: value changed")
            for s in tr_slow["steps"]:
                if s["move"] in fired:
                    fired[s["move"]] += 1
    return (f"10 traces (E1 + E0) fast==slow, value preserved; "
            f"new moves fired: {fired}")


TESTS = [
    ("vocab", t_vocab),
    ("macros_new", t_macros_new),
    ("expand_product", t_expand_product),
    ("expand_square_prod", t_expand_square_prod),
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
    print(f"LEXICON4 {passed}/{len(TESTS)} passed")
    return 0 if passed == len(TESTS) else 1


if __name__ == "__main__":
    sys.exit(main())
