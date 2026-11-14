#!/usr/bin/env python3
"""Lexicon batch-6 tests: 6 core singles (FACTOR_COMMON, REDUCE_FRAC,
CANCEL_POW, DIV_POW_EXPAND, SPLIT_DENOM, MUL_FRAC) + 3 stretch singles
(FLIP_DIV, ADD_FRAC, ZERO_DIV), all on the existing Div node.

Coverage:
  - per-move concrete cases: build the equation, apply the move via
    moves.apply_step, assert the rendered result, assert the numeric
    value is unchanged, and assert fastmoves.apply_unchecked gives the
    identical result.
  - value is checked with EXACT rationals (fractions.Fraction), never
    floats (same evaluator as test_lexicon5.py).
  - division by zero: a Div with a literal zero denominator is invalid
    (validate() False, _ok False) -- a kill in the gate, never a crash.
  - EVERY move proves it FIRES on a real normalized tree (the Batch 5
    lesson: 5 of its 6 pure-algebra moves were no-ops). A move with no
    firing test does not ship; all 9 ship here.
  - the do-not-add list is pinned: MUL_ONE / ADD_ZERO are collapsed
    by normalize (vacuous); Pow(x, 0) survives normalize but no move
    or probe ever builds it, so POW_ZERO would be unreachable dead
    weight; COLLECT_DIV is MERGE_DIV and SPLIT_NUMERATOR is SPLIT_DIV.
  - negative sites: moves that must NOT be legal where the identity
    does not apply (including the FACTOR_COMMON / FACTOR split: the
    shared-Var/factor case ax+ay is FACTOR's job, not FACTOR_COMMON's).
  - fast/slow equivalence: random traces (fixed seed) over E0 and a
    synthetic probe that admits the new moves; identical rendered
    states and steps, and value preserved end to end.
  - loop: micro+macro on the synthetic probe (completes AND at least
    one new move appears in a trace).
"""

import random
import sys
import os
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from expr import (Add, Const, Deriv, Div, Mul, Pow, Var, differentiate,
                  normalize, render, validate)
from moves import (
    MOVE_ORDER, SINGLES, MACROS, VOCAB, apply_step, enumerate_legal_actions,
    apply_sequence, legal_names,
)
from fastmoves import apply_unchecked, apply_sequence_fast
from mutation import (
    DONOR_D0, SEED_M0, Clone, MutationFunction, seed_probe_clones,
)
from trials import macro_run, micro_run

NEW_MOVES = ("FACTOR_COMMON", "REDUCE_FRAC", "CANCEL_POW",
             "DIV_POW_EXPAND", "SPLIT_DENOM", "MUL_FRAC",
             "FLIP_DIV", "ADD_FRAC", "ZERO_DIV")

VALS = {"x": 3, "y": 2, "z": 5, "w": 1, "u": 2, "v": 2,
        "dc": 2, "ng": 3, "lift": 5, "dh": 7, "wh": 11, "wg": 13}


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def eval_expr(e, vals):
    """Exact rational evaluator: Const -> Fraction(n), Var ->
    Fraction(vals[name]), Div -> exact Fraction division. Never a
    float. (The gate path has no numeric evaluator; this is the test
    evaluator only.)"""
    if isinstance(e, Const):
        return Fraction(e.n)
    if isinstance(e, Var):
        return Fraction(vals[e.name])
    if isinstance(e, Add):
        return sum((eval_expr(t, vals) for t in e.terms), Fraction(0))
    if isinstance(e, Mul):
        out = Fraction(1)
        for f in e.factors:
            out *= eval_expr(f, vals)
        return out
    if isinstance(e, Pow):
        return eval_expr(e.base, vals) ** e.exp
    if isinstance(e, Div):
        return eval_expr(e.num, vals) / eval_expr(e.den, vals)
    if isinstance(e, Deriv):
        return eval_expr(differentiate(e.expr, e.var), vals)
    raise TypeError(f"cannot eval {e!r}")


def apply_both(root, step):
    """Apply one step via the slow path and the fast path; return
    (slow_result, fast_result). step is (move, k, p)."""
    move, k, p = step
    slow = apply_step(root, step)
    fast = apply_unchecked(root, move, k, p)
    return slow, fast


def check_both(root, step, expected_render):
    """Apply step both ways, assert identical renders, the expected
    render, and value preservation."""
    slow, fast = apply_both(root, step)
    check(render(slow) == render(fast),
          f"{step}: fast/slow mismatch: slow={render(slow)} fast={render(fast)}")
    check(render(slow) == expected_render,
          f"{step}: got {render(slow)}, expected {expected_render}")
    check(eval_expr(root, VALS) == eval_expr(slow, VALS),
          f"{step}: value changed: {eval_expr(root, VALS)} -> "
          f"{eval_expr(slow, VALS)}")
    return slow


def synthetic_probe():
    """An equation that admits the Batch 6 moves. Each piece is a
    separate top-level term (Div/Mul/Pow, never a bare Add, so
    normalize cannot flatten the pieces into each other):
      6/4             REDUCE_FRAC
      y*(2x+4)        FACTOR_COMMON (nested Add, gcd 2)
      x^3/x^2         CANCEL_POW
      (x/2)^2         DIV_POW_EXPAND
      x/(2*y)         SPLIT_DENOM
      (x/2)*(y/3)     MUL_FRAC
      1/(x/2)         FLIP_DIV
      z*(x/2+y/3)     ADD_FRAC (nested Add, unlike denominators)
      0/x             ZERO_DIV"""
    x, y, z = Var("x"), Var("y"), Var("z")
    frac = Div(Const(6), Const(4))
    common = Mul((y, Add((Mul((Const(2), x)), Const(4)))))
    cancel = Div(Pow(x, 3), Pow(x, 2))
    divexp = Pow(Div(x, Const(2)), 2)
    splitd = Div(x, Mul((Const(2), y)))
    mulfrac = Mul((Div(x, Const(2)), Div(y, Const(3))))
    flip = Div(Const(1), Div(x, Const(2)))
    addfrac = Mul((z, Add((Div(x, Const(2)), Div(y, Const(3))))))
    zero = Div(Const(0), x)
    return normalize(Add((frac, common, cancel, divexp, splitd,
                          mulfrac, flip, addfrac, zero)))


def t_vocab():
    # Batch 6 (2026-11-13): 9 new singles, no new macros.
    # 39 singles + 11 macros = 50 VOCAB items (was 30 + 11 = 41).
    check(len(SINGLES) == 39, f"SINGLES {len(SINGLES)} != 39")
    check(len(MACROS) == 11, f"MACROS {len(MACROS)} != 11")
    check(len(VOCAB) == 50, f"VOCAB {len(VOCAB)} != 50")
    for m in NEW_MOVES:
        check(m in VOCAB, f"{m} not in VOCAB")
        check(m in MOVE_ORDER, f"{m} not in MOVE_ORDER")
    return (f"SINGLES={len(SINGLES)} MACROS={len(MACROS)} "
            f"VOCAB={len(VOCAB)}; all 9 Batch 6 moves present")


def t_factor_common():
    x, y = Var("x"), Var("y")
    # 2x+4 -> 2(x+2). FACTOR has no site here (tokens 2 and 4 differ).
    e = normalize(Add((Mul((Const(2), x)), Const(4))))
    check(not [a for a in enumerate_legal_actions(e) if a[0] == "FACTOR"],
          "FACTOR should have no site on 2x+4")
    check_both(e, ("FACTOR_COMMON", 0, 0), "2*(2 + x)")
    # 6x+9y -> 3(2x+3y).
    e2 = normalize(Add((Mul((Const(6), x)), Mul((Const(9), y)))))
    check_both(e2, ("FACTOR_COMMON", 0, 0), "3*(2*x + 3*y)")
    # Negative coefficients: -4x+6 -> 2(3-2x).
    e3 = normalize(Add((Mul((Const(-4), x)), Const(6))))
    check_both(e3, ("FACTOR_COMMON", 0, 0), "2*(3 - 2*x)")
    # Negative: gcd 1 (2x+3).
    e4 = normalize(Add((Mul((Const(2), x)), Const(3))))
    acts = [a for a in enumerate_legal_actions(e4)
            if a[0] == "FACTOR_COMMON"]
    check(not acts, f"FACTOR_COMMON site on {render(e4)}")
    # Negative: ax+ay is FACTOR's job, not FACTOR_COMMON's (gcd 1).
    z = Var("z")
    e5 = normalize(Add((Mul((x, y)), Mul((x, z)))))
    acts = [a for a in enumerate_legal_actions(e5)
            if a[0] == "FACTOR_COMMON"]
    check(not acts, f"FACTOR_COMMON site on {render(e5)}")
    check([a for a in enumerate_legal_actions(e5) if a[0] == "FACTOR"],
          f"FACTOR should fire on {render(e5)}")
    return ("FACTOR_COMMON: 2x+4 -> 2(x+2), 6x+9y -> 3(2x+3y), "
            "-4x+6 -> 2(3-2x); gcd-1 / shared-Var cases rejected "
            "(the latter is FACTOR's job)")


def t_reduce_frac():
    x = Var("x")
    check_both(normalize(Div(Const(6), Const(4))),
               ("REDUCE_FRAC", 0, 0), "3/2")
    check_both(normalize(Div(Const(-6), Const(4))),
               ("REDUCE_FRAC", 0, 0), "-3/2")
    check_both(normalize(Div(Const(12), Const(8))),
               ("REDUCE_FRAC", 0, 0), "3/2")
    # Negative: Div(4,2) folds to 2 before any site can exist.
    e = normalize(Div(Const(4), Const(2)))
    check(render(e) == "2", f"Div(4,2) should fold to 2, got {render(e)}")
    check(not [a for a in enumerate_legal_actions(e)
               if a[0] == "REDUCE_FRAC"],
          "REDUCE_FRAC site on folded Div(4,2)")
    # Negative: numerator is not a Const.
    e2 = normalize(Div(x, Const(2)))
    check(not [a for a in enumerate_legal_actions(e2)
               if a[0] == "REDUCE_FRAC"],
          f"REDUCE_FRAC site on {render(e2)}")
    return "REDUCE_FRAC: 6/4 -> 3/2, -6/4 -> -3/2, 12/8 -> 3/2; folded / non-Const rejected"


def t_cancel_pow():
    x = Var("x")
    check_both(normalize(Div(Pow(x, 3), Pow(x, 2))),
               ("CANCEL_POW", 0, 0), "x")
    check_both(normalize(Div(Pow(x, 3), x)),
               ("CANCEL_POW", 0, 0), "x^2")
    check_both(normalize(Div(Pow(x, 4), x)),
               ("CANCEL_POW", 0, 0), "x^3")
    # Negative: equal exponents (m == n) and denominator bigger (m > n).
    for bad in (normalize(Div(Pow(x, 2), Pow(x, 2))),
                normalize(Div(Pow(x, 2), Pow(x, 3)))):
        acts = [a for a in enumerate_legal_actions(bad)
                if a[0] == "CANCEL_POW"]
        check(not acts, f"CANCEL_POW site on {render(bad)}")
    # Negative: numerator is not a Pow.
    e = normalize(Div(Mul((x, x)), x))
    check(not [a for a in enumerate_legal_actions(e)
               if a[0] == "CANCEL_POW"],
          f"CANCEL_POW site on {render(e)}")
    return ("CANCEL_POW: x^3/x^2 -> x, x^3/x -> x^2, x^4/x -> x^3; "
            "m>=n / non-Pow numerator rejected")


def t_div_pow_expand():
    x, y = Var("x"), Var("y")
    # (x/2)^2 renders as x/2^2 (Pow does not parenthesize a Div base).
    check_both(normalize(Pow(Div(x, Const(2)), 2)),
               ("DIV_POW_EXPAND", 0, 0), "x^2/4")
    check_both(normalize(Pow(Div(Add((x, y)), Const(3)), 2)),
               ("DIV_POW_EXPAND", 0, 0), "(x + y)^2/9")
    # Negative: base is not a Div.
    e = normalize(Pow(x, 2))
    check(not [a for a in enumerate_legal_actions(e)
               if a[0] == "DIV_POW_EXPAND"],
          f"DIV_POW_EXPAND site on {render(e)}")
    return "DIV_POW_EXPAND: (x/2)^2 -> x^2/4, ((x+y)/3)^2 -> (x+y)^2/9; non-Div base rejected"


def t_split_denom():
    x, y, z = Var("x"), Var("y"), Var("z")
    e = normalize(Div(x, Mul((Const(2), y))))
    check_both(e, ("SPLIT_DENOM", 0, 0), "(x/2)/y")
    check_both(e, ("SPLIT_DENOM", 0, 1), "(x/y)/2")
    e2 = normalize(Div(x, Mul((Const(2), y, z))))
    check_both(e2, ("SPLIT_DENOM", 0, 0), "(x/2)/(y*z)")
    check_both(e2, ("SPLIT_DENOM", 0, 1), "(x/y)/(2*z)")
    check_both(e2, ("SPLIT_DENOM", 0, 2), "(x/z)/(2*y)")
    # Negative: denominator is not a Mul.
    e3 = normalize(Div(x, Const(2)))
    check(not [a for a in enumerate_legal_actions(e3)
               if a[0] == "SPLIT_DENOM"],
          f"SPLIT_DENOM site on {render(e3)}")
    return ("SPLIT_DENOM: x/(2y) -> (x/2)/y and (x/y)/2, x/(2yz) all "
            "three splits; non-Mul denominator rejected")


def t_mul_frac():
    x, y, z = Var("x"), Var("y"), Var("z")
    e = normalize(Mul((Div(x, Const(2)), Div(y, Const(3)))))
    check_both(e, ("MUL_FRAC", 0, 0), "(x*y)/6")
    e2 = normalize(Mul((Div(x, Const(2)), Div(y, Const(3)),
                        Div(z, Const(5)))))
    check_both(e2, ("MUL_FRAC", 0, 0), "(x*y)/6*z/5")
    check_both(e2, ("MUL_FRAC", 0, 1), "(x*z)/10*y/3")
    check_both(e2, ("MUL_FRAC", 0, 2), "(y*z)/15*x/2")
    # Negative: only one Div factor.
    e3 = normalize(Mul((Div(x, Const(2)), y)))
    check(not [a for a in enumerate_legal_actions(e3)
               if a[0] == "MUL_FRAC"],
          f"MUL_FRAC site on {render(e3)}")
    return ("MUL_FRAC: (x/2)(y/3) -> (xy)/6, three-factor all three "
            "pairs; single-Div product rejected")


def t_flip_div():
    x, y = Var("x"), Var("y")
    check_both(normalize(Div(Const(1), Div(x, Const(2)))),
               ("FLIP_DIV", 0, 0), "2/x")
    check_both(normalize(Div(Const(1), Div(Add((x, y)), Const(3)))),
               ("FLIP_DIV", 0, 0), "3/(x + y)")
    # Negative: numerator is not 1, and denominator is not a Div.
    for bad in (normalize(Div(Const(2), Div(x, Const(2)))),
                normalize(Div(x, Const(2)))):
        acts = [a for a in enumerate_legal_actions(bad)
                if a[0] == "FLIP_DIV"]
        check(not acts, f"FLIP_DIV site on {render(bad)}")
    return "FLIP_DIV: 1/(x/2) -> 2/x, 1/((x+y)/3) -> 3/(x+y); non-1 numerator / non-Div denominator rejected"


def t_add_frac():
    x, y, z = Var("x"), Var("y"), Var("z")
    e = normalize(Add((Div(x, Const(2)), Div(y, Const(3)))))
    check_both(e, ("ADD_FRAC", 0, 0), "(2*y + 3*x)/6")
    e2 = normalize(Add((Div(x, Const(2)), Div(y, Const(3)), z)))
    check_both(e2, ("ADD_FRAC", 0, 0), "z + (2*y + 3*x)/6")
    # Negative: same denominators (MERGE_DIV's job, not ADD_FRAC's).
    e3 = normalize(Add((Div(x, Const(2)), Div(y, Const(2)))))
    acts = [a for a in enumerate_legal_actions(e3)
            if a[0] == "ADD_FRAC"]
    check(not acts, f"ADD_FRAC site on {render(e3)}")
    check([a for a in enumerate_legal_actions(e3) if a[0] == "MERGE_DIV"],
          f"MERGE_DIV should fire on {render(e3)}")
    # Negative: only one Div term.
    e4 = normalize(Add((Div(x, Const(2)), z)))
    check(not [a for a in enumerate_legal_actions(e4)
               if a[0] == "ADD_FRAC"],
          f"ADD_FRAC site on {render(e4)}")
    return ("ADD_FRAC: x/2+y/3 -> (2y+3x)/6, extra term survives; "
            "same denominators rejected (MERGE_DIV's job)")


def t_zero_div():
    x, y = Var("x"), Var("y")
    check_both(normalize(Div(Const(0), x)), ("ZERO_DIV", 0, 0), "0")
    # Reachable chain: MERGE_DIV on x/y + (-x)/y gives (x - x)/y;
    # COLLECT cancels the numerator to 0, leaving Div(0, y) --
    # so ZERO_DIV fires on a tree the loop itself can build.
    m = normalize(Add((Div(x, y), Div(Mul((Const(-1), x)), y))))
    merged = apply_step(m, ("MERGE_DIV", 0, 0))
    check(render(merged) == "(x - x)/y",
          f"MERGE_DIV chain step: {render(merged)}")
    acts = [a for a in enumerate_legal_actions(merged)
            if a[0] == "COLLECT"]
    check(len(acts) == 1, f"COLLECT actions on {render(merged)}: {acts}")
    zeroed = apply_step(merged, acts[0])
    check(render(zeroed) == "0/y",
          f"COLLECT chain step: {render(zeroed)}")
    check_both(zeroed, ("ZERO_DIV", 0, 0), "0")
    # Negative: numerator is not 0.
    e = normalize(Div(x, Const(2)))
    check(not [a for a in enumerate_legal_actions(e)
               if a[0] == "ZERO_DIV"],
          f"ZERO_DIV site on {render(e)}")
    return ("ZERO_DIV: 0/x -> 0; reachable via MERGE_DIV + COLLECT "
            "(x/y + (-x)/y -> (x-x)/y -> 0/y -> 0); non-zero numerator "
            "rejected")


def t_not_added():
    x, y = Var("x"), Var("y")
    # MUL_ONE / ADD_ZERO: normalize collapses them, so no site can
    # ever exist -- vacuous, correctly not added.
    check(normalize(Mul((Const(1), x))) == x,
          "normalize(Mul(1,x)) should be x")
    check(normalize(Add((Const(0), x))) == x,
          "normalize(Add(0,x)) should be x")
    # POW_ZERO: Pow(x, 0) SURVIVES normalize (it renders as x^0),
    # but no move or probe ever builds a zero exponent, so a
    # POW_ZERO move would never fire in practice -- unreachable
    # dead weight, correctly not added.
    check(render(normalize(Pow(x, 0))) == "x^0",
          f"normalize(Pow(x,0)): {render(normalize(Pow(x, 0)))}")
    for m in ("POW_ZERO", "MUL_ONE", "ADD_ZERO",
              "COLLECT_DIV", "SPLIT_NUMERATOR"):
        check(m not in VOCAB, f"{m} must not be in VOCAB")
    # The do-not-add duplicates are already covered by Batch 5 moves.
    check("MERGE_DIV" in VOCAB and "SPLIT_DIV" in VOCAB,
          "MERGE_DIV / SPLIT_DIV must be in VOCAB (they cover the "
          "do-not-add cases)")
    return ("do-not-add pinned: MUL_ONE/ADD_ZERO collapsed by "
            "normalize; POW_ZERO's node survives but is unreachable; "
            "COLLECT_DIV=SPLIT_NUMERATOR duplicates absent")


def t_div_zero_kill():
    # Division by zero is a kill, never a crash (same pin as Batch 5).
    x, y = Var("x"), Var("y")
    z = Div(x, Const(0))
    check(not z._ok, "Div(x,0)._ok should be False")
    check(validate(z) == (False, "division by zero"),
          f"validate(Div(x,0)): {validate(z)}")
    check(not validate(normalize(Add((x, Div(y, Const(0))))))[0],
          "a tree containing Div(y,0) must fail validate")
    return "Div by zero invalidates (kill), never a crash"


def t_fast_slow_traces():
    rng = random.Random(20261113)
    probes = seed_probe_clones()
    e0 = probes["E0"].equation
    synth = synthetic_probe()
    n = 0
    for probe, label in ((e0, "E0"), (synth, "synth")):
        for i in range(10):
            seq = tuple(rng.choice(VOCAB)
                        for _ in range(rng.randrange(3, 9)))
            r1 = random.Random(1000 + i)
            r2 = random.Random(1000 + i)
            slow = apply_sequence(probe, list(seq), r1)
            fast = apply_sequence_fast(probe, list(seq), r2,
                                       policy="random", illegal="stop")
            check(slow["rendered"] == fast["rendered"],
                  f"{label} trace {i} rendered mismatch: {seq}")
            check(slow["steps"] == fast["steps"],
                  f"{label} trace {i} steps mismatch: {seq}")
            check(slow["stopped"] == fast["stopped"] and
                  slow["stopped_at"] == fast["stopped_at"],
                  f"{label} trace {i} stop mismatch: {seq}")
            check(eval_expr(slow["states"][0], VALS) ==
                  eval_expr(slow["states"][-1], VALS),
                  f"{label} trace {i} value changed: {seq}")
            n += 1
    return f"{n} traces (10 E0 + 10 synth) fast==slow, value preserved (Fraction)"


# ---------------------------------------------------------------- loop


def _trace_names(*records):
    """Return (moves, items) seen in trace steps across records."""
    moves, items = set(), set()
    for rec in records:
        for att in rec.get("attempts", []):
            for t in att.get("tests", []):
                for s in t.get("steps", []):
                    moves.add(s["move"])
                    items.add(s["item"])
    return moves, items


def t_loop_new_moves():
    # Base leads with Batch 6 moves that fire on the synthetic probe
    # in order: REDUCE_FRAC on 6/4, FACTOR_COMMON on the nested
    # 2x+4, CANCEL_POW on x^3/x^2.
    synth = Clone(synthetic_probe(), "SYNTH")
    base = MutationFunction(seq=("REDUCE_FRAC", "FACTOR_COMMON",
                                 "CANCEL_POW"),
                            label="L0")
    from ledger import ProgressRecord
    record = ProgressRecord()
    rng = random.Random(77)
    micro_rec, survivors = micro_run(
        base, synth, rng, record, k=16, max_attempts=3,
        donor_seq=DONOR_D0, stage="micro")
    check(not micro_rec["stalled"],
          f"synthetic micro must not stall: {micro_rec['stalled']}")
    macro_rec, champion = macro_run(
        survivors, base, synth, rng, record, k=8, max_attempts=2,
        stage="macro")
    check(champion is not None, "synthetic macro must produce a champion")
    moves, items = _trace_names(micro_rec, macro_rec)
    new_prims = sorted(moves & set(NEW_MOVES))
    check(new_prims,
          f"at least one new primitive must appear in a trace, "
          f"saw moves={sorted(moves)} items={sorted(items)}")
    return (f"synth loop completed (base L0=REDUCE_FRAC,FACTOR_COMMON,"
            f"CANCEL_POW); new primitives in traces: {new_prims}; "
            f"champion={champion.label} seq={list(champion.seq)}")


def t_loop_e0():
    probes = seed_probe_clones()
    m0 = MutationFunction(seq=SEED_M0, label="M0")
    from ledger import ProgressRecord
    record = ProgressRecord()
    rng = random.Random(101)
    micro_rec, survivors = micro_run(
        m0, probes["E0"], rng, record, k=12, max_attempts=3,
        donor_seq=DONOR_D0, stage="micro")
    check(not micro_rec["stalled"], "E0 micro must not stall")
    macro_rec, champion = macro_run(
        survivors, m0, probes["E0"], rng, record, k=8, max_attempts=2,
        stage="macro")
    check(champion is not None, "E0 macro must produce a champion")
    moves, items = _trace_names(micro_rec, macro_rec)
    new_prims = sorted(moves & set(NEW_MOVES))
    return (f"E0 loop completed; champion={champion.label} "
            f"seq={list(champion.seq)}; new primitives in E0 traces: "
            f"{new_prims}")


TESTS = [
    ("vocab", t_vocab),
    ("factor_common", t_factor_common),
    ("reduce_frac", t_reduce_frac),
    ("cancel_pow", t_cancel_pow),
    ("div_pow_expand", t_div_pow_expand),
    ("split_denom", t_split_denom),
    ("mul_frac", t_mul_frac),
    ("flip_div", t_flip_div),
    ("add_frac", t_add_frac),
    ("zero_div", t_zero_div),
    ("not_added", t_not_added),
    ("div_zero_kill", t_div_zero_kill),
    ("fast_slow_traces", t_fast_slow_traces),
    ("loop_new_moves", t_loop_new_moves),
    ("loop_e0", t_loop_e0),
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
    print(f"LEXICON6 {n_pass}/{len(results)} passed", flush=True)
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
