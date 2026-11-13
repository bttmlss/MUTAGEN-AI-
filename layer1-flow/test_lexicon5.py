#!/usr/bin/env python3
"""Lexicon batch-5 tests: 6 pure-algebra singles (COMMUTE_ADD, COMMUTE_MUL,
ASSOCIATE_ADD, ASSOCIATE_MUL, COMPLETE_SQUARE, POW_ONE) + 4 division
singles (SPLIT_DIV, CANCEL_COMMON, DIV_ONE, MERGE_DIV) + the Div node
(rank 9) in expr.py.

Coverage:
  - per-move concrete cases: build the equation, apply the move via
    moves.apply_step, assert the rendered result, assert the numeric
    value is unchanged, and assert fastmoves.apply_unchecked gives the
    identical result.
  - value is checked with EXACT rationals (fractions.Fraction), never
    floats: Div(1, 3) evaluates to Fraction(1, 3). The gate path has
    no numeric evaluator at all (it is purely structural), so exactness
    is a property of the test evaluator and of Div's own folding
    (Div(Const, Const) folds only on an exact integer quotient).
  - division by zero: a Div with a literal zero denominator is invalid
    (validate() False, _ok False) -- a kill in the gate, never a crash.
  - HONEST FINDINGS, pinned by tests: COMMUTE_ADD / COMMUTE_MUL /
    ASSOCIATE_ADD / ASSOCIATE_MUL are legal no-ops (normalize re-sorts
    terms/factors and flattens nested same-ops, so the rewritten tree
    normalizes back to the original; changed=False), and POW_ONE is
    vacuous on normalized trees (normalize collapses Pow(x, 1) to x,
    so no site ever exists there). The only real changing move among
    the six pure-algebra singles is COMPLETE_SQUARE.
  - negative sites: moves that must NOT be legal where the identity
    does not apply.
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

NEW_MOVES = ("COMMUTE_ADD", "COMMUTE_MUL", "ASSOCIATE_ADD", "ASSOCIATE_MUL",
             "COMPLETE_SQUARE", "POW_ONE",
             "SPLIT_DIV", "CANCEL_COMMON", "DIV_ONE", "MERGE_DIV")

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
    """An equation that admits the Batch 5 moves: (x+y)/2 admits
    SPLIT_DIV (then MERGE_DIV on the flattened x/2 + y/2), and
    x^2 + 4*x admits COMPLETE_SQUARE. The quadratic sits inside a
    Mul (y*(x^2+4x)) so it stays a 2-term Add -- a bare nested Add
    would be flattened into the top Add by normalize."""
    x, y = Var("x"), Var("y")
    frac = Div(Add((x, y)), Const(2))
    quad = Add((Pow(x, 2), Mul((Const(4), x))))
    return normalize(Add((frac, Mul((y, quad)))))


def t_vocab():
    # Batch 5 (2026-11-13): 10 new singles, no new macros.
    # 30 singles + 11 macros = 41 VOCAB items (was 20 + 11 = 31).
    # Batch 6 (2026-11-13): 9 new singles, no new macros.
    # 39 singles + 11 macros = 50 VOCAB items.
    check(len(SINGLES) == 39, f"SINGLES {len(SINGLES)} != 39")
    check(len(MACROS) == 11, f"MACROS {len(MACROS)} != 11")
    check(len(VOCAB) == 50, f"VOCAB {len(VOCAB)} != 50")
    for m in NEW_MOVES:
        check(m in VOCAB, f"{m} not in VOCAB")
        check(m in MOVE_ORDER, f"{m} not in MOVE_ORDER")
    return (f"SINGLES={len(SINGLES)} MACROS={len(MACROS)} "
            f"VOCAB={len(VOCAB)}; all 10 Batch 5 moves present")


def t_commute_associate_noop():
    # HONEST FINDING: normalize sorts terms/factors by sort_key and
    # flattens nested same-ops, so a swap or regroup normalizes back
    # to the original tree. These moves are legal (they appear in
    # enumerate_legal_actions) but never change the tree
    # (changed=False). Pinned here so the finding is not lost.
    x, y, z = Var("x"), Var("y"), Var("z")
    add3 = normalize(Add((x, y, z)))
    mul3 = normalize(Mul((x, y, z)))
    for move, root in (("COMMUTE_ADD", add3), ("COMMUTE_MUL", mul3),
                       ("ASSOCIATE_ADD", add3), ("ASSOCIATE_MUL", mul3)):
        actions = [a for a in enumerate_legal_actions(root) if a[0] == move]
        check(actions, f"{move}: no legal actions on {render(root)}")
        for step in actions:
            slow, fast = apply_both(root, step)
            check(slow == root,
                  f"{move} {step}: tree changed (expected no-op): "
                  f"{render(slow)}")
            check(fast == root, f"{move} {step}: fast path changed tree")
            check(eval_expr(root, VALS) == eval_expr(slow, VALS),
                  f"{move} {step}: value changed")
    return ("COMMUTE_ADD/MUL + ASSOCIATE_ADD/MUL: legal but no-op on "
            "normalized trees (normalize re-sorts/flattens); fast==slow")


def t_pow_one_vacuous():
    # HONEST FINDING: normalize collapses Pow(x, 1) to x, so no
    # normalized tree ever contains a POW_ONE site. The rewrite itself
    # works on a hand-built unnormalized tree.
    x = Var("x")
    raw = Pow(x, 1)  # unnormalized: Pow(x, 1) survives only unnormalized
    check(normalize(raw) == x, "normalize(Pow(x,1)) should be x")
    actions = [a for a in enumerate_legal_actions(raw) if a[0] == "POW_ONE"]
    check(actions == [("POW_ONE", 0, 0)],
          f"POW_ONE actions on raw Pow(x,1): {actions}")
    slow, fast = apply_both(raw, ("POW_ONE", 0, 0))
    check(render(slow) == "x" and render(fast) == "x",
          f"POW_ONE on raw Pow(x,1): slow={render(slow)} fast={render(fast)}")
    # On normalized trees the site never exists.
    for probe in (normalize(Add((Pow(x, 2), Var("y")))),
                  synthetic_probe()):
        acts = [a for a in enumerate_legal_actions(probe) if a[0] == "POW_ONE"]
        check(not acts, f"POW_ONE site on normalized tree {render(probe)}")
    return ("POW_ONE: x^1 -> x works on unnormalized trees; vacuous on "
            "normalized trees (normalize collapses Pow(x,1))")


def t_complete_square():
    x, y = Var("x"), Var("y")
    # x^2 + 4x -> (x+2)^2 - 4 (canonical render: "-4 + (2 + x)^2",
    # Const terms sort first by sort_key).
    e = normalize(Add((Pow(x, 2), Mul((Const(4), x)))))
    out = check_both(e, ("COMPLETE_SQUARE", 0, 0), "-4 + (2 + x)^2")
    # x^2 - 6x -> (x-3)^2 - 9
    e2 = normalize(Add((Pow(x, 2), Mul((Const(-6), x)))))
    check_both(e2, ("COMPLETE_SQUARE", 0, 0), "-9 + (-3 + x)^2")
    # Nested: y*(x^2 + 4x) -> y*((x+2)^2 - 4)
    e3 = normalize(Mul((y, Add((Pow(x, 2), Mul((Const(4), x)))))))
    acts = [a for a in enumerate_legal_actions(e3)
            if a[0] == "COMPLETE_SQUARE"]
    check(len(acts) == 1, f"nested COMPLETE_SQUARE actions: {acts}")
    slow, fast = apply_both(e3, acts[0])
    check(render(slow) == render(fast) == "y*(-4 + (2 + x)^2)",
          f"nested COMPLETE_SQUARE: {render(slow)}")
    check(eval_expr(e3, VALS) == eval_expr(slow, VALS),
          "nested COMPLETE_SQUARE value changed")
    # Negative sites: odd b, non-monic, 3 terms, two squares.
    bad = [
        normalize(Add((Pow(x, 2), Mul((Const(3), x))))),        # odd b
        normalize(Add((Mul((Const(2), Pow(x, 2))), Mul((Const(4), x))))),  # non-monic
        normalize(Add((Pow(x, 2), Mul((Const(4), x)), Const(1)))),  # 3 terms
        normalize(Add((Pow(x, 2), Pow(y, 2)))),                 # two squares
    ]
    for b in bad:
        acts = [a for a in enumerate_legal_actions(b)
                if a[0] == "COMPLETE_SQUARE"]
        check(not acts, f"COMPLETE_SQUARE site on {render(b)}")
    return ("COMPLETE_SQUARE: x^2+4x -> (x+2)^2-4, x^2-6x -> (x-3)^2-9, "
            "nested works; odd b / non-monic / 3-term / two-square rejected")


def t_split_div():
    x, y, z = Var("x"), Var("y"), Var("z")
    e = normalize(Div(Add((x, y)), Const(2)))
    check_both(e, ("SPLIT_DIV", 0, 0), "x/2 + y/2")
    e2 = normalize(Div(Add((x, y)), z))
    check_both(e2, ("SPLIT_DIV", 0, 0), "x/z + y/z")
    # Three terms.
    e3 = normalize(Div(Add((x, y, z)), Const(2)))
    check_both(e3, ("SPLIT_DIV", 0, 0), "x/2 + y/2 + z/2")
    # Negative: numerator is not an Add.
    e4 = normalize(Div(x, Const(2)))
    acts = [a for a in enumerate_legal_actions(e4) if a[0] == "SPLIT_DIV"]
    check(not acts, f"SPLIT_DIV site on {render(e4)}")
    return "SPLIT_DIV: (x+y)/2 -> x/2+y/2, (x+y)/z, 3-term; non-Add num rejected"


def t_cancel_common():
    x, y = Var("x"), Var("y")
    e = normalize(Div(Mul((Const(2), x)), Const(2)))
    check_both(e, ("CANCEL_COMMON", 0, 0), "x")
    e2 = normalize(Div(Mul((x, y)), x))
    check_both(e2, ("CANCEL_COMMON", 0, 0), "y")
    e3 = normalize(Div(Mul((x, x)), x))
    check_both(e3, ("CANCEL_COMMON", 0, 0), "x")
    # Negative: denominator is not an exact factor.
    for bad in (normalize(Div(Mul((x, y)), Var("z"))),
                normalize(Div(Mul((Const(6), x)), Const(2)))):
        acts = [a for a in enumerate_legal_actions(bad)
                if a[0] == "CANCEL_COMMON"]
        check(not acts, f"CANCEL_COMMON site on {render(bad)}")
    return ("CANCEL_COMMON: (2*x)/2 -> x, (x*y)/x -> y, (x*x)/x -> x; "
            "non-factor denominator rejected")


def t_div_one():
    x, y = Var("x"), Var("y")
    e = normalize(Div(x, Const(1)))
    check_both(e, ("DIV_ONE", 0, 0), "x")
    e2 = normalize(Div(Add((x, y)), Const(1)))
    check_both(e2, ("DIV_ONE", 0, 0), "x + y")
    # Negative: denominator is not 1.
    e3 = normalize(Div(x, Const(2)))
    acts = [a for a in enumerate_legal_actions(e3) if a[0] == "DIV_ONE"]
    check(not acts, f"DIV_ONE site on {render(e3)}")
    return "DIV_ONE: x/1 -> x, (x+y)/1 -> x+y; /2 rejected"


def t_merge_div():
    x, y, z = Var("x"), Var("y"), Var("z")
    e = normalize(Add((Div(x, Const(2)), Div(y, Const(2)))))
    check_both(e, ("MERGE_DIV", 0, 0), "(x + y)/2")
    e2 = normalize(Add((Div(x, Const(2)), Div(y, Const(2)), Div(z, Const(2)))))
    check_both(e2, ("MERGE_DIV", 0, 0), "(x + y + z)/2")
    # Extra non-Div term survives (canonical render: Var sorts before Div).
    e3 = normalize(Add((Div(x, Const(2)), Div(y, Const(2)), z)))
    check_both(e3, ("MERGE_DIV", 0, 0), "z + (x + y)/2")
    # Negative: different denominators.
    e4 = normalize(Add((Div(x, Const(2)), Div(y, Const(3)))))
    acts = [a for a in enumerate_legal_actions(e4) if a[0] == "MERGE_DIV"]
    check(not acts, f"MERGE_DIV site on {render(e4)}")
    return ("MERGE_DIV: x/2+y/2 -> (x+y)/2, 3-term, extra term survives; "
            "different denominators rejected")


def t_div_exact():
    x, y = Var("x"), Var("y")
    # Div folds only on an exact integer quotient; otherwise the Div
    # node stays (never a float).
    check(render(normalize(Div(Const(4), Const(2)))) == "2",
          "Div(4,2) should fold to 2")
    check(render(normalize(Div(Const(6), Const(4)))) == "6/4",
          f"Div(6,4) should stay 6/4, got "
          f"{render(normalize(Div(Const(6), Const(4))))}")
    # Exact rational evaluation, never a float.
    check(eval_expr(Div(Const(1), Const(3)), VALS) == Fraction(1, 3),
          "Div(1,3) must evaluate to exact Fraction(1,3)")
    check(isinstance(eval_expr(Div(Const(1), Const(3)), VALS), Fraction),
          "Div evaluation must be a Fraction, not a float")
    # Division by zero: invalid (kill), never a crash.
    z = Div(x, Const(0))
    check(not z._ok, "Div(x,0)._ok should be False")
    check(validate(z) == (False, "division by zero"),
          f"validate(Div(x,0)): {validate(z)}")
    check(not validate(normalize(Add((x, Div(y, Const(0))))))[0],
          "a tree containing Div(y,0) must fail validate")
    # Quotient rule, exact: d/dx (x+1)/x = -1/x^2; at x=3 -> -1/9.
    d = differentiate(Div(Add((x, Const(1))), x), "x")
    check(eval_expr(d, VALS) == Fraction(-1, 9),
          f"d/dx (x+1)/x at x=3: {eval_expr(d, VALS)} != -1/9")
    return ("Div: exact-int fold only (6/4 stays 6/4), Fraction(1,3) exact, "
            "Div by zero invalidates (kill), quotient rule exact (-1/9)")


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
    # Base leads with the Batch 5 moves that fire on the synthetic
    # probe: COMPLETE_SQUARE on x^2+4x, SPLIT_DIV on (x+y)/2, then
    # MERGE_DIV on the flattened x/2 + y/2.
    synth = Clone(synthetic_probe(), "SYNTH")
    base = MutationFunction(seq=("COMPLETE_SQUARE", "SPLIT_DIV", "MERGE_DIV"),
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
    return (f"synth loop completed (base L0=COMPLETE_SQUARE,SPLIT_DIV,"
            f"MERGE_DIV); new primitives in traces: {new_prims}; "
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
    ("commute_associate_noop", t_commute_associate_noop),
    ("pow_one_vacuous", t_pow_one_vacuous),
    ("complete_square", t_complete_square),
    ("split_div", t_split_div),
    ("cancel_common", t_cancel_common),
    ("div_one", t_div_one),
    ("merge_div", t_merge_div),
    ("div_exact", t_div_exact),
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
    print(f"LEXICON5 {n_pass}/{len(results)} passed", flush=True)
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
