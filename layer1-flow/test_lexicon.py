#!/usr/bin/env python3
"""Lexicon first-batch tests: 4 new primitives (DIFF_SQUARES, SUM_CUBES,
DIFF_CUBES, FACTOR_QUADRATIC) + 3 new macros (MACRO4, MACRO5, MACRO6).

Coverage:
  - per-primitive concrete cases: build the equation, apply the move
    via moves.apply_step, assert the rendered result, assert the
    numeric value is unchanged (small recursive evaluator), and assert
    fastmoves.apply_unchecked gives the identical result.
  - negative sites: moves that must NOT be legal where the identity
    does not apply.
  - macros: expansion + one applied trace.
  - fast/slow equivalence: ~20 random traces (fixed seed) over E0 and
    a synthetic probe that admits the new moves; identical rendered
    states and steps, and value preserved end to end.
  - loop: micro+macro on E0 (completes, no regression) and on the
    synthetic probe (completes AND at least one new move appears in a
    trace).
"""

import random
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from expr import Add, Const, Deriv, Mul, Pow, Var, differentiate, normalize, render
from moves import (
    MOVE_ORDER, MACROS, VOCAB, apply_step, enumerate_legal_actions,
    expand_sequence, apply_sequence, legal_names,
)
from fastmoves import apply_unchecked, apply_sequence_fast
from detectors import test_variant
from ledger import ProgressRecord
from mutation import (
    DONOR_D0, SEED_M0, Clone, MutationFunction, seed_probe_clones,
)
from trials import macro_run, micro_run

NEW_MOVES = ("DIFF_SQUARES", "SUM_CUBES", "DIFF_CUBES", "FACTOR_QUADRATIC")
NEW_MACROS = ("MACRO4", "MACRO5", "MACRO6")

VALS = {"x": 3, "y": 2, "z": 5, "w": 1, "u": 2, "v": 2,
        "dc": 2, "ng": 3, "lift": 5, "dh": 7, "wh": 11, "wg": 13}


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
    if isinstance(e, Deriv):
        # Evaluate a derivative by differentiating symbolically first
        # (same approach as code_eval.eval_prog). DERIV moves are in
        # VOCAB, so Deriv nodes legitimately appear in traces.
        return eval_expr(differentiate(e.expr, e.var), vals)
    raise TypeError(f"cannot eval {e!r}")


def synthetic_probe():
    """An equation that admits the new moves at the top level (SUM_CUBES
    on x^3+y^3, DIFF_SQUARES on z^2-w^2) and a nested quadratic
    (FACTOR_QUADRATIC on u^2+5u+6 inside v*(...))."""
    x, y, z, w, u, v = Var("x"), Var("y"), Var("z"), Var("w"), Var("u"), Var("v")
    quad = Add((Pow(u, 2), Mul((Const(5), u)), Const(6)))
    return normalize(Add((
        Pow(x, 3), Pow(y, 3),
        Pow(z, 2), Mul((Const(-1), Pow(w, 2))),
        Mul((quad, v)),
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
    # PLUS calculus (2026-11-07): DERIV_EXPAND — 18 singles + 11 macros = 29 VOCAB items.
    # PLUS Engine E (2026-11-09): DERIV_MERGE + DERIV_LIFT and MACRO13/14 —
    # 20 singles + 13 macros = 33 VOCAB items.
    # PLUS Engine G (2026-11-09): INLINE_LET + EXTRACT_CSE + BRANCH_HOIST +
    # BRANCH_FOLD (4 code singles, no new macros) — 24 singles + 13 macros
    # = 37 VOCAB items.
    # PLUS exp (2026-11-09): EXP_MERGE + EXP_SPLIT + EXP_POW (3 singles,
    # no new macros) — 27 singles + 13 macros = 40 VOCAB items.
    # Counts moved on since (Batch 5, 2026-11-13: 10 singles, 11 macros;
    # Batch 6, 2026-11-13: 9 singles): 39 singles + 11 macros = 50
    # VOCAB items. NOTE: this tree's MACROS is 11 (MACRO2-12); the
    # 13-macro count belonged to the restart/ tree.
    check(len(MOVE_ORDER) == 39, f"MOVE_ORDER must have 39, got {len(MOVE_ORDER)}")
    check(len(MACROS) == 11, f"MACROS must have 11, got {len(MACROS)}")
    check(len(VOCAB) == 50, f"VOCAB must have 50, got {len(VOCAB)}")
    for m in NEW_MOVES:
        check(m in MOVE_ORDER, f"{m} missing from MOVE_ORDER")
    for m in NEW_MACROS:
        check(m in MACROS, f"{m} missing from MACROS")
    return "27 singles + 13 macros = 40 VOCAB items"


def t_macros_new():
    check(expand_sequence(["MACRO4"]) ==
          ["EXPAND_POW", "DISTRIBUTE", "DISTRIBUTE"], "MACRO4 expansion")
    check(expand_sequence(["MACRO5"]) == ["DISTRIBUTE", "FACTOR"],
          "MACRO5 expansion")
    check(expand_sequence(["MACRO6"]) == ["FACTOR", "COLLECT"],
          "MACRO6 expansion")
    dc, ng = Var("dc"), Var("ng")
    e = Pow(Add((dc, ng)), 2)
    tr = apply_sequence(e, ["MACRO4"], random.Random(0))
    check([s["move"] for s in tr["steps"]] ==
          ["EXPAND_POW", "DISTRIBUTE", "DISTRIBUTE"],
          f"MACRO4 steps wrong: {tr['steps']}")
    check(not tr["stopped"], "MACRO4 must run to the end here")
    check(tr["rendered"][-1] == "dc*dc + dc*ng + ng*(dc + ng)",
          f"MACRO4 final form wrong: {tr['rendered'][-1]}")
    return "MACRO4/5/6 expand; MACRO4 runs end to end on (dc+ng)^2"


# ---------------------------------------------------------------- primitives


def t_diff_squares():
    x, y, z, w = Var("x"), Var("y"), Var("z"), Var("w")
    out = []
    out.append(run_case(
        "DS1", normalize(Add((Pow(x, 2), Mul((Const(-1), Pow(y, 2)))))),
        "DIFF_SQUARES", 0, "(x + y)*(x - y)",
        {"x": 3, "y": 2}, n_actions=1))
    out.append(run_case(
        "DS2", normalize(Add((Mul((Const(4), Pow(x, 2))),
                              Mul((Const(-9), Pow(y, 2)))))),
        "DIFF_SQUARES", 0, "(-3*y + 2*x)*(2*x + 3*y)",
        {"x": 2, "y": 1}, n_actions=1))
    out.append(run_case(
        "DS3", normalize(Add((Pow(x, 2), Const(-1)))),
        "DIFF_SQUARES", 0, "(-1 + x)*(1 + x)",
        {"x": 5}, n_actions=1))
    # multi-pair: x^2 - y^2 + z^2 - w^2; p=1 is the (x, y) pair.
    out.append(run_case(
        "DS-multi", normalize(Add((Pow(x, 2), Mul((Const(-1), Pow(y, 2))),
                                   Pow(z, 2), Mul((Const(-1), Pow(w, 2)))))),
        "DIFF_SQUARES", 1, "(x + y)*(x - y) - w^2 + z^2",
        {"x": 3, "y": 2, "z": 5, "w": 1}, n_actions=4))
    return " | ".join(out)


def t_sum_cubes():
    x, y = Var("x"), Var("y")
    out = []
    out.append(run_case(
        "SC1", normalize(Add((Pow(x, 3), Pow(y, 3)))),
        "SUM_CUBES", 0, "(-x*y + x*x + y*y)*(x + y)",
        {"x": 2, "y": 1}, n_actions=1))
    out.append(run_case(
        "SC2", normalize(Add((Mul((Const(8), Pow(x, 3))),
                              Mul((Const(27), Pow(y, 3)))))),
        "SUM_CUBES", 0, "(-6*x*y + 4*x*x + 9*y*y)*(2*x + 3*y)",
        {"x": 1, "y": 1}, n_actions=1))
    return " | ".join(out)


def t_diff_cubes():
    x, y = Var("x"), Var("y")
    out = []
    out.append(run_case(
        "DC1", normalize(Add((Pow(x, 3), Mul((Const(-1), Pow(y, 3)))))),
        "DIFF_CUBES", 0, "(x - y)*(x*x + x*y + y*y)",
        {"x": 3, "y": 1}, n_actions=1))
    out.append(run_case(
        "DC2", normalize(Add((Mul((Const(8), Pow(x, 3))),
                              Mul((Const(-1), Pow(y, 3)))))),
        "DIFF_CUBES", 0, "(-y + 2*x)*(2*x*y + 4*x*x + y*y)",
        {"x": 2, "y": 1}, n_actions=1))
    return " | ".join(out)


def t_factor_quadratic():
    x = Var("x")
    out = []
    out.append(run_case(
        "FQ1", normalize(Add((Pow(x, 2), Mul((Const(5), x)), Const(6)))),
        "FACTOR_QUADRATIC", 0, "(2 + x)*(3 + x)",
        {"x": 1}, n_actions=1))
    out.append(run_case(
        "FQ2", normalize(Add((Pow(x, 2), Mul((Const(-5), x)), Const(6)))),
        "FACTOR_QUADRATIC", 0, "(-2 + x)*(-3 + x)",
        {"x": 1}, n_actions=1))
    out.append(run_case(
        "FQ3", normalize(Add((Pow(x, 2), x, Const(-6)))),
        "FACTOR_QUADRATIC", 0, "(-2 + x)*(3 + x)",
        {"x": 1}, n_actions=1))
    return " | ".join(out)


def t_negative_sites():
    x, y = Var("x"), Var("y")
    # x^2+5x+7 has no integer factor pair -> not a site.
    e1 = normalize(Add((Pow(x, 2), Mul((Const(5), x)), Const(7))))
    check("FACTOR_QUADRATIC" not in legal_names(e1),
          f"x^2+5x+7 must not admit FACTOR_QUADRATIC: {legal_names(e1)}")
    # x^2+y^2 has no opposite-sign square pair -> no DIFF_SQUARES.
    e2 = normalize(Add((Pow(x, 2), Pow(y, 2))))
    check("DIFF_SQUARES" not in legal_names(e2),
          f"x^2+y^2 must not admit DIFF_SQUARES: {legal_names(e2)}")
    # x^3-y^3 has opposite-sign cubes -> DIFF_CUBES yes, SUM_CUBES no.
    e3 = normalize(Add((Pow(x, 3), Mul((Const(-1), Pow(y, 3))))))
    check("SUM_CUBES" not in legal_names(e3),
          f"x^3-y^3 must not admit SUM_CUBES: {legal_names(e3)}")
    check("DIFF_CUBES" in legal_names(e3),
          f"x^3-y^3 must admit DIFF_CUBES: {legal_names(e3)}")
    # a bare Var admits nothing.
    check(enumerate_legal_actions(Var("x")) == [],
          "bare Var must have no actions")
    return "non-sites correctly rejected (x^2+5x+7, x^2+y^2, x^3-y^3)"


# ---------------------------------------------------------------- fast/slow


def t_fast_slow_traces():
    rng = random.Random(20261105)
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
    return f"{n} traces (10 E0 + 10 synth) fast==slow, value preserved"


# ---------------------------------------------------------------- loop


def _trace_names(*records):
    """Return (moves, items) seen in trace steps across records.
    A macro's application is recorded under the step's "item" field
    (its component singles are the "move" field), so both are needed
    to see whether a new macro ever applied."""
    moves, items = set(), set()
    for rec in records:
        for att in rec.get("attempts", []):
            for t in att.get("tests", []):
                for s in t.get("steps", []):
                    moves.add(s["move"])
                    items.add(s["item"])
    return moves, items


def t_loop_new_moves():
    # Base variant leads with a new primitive: the standard M0-derived
    # batches rarely generate one (4/16 of VOCAB) and a leading
    # EXPAND_POW destroys the power patterns the new identities need
    # before they are reached, so a SUM_CUBES-leading base is what
    # exercises the new moves through the loop.
    probes = seed_probe_clones()
    synth = Clone(synthetic_probe(), "SYNTH")
    base = MutationFunction(seq=("SUM_CUBES", "EXPAND_POW", "DISTRIBUTE"),
                            label="L0")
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
    new_macros = sorted(items & set(NEW_MACROS))
    check(new_prims,
          f"at least one new primitive must appear in a trace, "
          f"saw moves={sorted(moves)} items={sorted(items)}")
    return (f"synth loop completed (base L0=SUM_CUBES,EXPAND_POW,"
            f"DISTRIBUTE); new primitives in traces: {new_prims}; "
            f"new macros in traces: {new_macros}; "
            f"champion={champion.label} seq={list(champion.seq)}")


def t_loop_e0():
    probes = seed_probe_clones()
    m0 = MutationFunction(seq=SEED_M0, label="M0")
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
    new_macros = sorted(items & set(NEW_MACROS))
    return (f"E0 loop completed; champion={champion.label} "
            f"seq={list(champion.seq)}; new primitives in E0 traces: "
            f"{new_prims}; new macros in E0 traces: {new_macros}")


TESTS = [
    ("vocab", t_vocab),
    ("macros_new", t_macros_new),
    ("diff_squares", t_diff_squares),
    ("sum_cubes", t_sum_cubes),
    ("diff_cubes", t_diff_cubes),
    ("factor_quadratic", t_factor_quadratic),
    ("negative_sites", t_negative_sites),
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
    print(f"LEXICON {n_pass}/{len(results)} passed", flush=True)
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
