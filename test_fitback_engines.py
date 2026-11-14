#!/usr/bin/env python3
"""Acceptance tests for the per-engine fit-back slots (fitback_engines.py).

Per engine: a positive control (a known-good list passes) and negative
controls (dead move, bloated list, value/behavior change) that each fail
FOR THE RIGHT REASON, checked by the reason string, not just FAIL.

SYNTHETIC CONTROLS (marked SYN below): no shipped move changes value or
behavior, and no code move grows a program, so those tripwires can only
be fired by an injected `apply_fn` (calc/physics/code) or a patched
evaluator (math). They prove the tripwire is wired; they are not
evidence about any real champion.

Run: python3 test_fitback_engines.py
"""
import os
import sys
from unittest import mock

os.environ["PYTHONHASHSEED"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fitback_engines as fe                                  # noqa: E402
import fitback_gate as fg                                     # noqa: E402
from calc_abc_tournament import CHAMP22                       # noqa: E402
from code_eval import eval_prog                               # noqa: E402
from expr import Add, Const, Let                              # noqa: E402

# ---- known-good lists (the shipped loops' own champions, dead items pruned)
CALC_GOOD = ("DERIV_EXPAND", "MACRO3", "SPLIT_COEFF", "MACRO10", "MACRO9",
             "MACRO8", "MACRO14", "MACRO11", "MACRO6")      # calc seed 22
PHYS_GOOD = ("COLLECT", "FACTOR", "DISTRIBUTE", "FACTOR", "MACRO8",
             "DISTRIBUTE", "COMBINE_POW", "DERIV_EXPAND", "MACRO3",
             "MACRO13", "MACRO6")                           # phys seed 11
MATH_GOOD = ("EXPAND_POW", "DISTRIBUTE", "FACTOR", "COLLECT")


# ---- synthetic apply hooks (SYN) -------------------------------------------
def _tamper_moves(delta):
    """calc/physics apply_fn: real application, then add `delta` to the
    final tree (changes the value on every input)."""
    def apply_fn(spec, seq, label):
        final, applied = fe._apply_moves(spec, seq, label)
        return Add((final, Const(delta))), applied
    return apply_fn


def _tamper_code(kind):
    def apply_fn(prog, seq):
        final, applied = fe._apply_code(prog, seq)
        if kind == "behavior":      # value changes
            final = Add((final, Const(1)))
        elif kind == "bloat":       # value kept, three dead lets added
            from expr import Var
            for name, k in (("zx", 3), ("zy", 2), ("zz", 1)):
                final = Let(name, Add((Var("x"), Const(k))), final)
        elif kind == "scope":       # value kept, shadowing let
            final = Let("a", Const(0), Let("a", Const(0), final))
        return final, applied
    return apply_fn


def _math_value_patch():
    """SYN: make the M0 check's final trees evaluate off by one."""
    probes = fg.build_probes()
    starts = {probes[p].equation for p in fg.ANCHORS}
    real = eval_prog

    def patched(tree, env):
        v = real(tree, env)
        return v if tree in starts else v + 1
    return mock.patch.object(fg, "eval_prog", patched)


# ---- cases ------------------------------------------------------------------
# (name, engine, candidate, kwargs, expected verdict, expected reason or None)
CASES = [
    # math (the existing M0 slot, lifted)
    ("math  POS known-good", "math", MATH_GOOD, {}, "PASS", None),
    ("math  NEG dead move", "math",
     ("EXPAND_POW", "DISTRIBUTE", "DERIV_EXPAND", "COLLECT"), {},
     "FAIL", "DEAD_MOVE"),
    ("math  NEG bloated", "math", MATH_GOOD + ("ADD_CANCEL",) * 2, {},
     "FAIL", "BLOATED"),
    ("math  NEG not a move", "math",
     ("EXPAND_POW", "DISTRIBUTE", "TANH_SQUASH"), {}, "FAIL", "A"),
    ("math  NEG gate rejects", "math", ("COLLECT",) * 4, {}, "FAIL", "GATE"),
    ("math  NEG original back", "math", tuple(fg.BASES["m0"]), {},
     "FAIL", "FITS_BUT_UNCHANGED"),
    # code
    ("code  POS known-good", "code", ("CONSTANT_FOLD", "INLINE_LET"), {},
     "PASS", None),
    ("code  NEG dead move", "code", ("BRANCH_FOLD",), {}, "FAIL", "DEAD_MOVE"),
    ("code  NEG not replayable", "code", ("CROSSOVER",), {}, "FAIL", "A"),
    ("code  NEG bloated (SYN)", "code", ("INLINE_LET",),
     {"apply_fn": _tamper_code("bloat")}, "FAIL", "BLOATED"),
    ("code  NEG behavior (SYN)", "code", ("INLINE_LET",),
     {"apply_fn": _tamper_code("behavior")}, "FAIL", "C-BEHAVIOR"),
    ("code  NEG scope (SYN)", "code", ("INLINE_LET",),
     {"apply_fn": _tamper_code("scope")}, "FAIL", "C-SCOPE"),
    ("code  NEG mini-run worse (hook)", "code", ("INLINE_LET",),
     {"mini_fn": lambda c, seed: (False, "worse")}, "FAIL", "C3"),
    # calculus
    ("calc  POS known-good", "calculus", CALC_GOOD, {}, "PASS", None),
    ("calc  NEG dead move", "calculus", CALC_GOOD + ("BRANCH_FOLD",), {},
     "FAIL", "DEAD_MOVE"),
    ("calc  NEG bloated", "calculus", CALC_GOOD + ("ADD_CANCEL",), {},
     "FAIL", "BLOATED"),
    ("calc  NEG dodges derivative", "calculus", ("EXPAND_POW", "COMBINE_POW"),
     {}, "FAIL", "C-DERIV"),
    ("calc  NEG value (SYN)", "calculus", CALC_GOOD,
     {"apply_fn": _tamper_moves(1)}, "FAIL", "C2"),
    ("calc  NEG not a move", "calculus", ("DERIV_EXPAND", "TANH_SQUASH"), {},
     "FAIL", "A"),
    ("calc  NEG original back", "calculus", tuple(CHAMP22), {},
     "FAIL", "FITS_BUT_UNCHANGED"),
    ("calc  NEG mini-run worse (hook)", "calculus", CALC_GOOD,
     {"mini_fn": lambda c, o, seed: (False, "worse")}, "FAIL", "C3"),
    # physics
    ("phys  POS known-good", "physics", PHYS_GOOD, {}, "PASS", None),
    ("phys  NEG dead move", "physics", PHYS_GOOD + ("BRANCH_FOLD",), {},
     "FAIL", "DEAD_MOVE"),
    ("phys  NEG bloated", "physics", PHYS_GOOD + ("ADD_CANCEL",) * 2, {},
     "FAIL", "BLOATED"),
    ("phys  NEG dimension breaks", "physics", PHYS_GOOD + ("ADD_CANCEL",), {},
     "FAIL", "C-DIM"),
    ("phys  NEG dodges derivative", "physics", ("EXPAND_POW", "MACRO6"), {},
     "FAIL", "C-DERIV"),
    ("phys  NEG value (SYN)", "physics", PHYS_GOOD,
     {"apply_fn": _tamper_moves(1)}, "FAIL", "C2"),
    ("phys  NEG original back", "physics", fe.default_orig("physics"), {},
     "FAIL", "FITS_BUT_UNCHANGED"),
    ("phys  NEG mini-run worse (hook)", "physics", PHYS_GOOD,
     {"mini_fn": lambda c, o, seed: (False, "worse")}, "FAIL", "C3"),
]


def structural_checks():
    """Non-verdict checks: prune equivalence, resolve_line, determinism."""
    out = []
    # Pruning dead items leaves every probe's final state unchanged.
    for engine, line in (("calculus", tuple(CHAMP22)),
                         ("physics", fe.default_orig("physics"))):
        sp = fe._spec(engine)
        pruned = fe.prune_dead(engine, line)
        same = all(fe._apply_moves(sp, line, p)[0]
                   == fe._apply_moves(sp, pruned, p)[0] for p in sp["order"])
        out.append((f"prune_dead keeps finals ({engine})", same))
    # resolve_line expands bank names and leaves stock names alone.
    bank = {"CRUNCH2": {"combo": ["EXPAND_POW", "DISTRIBUTE"]}}
    out.append(("resolve_line expands bank name",
                fe.resolve_line(("CRUNCH2", "FACTOR"), bank)
                == ("EXPAND_POW", "DISTRIBUTE", "FACTOR")))
    # Repeatable: same candidate, same verdict, twice.
    a = fe.fitback_engine_check("calculus", CALC_GOOD)[:2]
    b = fe.fitback_engine_check("calculus", CALC_GOOD)[:2]
    out.append(("repeatable verdict", a == b))
    # Unknown engine is an error, not a silent pass.
    try:
        fe.fitback_engine_check("language", ("COLLECT",))
        out.append(("unknown engine raises", False))
    except ValueError:
        out.append(("unknown engine raises", True))
    return out


def main():
    n_fail = 0
    for name, engine, cand, kw, exp_verdict, exp_reason in CASES:
        verdict, reason, _ = fe.fitback_engine_check(engine, cand, **kw)
        ok = (verdict == exp_verdict
              and (exp_reason is None or reason == exp_reason))
        n_fail += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {name}: verdict={verdict} "
              f"reason={reason} (expected {exp_verdict}"
              f"{' ' + exp_reason if exp_reason else ''})")
    # math value control (SYN): patched evaluator
    with _math_value_patch():
        verdict, reason, _ = fe.fitback_engine_check("math", MATH_GOOD)
    ok = verdict == "FAIL" and reason == "C2"
    n_fail += 0 if ok else 1
    print(f"{'OK  ' if ok else 'FAIL'} math  NEG value (SYN): "
          f"verdict={verdict} reason={reason} (expected FAIL C2)")
    for name, ok in structural_checks():
        n_fail += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {name}")
    total = len(CASES) + 1 + len(structural_checks())
    print()
    if n_fail:
        print(f"{n_fail} case(s) FAILED")
        return 1
    print(f"all {total} cases pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
