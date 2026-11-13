#!/usr/bin/env python3
"""Tests for the fit-back promotion rule.

Repair is checked exactly. The PROMOTE path uses a mini-run hook so
the test does not re-run the loops; the hook is not used for a case
that must fail before the mini-run. Math's cut is real, and one math
decision runs the real M0 check.
"""
import os
import sys

os.environ["PYTHONHASHSEED"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fitback_promote as fp                                  # noqa: E402
from run_crunch import BASES                                   # noqa: E402

CALC_GOOD = ("DERIV_EXPAND", "MACRO3", "SPLIT_COEFF", "MACRO10", "MACRO9",
             "MACRO8", "MACRO14", "MACRO11", "MACRO6")
MATH_DEAD = ("EXPAND_POW", "DISTRIBUTE", "ADD_CANCEL", "EXPAND_POW",
             "EXPAND_POW")


def hook(*_args, **_kwargs):
    return True, "hook"


def main():
    n_fail = 0

    def check(name, ok):
        nonlocal n_fail
        n_fail += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {name}")

    # Dead tail is removed. The kept prefix is what actually ran.
    cut = fp.cut_math(MATH_DEAD)
    check("math cut drops the stopping tail",
          len(cut) < len(MATH_DEAD) and cut == MATH_DEAD[:len(cut)])
    check("math cut is a proper prefix", cut != MATH_DEAD)

    repaired, why = fp.repair_line(
        "calculus", CALC_GOOD + ("BRANCH_FOLD",))
    check("calc repair drops a move that never fires",
          why is None and repaired == CALC_GOOD)

    repaired, why = fp.repair_line("code", ("CROSSOVER",))
    check("code crossover is not replayable",
          repaired is None and why == "NO_REPLAYABLE_LINE")

    repaired, why = fp.repair_line("code", ("BRANCH_FOLD",))
    check("code dead move repairs to empty",
          repaired is None and why == "EMPTY")

    # Already-clean line, already installed: nothing to do.
    held = fp.decide_promotion("calculus", CALC_GOOD, CALC_GOOD)
    check("unchanged line is kept",
          held["decision"] == "KEEP" and held["reason"] == "UNCHANGED"
          and held["line"] == CALC_GOOD)

    # Dead move repaired, then the live line passes (mini-run hooked).
    promoted = fp.decide_promotion(
        "calculus", CALC_GOOD + ("BRANCH_FOLD",), ("DERIV_EXPAND",),
        mini_fn=hook)
    check("calc live part is promoted",
          promoted["decision"] == "PROMOTE"
          and promoted["line"] == CALC_GOOD)

    # ADD_CANCEL fires and bloats. Repair cannot make it fit, so the
    # current base stays. This fails before the mini-run.
    kept = fp.decide_promotion(
        "calculus", CALC_GOOD + ("ADD_CANCEL",), CALC_GOOD)
    check("bloated calc line keeps the current base",
          kept["decision"] == "KEEP" and kept["reason"] == "BLOATED"
          and kept["line"] == CALC_GOOD)

    kept = fp.decide_promotion("code", ("CROSSOVER",), ())
    check("code splice keeps the installed line",
          kept["decision"] == "KEEP"
          and kept["reason"] == "NO_REPLAYABLE_LINE"
          and kept["line"] == ())

    promoted = fp.decide_promotion(
        "code", ("CONSTANT_FOLD", "INLINE_LET"), (), mini_fn=hook)
    check("replayable code line is promoted",
          promoted["decision"] == "PROMOTE"
          and promoted["line"] == ("CONSTANT_FOLD", "INLINE_LET"))

    # Real M0 check, not a hook. The dead tail is cut first; whatever
    # remains is promoted only if it passes, and the uncut line is
    # never what gets installed.
    decided = fp.decide_promotion("math", MATH_DEAD, tuple(BASES["m0"]))
    check("math does not install the uncut dead line",
          decided["line"] != MATH_DEAD)
    check("math keep-or-promote is one of the two",
          decided["decision"] in ("KEEP", "PROMOTE"))
    if decided["decision"] == "KEEP":
        check("math keep leaves the current base",
              decided["line"] == tuple(BASES["m0"]))
    else:
        check("math promote is the cut prefix",
              decided["line"] == cut and decided["reason"] == "PASS")

    print()
    if n_fail:
        print(f"{n_fail} case(s) FAILED")
        return 1
    print("all promotion cases pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
