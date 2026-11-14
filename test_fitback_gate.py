#!/usr/bin/env python3
"""Acceptance test for the fit-back gate (design section 10).

The eight worked cases from design section 6 must all return the
verdicts stated, repeatably, with the same seed. Plus the two
"splice the original back" checks (design section 10, step 3):
passing the original itself must give FITS_BUT_UNCHANGED.

Run: python3 test_fitback_gate.py
"""
import os
import sys

os.environ["PYTHONHASHSEED"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from expr import Add, Const, Mul, Pow, Var, normalize
from fitback_gate import ORIGINAL_PRIORITY, fitback_check
from run_crunch import BASES


def neg(x):
    return Mul(factors=(Const(-1), x))


def priority_pass():
    return normalize(Add(terms=(Var("bounty"), neg(Var("avg_cost")),
                            neg(Pow(Var("avg_cost"), 2)))))


def priority_fail_a():
    return Var("bounty")


def priority_fail_b():
    return normalize(Add(terms=(Var("avg_cost"), neg(Var("bounty")))))


def priority_fail_c():
    # Pow exponent 5 is out of range (0..4); do not normalize, so the
    # invalid node reaches the gate intact.
    return Add(terms=(Var("bounty"), neg(Var("avg_cost")),
                      neg(Pow(Var("avg_cost"), 5))))


CASES = [
    # (name, slot, candidate, expected verdict, expected reason(s))
    ("priority PASS", "priority", priority_pass(), "PASS", None),
    ("priority FAIL-a (bounty only)", "priority", priority_fail_a(),
     "FAIL", {"A3"}),
    ("priority FAIL-b (avg_cost - bounty)", "priority", priority_fail_b(),
     "FAIL", {"C1", "C2"}),  # ordering reversed; C1 and C2 are the same
    # property for priority, C1 is checked first
    ("priority FAIL-c (avg_cost^5)", "priority", priority_fail_c(),
     "FAIL", {"A5"}),
    ("M0 PASS", "M0", ("EXPAND_POW", "DISTRIBUTE", "FACTOR", "COLLECT"),
     "PASS", None),
    ("M0 FAIL-a (COLLECT x4)", "M0",
     ("COLLECT", "COLLECT", "COLLECT", "COLLECT"), "FAIL", {"GATE"}),
    ("M0 FAIL-b (TANH_SQUASH)", "M0",
     ("EXPAND_POW", "DISTRIBUTE", "TANH_SQUASH"), "FAIL", {"A"}),
    ("M0 FAIL-c (DERIV_EXPAND)", "M0",
     ("EXPAND_POW", "DISTRIBUTE", "DERIV_EXPAND", "COLLECT"),
     "FAIL", {"DEAD_MOVE"}),
    # Splice-the-original-back checks (design section 10, step 3).
    ("priority original back", "priority", ORIGINAL_PRIORITY,
     "FAIL", {"FITS_BUT_UNCHANGED"}),
    ("M0 original back", "M0", tuple(BASES["m0"]),
     "FAIL", {"FITS_BUT_UNCHANGED"}),
]


def main():
    n_fail = 0
    for name, slot, cand, exp_verdict, exp_reasons in CASES:
        verdict, reason, report = fitback_check(slot, cand)
        ok = verdict == exp_verdict
        if exp_reasons is not None:
            ok = ok and reason in exp_reasons
        status = "OK  " if ok else "FAIL"
        if not ok:
            n_fail += 1
        print(f"{status} {name}: verdict={verdict} reason={reason} "
              f"(expected {exp_verdict}"
              f"{' ' + '/'.join(sorted(exp_reasons)) if exp_reasons else ''})")
    print()
    if n_fail:
        print(f"{n_fail} case(s) FAILED")
        return 1
    print(f"all {len(CASES)} cases pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
