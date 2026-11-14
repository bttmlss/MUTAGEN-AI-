#!/usr/bin/env python3
"""The lifted equation still equals its formula, and a change that
breaks the number does not pass the gate."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from expr import Const
from gained_equations import EQUATIONS
from run_gained_engines import evaluate_seq, value_holds
from mutation import SEED_M0


def main():
    n_fail = 0

    def check(name, ok):
        nonlocal n_fail
        n_fail += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {name}")

    names = {
        "price": ["base", "usage", "step"],
        "profit": ["bounty", "cost"],
        "total": ["bounty", "cost"],
        "calc2": ["res", "passed", "shrink"],
    }
    for key, (build, formula) in EQUATIONS.items():
        eq = build().equation
        check(f"{key} starts equal to its formula",
              value_holds(eq, formula, names[key], 30, 11))

    build, formula = EQUATIONS["profit"]
    eq = build().equation
    row = evaluate_seq(tuple(SEED_M0), eq, formula, names["profit"], 11)
    check("a sequence that breaks nothing keeps the gate available",
          row["holds"] is True)

    broken = Const(0)
    check("a constant is not the profit formula",
          value_holds(broken, formula, names["profit"], 8, 3) is False)

    print()
    if n_fail:
        print(f"{n_fail} case(s) FAILED")
        return 1
    print("all gained-engine cases pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
