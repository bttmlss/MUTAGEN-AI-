#!/usr/bin/env python3
"""Tests for the Engine G reduction path.

The shipped Engine G and Coding D files are not modified.
"""
import os
import sys

os.environ["PYTHONHASHSEED"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from code_bloat import generate_challenge
from expr import Add, Const, Mul, Var, node_count
import engine_g_d as g


def main():
    n_fail = 0

    def check(name, ok):
        nonlocal n_fail
        n_fail += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {name}")

    identity, _ = generate_challenge("C1", "identity", 11)
    sites = g.site_report(identity)
    check("identity bloat has a fold or identity site",
          sites["CONSTANT_FOLD"] + sites["IDENTITY_REDUCE"] > 0)

    binding, _ = generate_challenge("C3", "binding", 11)
    sites = g.site_report(binding)
    check("binding bloat has an unused or duplicate Let site",
          sites["REMOVE_UNUSED"] + sites["DEDUP_LET"] > 0)

    branch, _ = generate_challenge("C4", "branch", 11)
    sites = g.site_report(branch)
    check("branch bloat has a fold site", sites["BRANCH_FOLD"] > 0)

    # An expansion grows N. It passes behavior (it is the same tree
    # plus a useless add of zero, built raw) but must not be chosen.
    x = Var("x")
    start = Mul((Add((x, Const(2))), Const(3)))
    bigger = Mul((Add((Add((x, Const(2))), Const(0))), Const(3)))
    picked = g.choose(start, start, [("EXTRACT_CSE", bigger)])
    check("an expansion is not installed", picked is None)
    check("the expansion really is bigger",
          node_count(bigger) > node_count(start))

    bank = g.ReductionBank()
    check("a move that does not fire is not banked",
          bank.consider("CONSTANT_FOLD", start, start) is False)
    check("an expansion is not banked",
          bank.consider("EXTRACT_CSE", start, bigger) is False)

    rec = g.reduce_program(identity, rounds=4)
    check("reduced program still passes the yardstick", rec["behavior_ok"])
    check("champion did not grow",
          rec["final_vector"][0] <= rec["start_vector"][0])
    check("identity reduction banked a move", len(rec["bank"]) > 0)
    check("banked move fired at least once",
          all(v["fires"] >= 1 for v in rec["bank"].values()))

    # The installed line dominates the start when it moved.
    if rec["improved"]:
        check("improved vector dominates the start",
              rec["final_vector"] != rec["start_vector"])
    else:
        check("unimproved champion is the start",
              rec["final_vector"] == rec["start_vector"])

    print()
    if n_fail:
        print(f"{n_fail} case(s) FAILED")
        return 1
    print("all engine-g-d cases pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
