#!/usr/bin/env python3
"""Win is a reward, loss is a penalty.
A tie is a loss for the reigning champion only."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import dual_arena as dual
import net_arena as na
import rivalry as rv
import rubric_exam as rub


def main():
    n_fail = 0

    def check(name, ok):
        nonlocal n_fail
        n_fail += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {name}")

    who, pay_a, pay_b = dual.face_off(0.8, 0.5)
    check("a win pays the winner a reward", who == "a" and pay_a == dual.REWARD)
    check("a loss pays the loser a penalty", pay_b == -rv.LOSS_PENALTY)
    who, pay_a, pay_b = dual.face_off(0.4, 0.4, reigning="a")
    check("a tie is a loss only for the reigning champion",
          who == "tie" and pay_a == -rv.LOSS_PENALTY and pay_b == 0.0)
    who, pay_a, pay_b = dual.face_off(0.4, 0.4, reigning="b")
    check("the other side is not penalized when it is not reigning",
          pay_a == 0.0 and pay_b == -rv.LOSS_PENALTY)

    exam = na.build_exam(n=48, seed=3)
    ahead = na.Net(np.array([1.0, 0.0, 0.0, 0.0]))
    bar = na.crossexam(ahead, exam)
    already = dual.through_machine(ahead, bar - 0.5, exam, np.random.default_rng(1), tries=5)
    check("a net already past the bar does not go through the machine",
          already["steps"] == 0 and already["out"])

    check("the right answer is the higher rubric grade",
          rub.best_index([4, 40, 10]) == 1)
    check("a tie on the grade keeps the earlier sequence",
          rub.best_index([20, 20, 5]) == 0)

    print()
    if n_fail:
        print(f"{n_fail} case(s) FAILED")
        return 1
    print("all rivalry cases pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
