#!/usr/bin/env python3
"""Tests for the net arena.

The shipped loops and the earlier arena are not modified.
"""
import os
import sys

os.environ["PYTHONHASHSEED"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

import net_arena as na


def main():
    n_fail = 0

    def check(name, ok):
        nonlocal n_fail
        n_fail += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {name}")

    exam = na.build_exam(n=48, seed=11)
    floor = na.CHANCE

    zero = na.Net(np.zeros(na.N_FEATURES))
    zero_score = na.crossexam(zero, exam)
    check("a zero net sits on the floor", abs(zero_score - floor) < 1e-9)
    check("the floor is not a lift", na.lifts_off(zero_score) is False)

    right = na.Net(np.array([1.0, 0.0, 0.0, 0.0]))
    right_score = na.crossexam(right, exam)
    check("a net on the signal lifts off the floor",
          right_score > floor and na.lifts_off(right_score))

    wrong = na.Net(np.array([-1.0, 0.0, 0.0, 0.0]))
    wrong_score = na.crossexam(wrong, exam)
    check("the wrong sign stays under the floor", wrong_score < floor)

    # A generation whose champion is under the floor does not touch
    # the selector.
    selector = na.Net(np.array([0.5, 0.0, 0.0, 0.0]))
    before = selector.w.copy()
    base = na.Net(np.zeros(na.N_FEATURES))
    rng = np.random.default_rng(1)
    # Force the outcome: compete a population we control.
    weak = [na.Net(np.zeros(na.N_FEATURES)) for _ in range(3)]
    winner, scores = na.compete(weak, exam)
    check("a floor population does not lift",
          not any(na.lifts_off(s) for s in scores))

    rec, champ = na.run_generation(base, selector, exam, rng, pop=4,
                                   scale=0.0)
    # scale 0 keeps every mutation on the parent, so the champion is
    # the zero net and must not be committed.
    check("a floor champion is not committed", rec["committed"] is False)
    check("the selector is unchanged below the floor",
          np.allclose(selector.w, before))

    # A champion that lifts is written into the selector.
    selector = na.Net(np.zeros(na.N_FEATURES))
    base = right.copy()
    rng = np.random.default_rng(2)
    rec, champ = na.run_generation(base, selector, exam, rng, pop=4,
                                   scale=0.0)
    check("a lifted champion is committed", rec["committed"] is True)
    check("committed weights are the champion's",
          np.allclose(selector.w, champ.w))
    check("the champion spawned as the next base",
          np.allclose(champ.w, base.w))

    # The parent is a member. A worse mutation does not beat it.
    parent = right.copy()
    worse = na.Net(np.array([-1.0, 0.0, 0.0, 0.0]))
    winner, scores = na.compete([parent, worse], exam)
    check("the better net wins the exam", winner == 0)
    check("the worse net scored lower", scores[1] < scores[0])

    print()
    if n_fail:
        print(f"{n_fail} case(s) FAILED")
        return 1
    print("all net-arena cases pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
