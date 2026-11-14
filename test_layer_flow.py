#!/usr/bin/env python3
"""Tests for the three-layer flow."""
import os, sys
os.environ["PYTHONHASHSEED"] = "0"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import layer_flow as lf


def main():
    n_fail = 0
    def check(name, ok):
        nonlocal n_fail
        n_fail += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {name}")

    exam = lf.build_exam(seed=11)
    floors = lf.chance_of(exam)
    zero = lf.Net(np.zeros(lf.N_FEATURES))
    card = lf.strip(zero, exam)
    check("a net with no opinion sits on the floor",
          abs(lf._mean(card["fat"]) - floors["fat"]) < 1e-9)
    check("the floor is not a lift",
          lf.lifts_off(floors["all"], floors["all"]) is False)

    right = lf.Net(np.array([1.0, 0.0, 0.0, 0.0]))
    right_card = lf.strip(right, exam)
    right_all = lf._mean({**right_card["fat"], **right_card["lean"]})
    check("a net on the signal clears the floor",
          lf.lifts_off(right_all, floors["all"]))
    check("layer 1 cells move when the net is right",
          lf._mean(right_card["fat"]) > floors["fat"])
    check("layer 2 cells move when the net is right",
          lf._mean(right_card["lean"]) > floors["lean"])

    # A code candidate whose layer 1 engine did not fit back is not
    # a product, even if the candidate itself fits back.
    items = [[{"x": np.array([1.0, 0, 0, 0]), "quality": 1.0,
               "fits_back": True, "engine_fits": False},
              {"x": np.array([0.0, 0, 0, 0]), "quality": 0.0,
               "fits_back": True, "engine_fits": True}]]
    s = lf.cell_score(right, items, "lean")
    # The unfit engine is removed before the net picks. One eligible
    # candidate remains, and it is the measured best, so the net is
    # right on what is left.
    check("layer 2 drops a candidate with no fit-back engine",
          s == 1.0)

    # Below the floor, the selector is not rewritten.
    selector = lf.Net(np.array([0.2, 0, 0, 0]))
    before = selector.w.copy()
    base = lf.Net(np.zeros(lf.N_FEATURES))
    rng = np.random.default_rng(1)
    rec, champ = lf.run_generation(base, selector, exam, floors["all"],
                                   rng, pop=3, scale=0.0)
    check("a floor champion is not committed", rec["committed"] is False)
    check("selector held below the floor", np.allclose(selector.w, before))

    print()
    if n_fail:
        print(f"{n_fail} case(s) FAILED")
        return 1
    print("all layer-flow cases pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
