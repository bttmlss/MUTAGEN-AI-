#!/usr/bin/env python3
"""The keep rule: a drop is a refusal, a tie is a refusal, a rise is kept."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import better_rule as br


def main():
    n_fail = 0

    def check(name, ok):
        nonlocal n_fail
        n_fail += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {name}")

    before = {("math", "micro"): 0.5, ("code", "macro"): 0.4, ("net", "pick"): 1.0}
    keep, why, cells = br.decide(before, {**before, ("math", "micro"): 0.4})
    check("a drop is refused", keep is False and why == "worse" and cells == [("math", "micro")])
    keep, why, _ = br.decide(before, dict(before))
    check("no change is refused", keep is False and why == "same")
    keep, why, cells = br.decide(before, {**before, ("code", "macro"): 0.6})
    check("a rise with nothing else down is kept",
          keep is True and why == "better" and cells == [("code", "macro")])

    rows = [
        {"seq": ("A",), "gate": True, "bounty": 1.0, "cost": 1.2},
        {"seq": ("B", "C"), "gate": True, "bounty": 0.25, "cost": 1.0},
        {"seq": ("D",), "gate": False, "bounty": 0.0, "cost": 0.1},
    ]
    chosen = br.pick(rows, br.RULES["profit"])
    check("profit picks the higher bounty minus cost", chosen["seq"] == ("A",))
    check("the net scores a hit when the pick is the best real grade",
          br.net_hit(rows, chosen, br.grade_micro) == 1.0)
    weak = br.pick(rows, br.RULES["cheapest"])
    check("cheapest can pick a worse real grade", weak["seq"] == ("B", "C"))
    check("the net scores a miss on that pick",
          br.net_hit(rows, weak, br.grade_micro) == 0.0)

    print()
    if n_fail:
        print(f"{n_fail} case(s) FAILED")
        return 1
    print("all better-rule cases pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
