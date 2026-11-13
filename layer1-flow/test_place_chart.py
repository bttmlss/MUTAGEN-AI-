#!/usr/bin/env python3
"""Tests for the place chart."""
import os
import sys

os.environ["PYTHONHASHSEED"] = "0"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import place_chart as pc


def main():
    n_fail = 0

    def check(name, ok):
        nonlocal n_fail
        n_fail += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {name}")

    chart = pc.PlaceChart()
    a = chart.stamp("FACTOR", "math", "micro", round_no=1)
    b = chart.stamp("FACTOR", "math", "micro", round_no=1)
    check("each change gets its own id", a["id"] != b["id"])
    check("the stamp carries the place",
          a["engine"] == "math" and a["layer"] == "micro")

    # FACTOR did the work ten times on math/micro.
    for _ in range(10):
        s = chart.stamp("FACTOR", "math", "micro")
        chart.through(s["id"], True, True)
    # FACTOR was tried on calculus and the sequence failed.
    for _ in range(4):
        s = chart.stamp("FACTOR", "calculus", "macro")
        chart.through(s["id"], False, True)
    # COLLECT did the work twice on calculus/macro.
    for _ in range(2):
        s = chart.stamp("COLLECT", "calculus", "macro")
        chart.through(s["id"], True, True)
    # A passenger rode through on calculus and changed nothing.
    s = chart.stamp("EXPAND_POW", "calculus", "macro")
    chart.through(s["id"], True, False)

    check("the global tally would pick FACTOR",
          chart.global_winner() == "FACTOR")
    check("math micro recommends FACTOR",
          chart.recommend("math", "micro") == "FACTOR")
    check("calculus macro recommends COLLECT, not the global winner",
          chart.recommend("calculus", "macro") == "COLLECT")
    check("a passenger that changed nothing is not on the chart",
          [r["move"] for r in chart.chart("calculus", "macro")] == ["COLLECT"])
    check("a place with no worker recommends nothing",
          chart.recommend("physics", "micro") is None)
    check("the shares at a place sum to 1",
          abs(sum(r["share"] for r in chart.chart("math", "micro")) - 1.0) < 1e-9)

    # Work inside a sequence that did not come back out does not count.
    s = chart.stamp("INLINE_LET", "code", "micro")
    chart.through(s["id"], False, True)
    check("work inside a failed sequence is not recommended",
          chart.recommend("code", "micro") is None)

    # A tie is not a winner.
    tied = pc.PlaceChart()
    for move in ("ADD_CANCEL", "COLLECT"):
        s = tied.stamp(move, "code", "macro")
        tied.through(s["id"], True, True)
    check("a tie recommends nothing",
          tied.recommend("code", "macro") is None)
    check("a tie still names both leaders",
          tied.leaders("code", "macro") == ["ADD_CANCEL", "COLLECT"])

    print()
    if n_fail:
        print(f"{n_fail} case(s) FAILED")
        return 1
    print("all place-chart cases pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
