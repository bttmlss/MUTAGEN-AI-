#!/usr/bin/env python3
"""Show the place chart on a small, known pattern.

FACTOR did the work on math/micro. COLLECT did the work on
calculus/macro. EXPAND_POW rode along on calculus and changed
nothing, so it is not on that chart. The chart must not hand
FACTOR to calculus.

Usage: PYTHONHASHSEED=0 python3 run_place_chart.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import place_chart as pc

RESULTS = os.path.join(HERE, "place_chart_results.json")


def main():
    chart = pc.PlaceChart()
    for _ in range(10):
        s = chart.stamp("FACTOR", "math", "micro", round_no=1)
        chart.through(s["id"], True, True)
    for _ in range(4):
        s = chart.stamp("FACTOR", "calculus", "macro", round_no=1)
        chart.through(s["id"], False, True)
    for _ in range(2):
        s = chart.stamp("COLLECT", "calculus", "macro", round_no=1)
        chart.through(s["id"], True, True)
    s = chart.stamp("EXPAND_POW", "calculus", "macro", round_no=1)
    chart.through(s["id"], True, False)
    for _ in range(6):
        s = chart.stamp("INLINE_LET", "code", "macro", round_no=1)
        chart.through(s["id"], True, True)

    places = [("math", "micro"), ("calculus", "macro"),
              ("code", "macro"), ("physics", "micro")]
    out = {"global_winner": chart.global_winner(), "places": {}}
    for engine, layer in places:
        rows = chart.chart(engine, layer)
        rec = {"recommend": chart.recommend(engine, layer),
               "leaders": chart.leaders(engine, layer),
               "chart": rows}
        out["places"][f"{engine}/{layer}"] = rec
        shown = ", ".join(f"{r['move']} {r['share']:.2f}" for r in rows) or "(empty)"
        print(f"{engine}/{layer}: {shown}  -> {rec['recommend']}")
    print(f"global winner, which the chart does not use: {out['global_winner']}")
    json.dump(out, open(RESULTS, "w"), indent=1)
    print("wrote", RESULTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
