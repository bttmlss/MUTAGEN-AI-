#!/usr/bin/env python3
"""Run the Engine G reduction path on four bloated challenges.

Usage: PYTHONHASHSEED=0 python3 run_engine_g_d.py
Writes engine_g_d_results.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import engine_g_d as g

RESULTS = os.path.join(HERE, "engine_g_d_results.json")


def main():
    rows = g.run(seed=11, rounds=4)
    for rec in rows:
        sites = sum(rec["d_sites"].values())
        print(f"{rec['clean']}/{rec['family']}: "
              f"{rec['start_vector']} -> {rec['final_vector']} "
              f"improved={rec['improved']} behavior={rec['behavior_ok']} "
              f"d_sites={sites} bank={rec['bank']}")
    json.dump(rows, open(RESULTS, "w"), indent=1)
    print("wrote", RESULTS)
    bad = [r for r in rows if not r["behavior_ok"] or not r["dominated"]]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
