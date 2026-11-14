#!/usr/bin/env python3
"""Two arenas run first. Their champions face off once, at the end.

The loser goes through the mutagen until it beats the rival. A tie
is a loss for the reigning champion only. Arena A holds the belt
going in.

Usage: PYTHONHASHSEED=0 python3 run_rivalry.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dual_arena as dual

RESULTS = os.path.join(HERE, "rivalry_results.json")
SEEDS = (11, 22, 33)


def main():
    out = []
    for seed in SEEDS:
        rec = dual.run_dual(gens=20, seed=seed)
        print(f"seed {seed}: A {rec['a']:.1f}  B {rec['b']:.1f}  "
              f"best in the pool {rec['ceiling']:.1f}  {rec['result']}  "
              f"pay {rec['pay_a']} / {rec['pay_b']}")
        for side, row in rec["machine"].items():
            print(f"  {side} through the machine: {row['steps']} steps, "
                  f"grade {row['score']:.1f}, out={row['out']}")
        out.append(rec)
    json.dump(out, open(RESULTS, "w"), indent=1)
    print("wrote", RESULTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
