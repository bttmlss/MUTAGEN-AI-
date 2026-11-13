#!/usr/bin/env python3
"""Run the layer-1 / layer-2 net arena.

Usage: PYTHONHASHSEED=0 python3 run_net_arena_layers.py
Writes net_arena_layers_results.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import net_arena as na

RESULTS = os.path.join(HERE, "net_arena_layers_results.json")


def main():
    out = na.run_arena(gens=6, pop=8, seed=11)
    for rec in out["history"]:
        print(f"gen {rec['gen']}: champ {rec['champ_score']:.3f} "
              f"floor {rec['floor']:.3f} "
              f"{'LIFTED, committed' if rec['committed'] else 'below floor, selector held'} "
              f"selector {rec['selector']}")
    print(f"final base score {out['final_base_score']:.3f}")
    json.dump(out, open(RESULTS, "w"), indent=1)
    print("wrote", RESULTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
