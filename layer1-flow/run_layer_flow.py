#!/usr/bin/env python3
"""Run the three-layer flow and report whether layer 1 and layer 2 moved.

Usage: PYTHONHASHSEED=0 python3 run_layer_flow.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layer_flow as lf

RESULTS = os.path.join(HERE, "layer_flow_results.json")


def main():
    out = lf.run(gens=6, pop=8, seed=11)
    print(f"floor  fat {out['floor']['fat']:.3f}  "
          f"lean {out['floor']['lean']:.3f}  "
          f"all {out['floor']['all']:.3f}")
    for rec in out["history"]:
        tag = "LIFTED, committed" if rec["committed"] else "below floor, selector held"
        print(f"gen {rec['gen']}: layer1 {rec['fat']:.3f}  "
              f"layer2 {rec['lean']:.3f}  "
              f"strip {rec['overall']:.3f}  {tag}")
    first, last = out["history"][0], out["history"][-1]
    print(f"layer 1 moved {last['fat'] - first['fat']:+.3f}")
    print(f"layer 2 moved {last['lean'] - first['lean']:+.3f}")
    json.dump(out, open(RESULTS, "w"), indent=1)
    print("wrote", RESULTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
