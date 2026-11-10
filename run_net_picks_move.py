#!/usr/bin/env python3
"""Runner for the net-picks-the-move system (Adrian's design, 2026-11-10).

The net picks the MOVE (not just predicts which random sequence is
best). Each round the net builds 3 sequences for the micro tournament
(fat) and 3 for the macro tournament (lean, profit), and a shadow
uniform-random policy builds 3 from the same base in each tournament
for the paired net-vs-random comparison.

Usage:
  PYTHONHASHSEED=0 python3 run_net_picks_move.py [--rounds 20] [--seeds 11,22]
      [--out net_picks_move_results.json] [--base M0]
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from mutation import SEED_M0
from net_picks_move import MovePickerPolicy, run_net_move_cycle
from run_design_b import build_probes

BASES = {"M0": SEED_M0}

# The current system's random-sampling baseline (ABC tournament with
# random generate_batch, post-marketplace, post-stall-guard): the
# numbers the net-picks-the-move system is compared against.
ABC_RANDOM_BASELINE = {
    "seed_11": {"fat_sizes": [234, 238, 179, 184],
                "lean_sizes": [233, 176, 176, 176],
                "mean_accuracy": 0.625},
    "seed_22": {"fat_sizes": [173, 172, 179, 174],
                "lean_sizes": [182, 176, 182, 173],
                "mean_accuracy": 1.0},
}


def run_seed(seed, rounds, base_seq, max_len=5):
    probes = build_probes()
    policy = MovePickerPolicy(seed=seed)
    rng = random.Random(seed)
    t0 = time.time()
    records = run_net_move_cycle(base_seq, policy, probes, rng, rounds=rounds,
                                 label=f"s{seed}", max_len=max_len)
    secs = round(time.time() - t0, 1)
    n = len(records)
    summary = {
        "seed": seed,
        "rounds": n,
        "mean_micro_gate_pass": round(sum(r["micro_gate_pass"] for r in records) / (3 * n), 3) if n else None,
        "mean_macro_gate_pass": round(sum(r["macro_gate_pass"] for r in records) / (3 * n), 3) if n else None,
        "mean_rand_micro_gate_pass": round(sum(r["rand_micro_gate_pass"] for r in records) / (3 * n), 3) if n else None,
        "mean_rand_macro_gate_pass": round(sum(r["rand_macro_gate_pass"] for r in records) / (3 * n), 3) if n else None,
        "mean_micro_win": round(sum(r["micro_win"] for r in records) / n, 3) if n else None,
        "mean_macro_win": round(sum(r["macro_win"] for r in records) / n, 3) if n else None,
        "mean_win": round(sum(r["micro_win"] + r["macro_win"] for r in records) / (2 * n), 3) if n else None,
        "lean_gate_pass": f"{sum(1 for r in records if r['lean_gate'])}/{n}",
        "lean_smaller_or_equal": f"{sum(1 for r in records if r['lean_size'] <= r['fat_size'])}/{n}",
        "micro_stalls": sum(1 for r in records if r["micro_stall"]),
        "macro_stalls": sum(1 for r in records if r["macro_stall"]),
        "fat_sizes": [r["fat_size"] for r in records],
        "lean_sizes": [r["lean_size"] for r in records],
        "secs": secs,
    }
    return {"seed": seed, "records": records, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--seeds", default="11,22", help="comma-separated seeds")
    ap.add_argument("--out", default="net_picks_move_results.json")
    ap.add_argument("--base", default="M0")
    ap.add_argument("--max-len", type=int, default=5)
    args = ap.parse_args()
    base_seq = BASES[args.base]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    all_results = {"rounds": args.rounds, "seeds": seeds, "base": args.base,
                   "max_len": args.max_len,
                   "abc_random_baseline": ABC_RANDOM_BASELINE, "runs": []}
    for seed in seeds:
        res = run_seed(seed, args.rounds, base_seq, max_len=args.max_len)
        all_results["runs"].append(res)
        print(f"seed {seed}: {json.dumps(res['summary'])}")
    n_runs = len(all_results["runs"])
    pooled = {
        "mean_micro_gate_pass": round(sum(r["summary"]["mean_micro_gate_pass"] for r in all_results["runs"]) / n_runs, 3),
        "mean_macro_gate_pass": round(sum(r["summary"]["mean_macro_gate_pass"] for r in all_results["runs"]) / n_runs, 3),
        "mean_rand_micro_gate_pass": round(sum(r["summary"]["mean_rand_micro_gate_pass"] for r in all_results["runs"]) / n_runs, 3),
        "mean_rand_macro_gate_pass": round(sum(r["summary"]["mean_rand_macro_gate_pass"] for r in all_results["runs"]) / n_runs, 3),
        "mean_micro_win": round(sum(r["summary"]["mean_micro_win"] for r in all_results["runs"]) / n_runs, 3),
        "mean_macro_win": round(sum(r["summary"]["mean_macro_win"] for r in all_results["runs"]) / n_runs, 3),
        "mean_win": round(sum(r["summary"]["mean_win"] for r in all_results["runs"]) / n_runs, 3),
    }
    all_results["summary"] = pooled
    print("SUMMARY:", json.dumps(pooled))
    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
