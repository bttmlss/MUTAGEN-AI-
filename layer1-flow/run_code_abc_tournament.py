#!/usr/bin/env python3
"""run_code_abc_tournament: CLI runner for Engine G's micro/macro
tournaments (code_abc_tournament.py).

Usage:
  python3 run_code_abc_tournament.py [--rounds 4] [--seeds 11,22]
      [--clean C1] [--family mixed] [--out code_abc_tournament_results.json]

Base program per seed: clean program `clean`, bloated by `family`
with that seed (code_bloat.generate_challenge). The cycle runs
micro (fatten) -> macro (lean) for `rounds` rounds; the lean
champion becomes the next base. Writes a JSON in the same shape as
abc_tournament_results.json (per-round fat/lean sizes, bounty,
accuracy, gate pass), plus the code complexity vectors and the bank
snapshot.
"""
import argparse
import json
import os
import random
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from expr import render
from code_abc_tournament import CodePredictor, run_code_fat_lean_cycle
from code_bloat import generate_challenge
from code_complexity import format_vector
from code_simplify_bank import SimplifyBank


def _serialize_record(rec):
    """A per-round record with programs rendered (trees are not JSON)."""
    micro = rec["micro"]
    macro = rec["macro"]
    return {
        "round": rec["round"],
        "base_in": render(rec["base_in"]),
        "base_vector": list(rec["base_vector"]),
        "fat_champ": render(rec["fat_champ"]),
        "fat_vector": list(rec["fat_vector"]),
        "fat_size": rec["fat_vector"][0],
        "fat_bounty": rec["fat_eval"]["bounty"],
        "fat_gate": rec["fat_eval"]["gate_pass"],
        "micro_accuracy": micro["accuracy"],
        "micro_generation_mode": micro["generation"]["mode"],
        "lean_champ": render(rec["lean_champ"]),
        "lean_vector": list(rec["lean_vector"]),
        "lean_size": rec["lean_vector"][0],
        "lean_bounty": rec["lean_eval"]["bounty"],
        "lean_gate": rec["lean_eval"]["gate_pass"],
        "macro_accuracy": macro["accuracy"],
        "banked": {k: v["banked"] for k, v in rec["bank_snapshot"].items()},
    }


def run_seed(seed, rounds, clean, family, verbose=True):
    """One full cycle for one seed. Returns (records, summary)."""
    bloated, _clean = generate_challenge(clean, family, seed)
    predictor = CodePredictor()
    bank = SimplifyBank()
    rng = random.Random(seed)
    t0 = time.time()
    records = run_code_fat_lean_cycle(
        bloated, predictor, rng, rounds=rounds, label=f"s{seed}",
        bank=bank, family=family, program_id=f"{family}/{clean}/s{seed}")
    secs = round(time.time() - t0, 1)
    accs = []
    for rec in records:
        for a in (rec["micro"]["accuracy"], rec["macro"]["accuracy"]):
            if a is not None:
                accs.append(a)
    lean_gate = sum(1 for r in records if r["lean_eval"]["gate_pass"])
    lean_smaller = sum(1 for r in records
                       if r["lean_vector"][0] <= r["fat_vector"][0])
    summary = {
        "seed": seed,
        "clean": clean,
        "family": family,
        "rounds": rounds,
        "mean_accuracy": round(sum(accs) / len(accs), 3) if accs else None,
        "lean_gate_pass": f"{lean_gate}/{len(records)}",
        "lean_smaller_or_equal": f"{lean_smaller}/{len(records)}",
        "banked": {k: v["banked"] for k, v in
                   records[-1]["bank_snapshot"].items()},
        "bank_successes": {k: v["successes"] for k, v in
                           records[-1]["bank_snapshot"].items()},
        "secs": secs,
    }
    if verbose:
        print(f"seed {seed} ({clean}/{family}): "
              f"acc={summary['mean_accuracy']} "
              f"lean_gate={summary['lean_gate_pass']} "
              f"lean<=fat={summary['lean_smaller_or_equal']} "
              f"banked={summary['banked']} ({secs}s)", flush=True)
        for rec in records:
            s = _serialize_record(rec)
            print(f"  round {s['round']}: fat {s['fat_vector']} "
                  f"-> lean {s['lean_vector']} "
                  f"| micro_acc={s['micro_accuracy']} "
                  f"macro_acc={s['macro_accuracy']} "
                  f"mode={s['micro_generation_mode']}", flush=True)
    return records, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="code_abc_tournament_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    all_accs = []
    lean_gate_total = lean_gate_n = 0
    lean_smaller_total = lean_smaller_n = 0
    runs = []
    for seed in seeds:
        records, summary = run_seed(seed, args.rounds, args.clean,
                                    args.family)
        runs.append({"seed": seed, "summary": summary,
                     "records": [_serialize_record(r) for r in records]})
        for rec in records:
            for a in (rec["micro"]["accuracy"], rec["macro"]["accuracy"]):
                if a is not None:
                    all_accs.append(a)
            lean_gate_n += 1
            lean_gate_total += 1 if rec["lean_eval"]["gate_pass"] else 0
            lean_smaller_n += 1
            lean_smaller_total += 1 if (rec["lean_vector"][0]
                                        <= rec["fat_vector"][0]) else 0
    overall = {
        "mean_accuracy": round(sum(all_accs) / len(all_accs), 3)
                         if all_accs else None,
        "lean_gate_pass": f"{lean_gate_total}/{lean_gate_n}",
        "lean_smaller_or_equal": f"{lean_smaller_total}/{lean_smaller_n}",
    }
    print(f"SUMMARY: {overall}", flush=True)
    out = {"seeds": seeds, "rounds": args.rounds, "clean": args.clean,
           "family": args.family, "runs": runs, "summary": overall}
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
