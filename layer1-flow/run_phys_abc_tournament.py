#!/usr/bin/env python3
"""run_phys_abc_tournament: CLI runner for Engine P's micro/macro
tournaments (phys_abc_tournament.py).

Usage:
  PYTHONHASHSEED=0 python3 run_phys_abc_tournament.py [--rounds 4]
      [--seeds 11,22] [--out phys_abc_tournament_results.json]

Base sequence per seed: Engine P's gate-passing champion for that
seed (phys_base_for_seed — run_engine_p's final champion, verified
to pass the strict all-7 physics gate in-process). The cycle runs
micro (fatten) -> macro (lean) for `rounds` rounds; the lean
champion becomes the next base. Writes a JSON in the same shape as
code_abc_tournament_results.json (per-round fat/lean sizes, bounty,
accuracy, gate pass), plus the physics complexity vectors, the
phys_score / dim_ok / deriv-resolved numbers, and the bank
snapshot — and a saturation section reporting whether the gate and
phys_score discriminate (see phys_abc_tournament.py: gate-pass
implies phys_score exactly 1.0, so physics quality does not
discriminate among passers; size does).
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

from phys_abc_tournament import (PhysPredictor, phys_base_for_seed,
                                 run_phys_fat_lean_cycle)
from run_engine_p import DiversePhysBank, build_phys7


def _serialize_record(rec):
    """A per-round record with sequences as lists (tuples are not JSON)."""
    micro = rec["micro"]
    macro = rec["macro"]
    return {
        "round": rec["round"],
        "base_in": list(rec["base_in"]),
        "base_vector": list(rec["base_vector"]),
        "fat_champ": list(rec["fat_champ"]),
        "fat_vector": list(rec["fat_vector"]),
        "fat_size": rec["fat_vector"][0] + rec["fat_vector"][1],
        "fat_phys_score": rec["fat_eval"]["phys_score"],
        "fat_phys_bounty": rec["fat_eval"]["phys_bounty"],
        "fat_bounty": rec["fat_eval"]["bounty"],
        "fat_gate": rec["fat_eval"]["gate_pass"],
        "micro_accuracy": micro["accuracy"],
        "micro_generation_mode": micro["generation"]["mode"],
        "micro_eligible": micro["eligible"],
        "lean_champ": list(rec["lean_champ"]),
        "lean_vector": list(rec["lean_vector"]),
        "lean_size": rec["lean_vector"][0] + rec["lean_vector"][1],
        "lean_phys_score": rec["lean_eval"]["phys_score"],
        "lean_phys_bounty": rec["lean_eval"]["phys_bounty"],
        "lean_bounty": rec["lean_eval"]["bounty"],
        "lean_gate": rec["lean_eval"]["gate_pass"],
        "macro_accuracy": macro["accuracy"],
        "macro_eligible": macro["eligible"],
        "banked_this_round": rec["banked_this_round"],
        "banked": {k: v for k, v in rec["bank_snapshot"].items()},
    }


def run_seed(seed, rounds, probes, expected, verbose=True):
    """One full cycle for one seed. Returns (records, summary)."""
    base = phys_base_for_seed(seed, probes, expected)
    predictor = PhysPredictor(probes, expected)
    bank = DiversePhysBank(cap=8, prefix="PHYS")
    rng = random.Random(seed)
    t0 = time.time()
    records = run_phys_fat_lean_cycle(
        base, predictor, probes, expected, rng=rng, rounds=rounds,
        label=f"s{seed}", bank=bank, seed=seed)
    secs = round(time.time() - t0, 1)
    accs = []
    n_eval = n_gate = 0
    passer_sizes = set()
    passer_scores = set()
    for rec in records:
        for a in (rec["micro"]["accuracy"], rec["macro"]["accuracy"]):
            if a is not None:
                accs.append(a)
        for ev in rec["micro"]["evals"] + rec["macro"]["evals"]:
            n_eval += 1
            if ev["gate_pass"]:
                n_gate += 1
                passer_sizes.add(ev["size"])
                passer_scores.add(ev["phys_score"])
    lean_gate = sum(1 for r in records if r["lean_eval"]["gate_pass"])
    lean_smaller = sum(1 for r in records
                       if r["lean_vector"][0] + r["lean_vector"][1]
                       <= r["fat_vector"][0] + r["fat_vector"][1])
    summary = {
        "seed": seed,
        "base": list(base),
        "base_derivation": "run_engine_p final champion, gate-verified in-process",
        "rounds": rounds,
        "mean_accuracy": round(sum(accs) / len(accs), 3) if accs else None,
        "lean_gate_pass": f"{lean_gate}/{len(records)}",
        "lean_smaller_or_equal": f"{lean_smaller}/{len(records)}",
        "banked": {k: v for k, v in
                   records[-1]["bank_snapshot"].items()},
        "gate_pass_rate_all_evals": f"{n_gate}/{n_eval}",
        "distinct_passer_sizes": sorted(passer_sizes),
        "distinct_passer_phys_scores": sorted(passer_scores),
        "secs": secs,
    }
    if verbose:
        print(f"seed {seed}: base={list(base)} "
              f"acc={summary['mean_accuracy']} "
              f"lean_gate={summary['lean_gate_pass']} "
              f"lean<=fat={summary['lean_smaller_or_equal']} "
              f"gate={summary['gate_pass_rate_all_evals']} "
              f"passer_sizes={summary['distinct_passer_sizes']} "
              f"passer_scores={summary['distinct_passer_phys_scores']} "
              f"banked={list(summary['banked'])} ({secs}s)", flush=True)
        for rec in records:
            s = _serialize_record(rec)
            print(f"  round {s['round']}: fat {s['fat_vector']} "
                  f"size={s['fat_size']} phys={s['fat_phys_score']} "
                  f"-> lean {s['lean_vector']} size={s['lean_size']} "
                  f"phys={s['lean_phys_score']} "
                  f"| micro_acc={s['micro_accuracy']} "
                  f"macro_acc={s['macro_accuracy']} "
                  f"mode={s['micro_generation_mode']} "
                  f"banked={s['banked_this_round']}", flush=True)
    return records, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--out", default="phys_abc_tournament_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    probes, expected = build_phys7()
    all_accs = []
    lean_gate_total = lean_gate_n = 0
    lean_smaller_total = lean_smaller_n = 0
    gate_total = gate_n = 0
    passer_sizes_all = set()
    passer_scores_all = set()
    banked_all = {}
    runs = []
    for seed in seeds:
        records, summary = run_seed(seed, args.rounds, probes, expected)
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
                                        + rec["lean_vector"][1]
                                        <= rec["fat_vector"][0]
                                        + rec["fat_vector"][1]) else 0
            for ev in rec["micro"]["evals"] + rec["macro"]["evals"]:
                gate_n += 1
                if ev["gate_pass"]:
                    gate_total += 1
                    passer_sizes_all.add(ev["size"])
                    passer_scores_all.add(ev["phys_score"])
        banked_all.update(summary["banked"])
    overall = {
        "mean_accuracy": round(sum(all_accs) / len(all_accs), 3)
                         if all_accs else None,
        "lean_gate_pass": f"{lean_gate_total}/{lean_gate_n}",
        "lean_smaller_or_equal": f"{lean_smaller_total}/{lean_smaller_n}",
        "gate_pass_rate_all_evals": f"{gate_total}/{gate_n}",
        "distinct_passer_sizes": sorted(passer_sizes_all),
        "distinct_passer_phys_scores": sorted(passer_scores_all),
        "banked": banked_all,
        # Saturation verdict, in numbers: the gate discriminates
        # (gate pass rate < 100% among evaluated candidates) but
        # phys_score does NOT discriminate among passers (every
        # gate-passer has phys_score exactly 1.0 by construction).
        "saturation": {
            "gate_discriminates": gate_total < gate_n,
            "phys_score_discriminates_among_passers":
                len(passer_scores_all) > 1,
            "size_discriminates_among_passers":
                len(passer_sizes_all) > 1,
        },
    }
    print(f"SUMMARY: {overall}", flush=True)
    out = {"seeds": seeds, "rounds": args.rounds, "runs": runs,
           "summary": overall}
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
