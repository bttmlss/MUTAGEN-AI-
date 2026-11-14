#!/usr/bin/env python3
"""run_abc_tournament_two_scorer: run the two-scorer ABC tournament
fat-then-lean cycle.

Same architecture as run_abc_tournament.py — one net controls two ABC
tournaments in layer 1 (micro = fat yardstick, macro = lean yardstick)
— but each tournament has its OWN independent scorer instance
(MicroScorer / MacroScorer) instead of one shared evaluation call.

Usage:
  PYTHONHASHSEED=0 python3 run_abc_tournament_two_scorer.py [--rounds 4] [--seeds 11] [--out abc_tournament_two_scorer_results.json] [--base M0] [--compare abc_tournament_results.json]

Writes a JSON results file in the same shape as
abc_tournament_results.json (so the two runs are directly comparable),
plus a "comparison" section against the single-scorer results file.
Prints a per-round summary. Does not modify any existing file.
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from abc_tournament_two_scorer import (MacroScorer, MicroScorer,
                                       compare_to_single_scorer,
                                       run_two_scorer_cycle)
from abc_tournament import TournamentPredictor
from macro_bank import MacroBank
from mutation import SEED_M0, DONOR_D0
from net_policy import EditPolicy
from net_tokens import TokenBook
from run_design_b import build_probes

BASES = {"M0": SEED_M0}


def run_seed(seed, rounds, base_seq):
    """Run one seed of the two-scorer fat-then-lean cycle with a fresh
    net and two fresh, independent scorers."""
    rng = random.Random(seed)
    probes = build_probes()
    policy = EditPolicy(seed=seed)
    book = TokenBook()
    bank = MacroBank(cap=8)
    predictor = TournamentPredictor(policy, probes, book=book, bank=bank)
    micro_scorer = MicroScorer(probes=probes)
    macro_scorer = MacroScorer(probes=probes)
    t0 = time.time()
    records = run_two_scorer_cycle(base_seq, predictor, micro_scorer,
                                   macro_scorer, DONOR_D0, rng,
                                   rounds=rounds, label=f"s{seed}")
    secs = round(time.time() - t0, 1)
    accs = []
    for rec in records:
        for t in (rec["micro"], rec["macro"]):
            if t is not None and t["accuracy"] is not None:
                accs.append(t["accuracy"])
    return {
        "seed": seed,
        "rounds": rounds,
        "secs": secs,
        "mean_accuracy": (sum(accs) / len(accs)) if accs else None,
        "n_tournaments": len(accs),
        "micro_evals": micro_scorer.eval_count,
        "macro_evals": macro_scorer.eval_count,
        "records": [
            {
                "round": rec["round"],
                "base_in": list(rec["base_in"]),
                "fat_champ": list(rec["fat_champ"]),
                "fat_size": rec["fat_eval"]["size"],
                "fat_gate": rec["fat_eval"]["gate_pass"],
                "fat_bounty": rec["fat_eval"]["total_bounty_6"],
                "micro_accuracy": rec["micro"]["accuracy"],
                "lean_champ": list(rec["lean_champ"]),
                "lean_size": rec["lean_eval"]["size"],
                "lean_gate": rec["lean_eval"]["gate_pass"],
                "lean_bounty": rec["lean_eval"]["total_bounty_6"],
                "lean_profit": rec["lean_profit"],
                "lean_avg_cost": rec["lean_avg_cost"],
                "macro_accuracy": rec["macro"]["accuracy"] if rec["macro"] else None,
            }
            for rec in records
        ],
    }


def main():
    ap = argparse.ArgumentParser(description="Two-scorer ABC tournament fat-then-lean cycle")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11", help="comma-separated seeds")
    ap.add_argument("--out", default="abc_tournament_two_scorer_results.json")
    ap.add_argument("--base", default="M0", choices=list(BASES))
    ap.add_argument("--compare", default="abc_tournament_results.json",
                    help="single-scorer results JSON to compare against")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    base_seq = BASES[args.base]
    all_results = {"base": args.base, "base_seq": list(base_seq),
                   "rounds": args.rounds, "seeds": seeds,
                   "scorers": "two (micro + macro, independent instances)",
                   "runs": []}
    for seed in seeds:
        res = run_seed(seed, args.rounds, base_seq)
        all_results["runs"].append(res)
        print(f"=== seed {seed} ({res['secs']}s, mean prediction accuracy "
              f"{res['mean_accuracy']}, micro_evals={res['micro_evals']}, "
              f"macro_evals={res['macro_evals']}) ===")
        for rec in res["records"]:
            print(f"  round {rec['round']}: fat {rec['fat_champ']} size={rec['fat_size']} "
                  f"gate={rec['fat_gate']} bounty={rec['fat_bounty']} acc={rec['micro_accuracy']} | "
                  f"lean {rec['lean_champ']} size={rec['lean_size']} "
                  f"gate={rec['lean_gate']} bounty={rec['lean_bounty']} "
                  f"profit={rec['lean_profit']} acc={rec['macro_accuracy']}")
    accs = [r["mean_accuracy"] for r in all_results["runs"] if r["mean_accuracy"] is not None]
    lean_pass = sum(1 for r in all_results["runs"] for rec in r["records"] if rec["lean_gate"])
    lean_total = sum(len(r["records"]) for r in all_results["runs"])
    lean_smaller = sum(1 for r in all_results["runs"] for rec in r["records"]
                       if rec["lean_size"] <= rec["fat_size"])
    all_results["summary"] = {
        "mean_accuracy": (sum(accs) / len(accs)) if accs else None,
        "lean_gate_pass": f"{lean_pass}/{lean_total}",
        "lean_smaller_or_equal": f"{lean_smaller}/{lean_total}",
    }
    print("SUMMARY:", json.dumps(all_results["summary"]))
    all_results["comparison"] = compare_to_single_scorer(
        all_results["runs"], args.compare)
    print("COMPARISON vs single-scorer:", json.dumps(all_results["comparison"].get("summary", all_results["comparison"])))
    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
