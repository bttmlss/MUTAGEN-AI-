#!/usr/bin/env python3
"""run_abc_tournament_multi_net: run the ABC tournament fat-then-lean
cycle with TWO nets (one per marketplace) whose predictions combine
with a synergy bonus.

Adrian's directive (2026-11-10): bring back the multi-net strategy
as one net per marketplace, with the nets synergizing. Net_micro
controls the micro tournament (fat yardstick) through the micro
marketplace; Net_macro controls the macro tournament (lean/profit
yardstick) through the macro marketplace. Each net predicts on every
candidate in both tournaments; the winner is picked by the AVERAGED
prediction, plus a +0.10 synergy bonus when both nets agree on the
top candidate.

Usage:
  PYTHONHASHSEED=0 python3 run_abc_tournament_multi_net.py [--rounds 4] [--seeds 11] [--out abc_tournament_multi_net_results.json] [--base M0] [--compare abc_tournament_results.json]

Writes a JSON results file (same output shape as
abc_tournament_results.json plus synergy rate and per-net accuracy)
and a "comparison" section against the single-scorer results file.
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

from abc_tournament import TournamentPredictor
from abc_tournament_multi_net import run_multi_net_cycle
from abc_tournament_two_scorer import (MacroScorer, Scorer,
                                       compare_to_single_scorer)
from macro_bank import MacroBank
from marketplace import Marketplace
from mutation import SEED_M0, DONOR_D0
from net_policy import EditPolicy
from net_tokens import TokenBook
from run_design_b import build_probes

BASES = {"M0": SEED_M0}


def run_seed(seed, rounds, base_seq):
    """Run one seed of the fat-then-lean cycle with two fresh nets
    (one per marketplace). Net_micro uses seed; Net_macro uses
    seed+1000 (distinct weights)."""
    rng = random.Random(seed)
    probes = build_probes()
    policy_micro = EditPolicy(seed=seed)
    policy_macro = EditPolicy(seed=seed + 1000)
    book = TokenBook()
    bank = MacroBank(cap=8)
    predictor_micro = TournamentPredictor(policy_micro, probes, book=book, bank=bank)
    predictor_macro = TournamentPredictor(policy_macro, probes, book=book, bank=bank)
    # Two marketplaces: micro gets its own (new), macro owns its own.
    micro_scorer = Scorer(probes=probes, yardstick="fat", label="micro",
                          market=Marketplace())
    macro_scorer = MacroScorer(probes=probes, label="macro")
    t0 = time.time()
    records = run_multi_net_cycle(base_seq, predictor_micro, predictor_macro,
                                  micro_scorer, macro_scorer, DONOR_D0,
                                  rng, rounds=rounds, label=f"s{seed}")
    secs = round(time.time() - t0, 1)
    # Summarize: combined accuracy, per-net accuracy, synergy rate.
    accs = []
    accs_micro = []
    accs_macro = []
    agreements = []
    for rec in records:
        for t in (rec["micro"], rec["macro"]):
            if t is not None and t["accuracy"] is not None:
                accs.append(t["accuracy"])
                accs_micro.append(t["accuracy_micro"])
                accs_macro.append(t["accuracy_macro"])
                agreements.append(1.0 if t["agreement"] else 0.0)
    return {
        "seed": seed,
        "rounds": rounds,
        "secs": secs,
        "mean_accuracy": (sum(accs) / len(accs)) if accs else None,
        "mean_accuracy_micro": (sum(accs_micro) / len(accs_micro)) if accs_micro else None,
        "mean_accuracy_macro": (sum(accs_macro) / len(accs_macro)) if accs_macro else None,
        "synergy_rate": (sum(agreements) / len(agreements)) if agreements else None,
        "n_tournaments": len(accs),
        "records": [
            {
                "round": rec["round"],
                "base_in": list(rec["base_in"]),
                "fat_champ": list(rec["fat_champ"]),
                "fat_size": rec["fat_eval"]["size"],
                "fat_gate": rec["fat_eval"]["gate_pass"],
                "fat_bounty": rec["fat_eval"]["total_bounty_6"],
                "fat_profit": rec["fat_eval"].get("profit"),
                "micro_accuracy": rec["micro"]["accuracy"],
                "micro_accuracy_micro": rec["micro"]["accuracy_micro"],
                "micro_accuracy_macro": rec["micro"]["accuracy_macro"],
                "micro_agreement": rec["micro"]["agreement"],
                "micro_synergy_bonus": rec["micro"]["synergy_bonus_applied"],
                "lean_champ": list(rec["lean_champ"]),
                "lean_size": rec["lean_eval"]["size"],
                "lean_gate": rec["lean_eval"]["gate_pass"],
                "lean_bounty": rec["lean_eval"]["total_bounty_6"],
                "lean_profit": rec["lean_profit"],
                "lean_avg_cost": rec["lean_avg_cost"],
                "macro_accuracy": rec["macro"]["accuracy"] if rec["macro"] else None,
                "macro_accuracy_micro": rec["macro"]["accuracy_micro"] if rec["macro"] else None,
                "macro_accuracy_macro": rec["macro"]["accuracy_macro"] if rec["macro"] else None,
                "macro_agreement": rec["macro"]["agreement"] if rec["macro"] else None,
                "macro_synergy_bonus": rec["macro"]["synergy_bonus_applied"] if rec["macro"] else None,
            }
            for rec in records
        ],
    }


def main():
    ap = argparse.ArgumentParser(description="ABC tournament multi-net fat-then-lean cycle")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11", help="comma-separated seeds")
    ap.add_argument("--out", default="abc_tournament_multi_net_results.json")
    ap.add_argument("--base", default="M0", choices=list(BASES))
    ap.add_argument("--compare", default="abc_tournament_results.json",
                    help="single-scorer results JSON to compare against")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    base_seq = BASES[args.base]
    all_results = {"base": args.base, "base_seq": list(base_seq),
                   "rounds": args.rounds, "seeds": seeds, "runs": []}
    for seed in seeds:
        res = run_seed(seed, args.rounds, base_seq)
        all_results["runs"].append(res)
        print(f"=== seed {seed} ({res['secs']}s, mean prediction accuracy "
              f"{res['mean_accuracy']}, synergy rate {res['synergy_rate']}) ===")
        for rec in res["records"]:
            print(f"  round {rec['round']}: fat {rec['fat_champ']} size={rec['fat_size']} "
                  f"gate={rec['fat_gate']} bounty={rec['fat_bounty']} acc={rec['micro_accuracy']} "
                  f"(micro-net {rec['micro_accuracy_micro']}/macro-net {rec['micro_accuracy_macro']}, "
                  f"agree={rec['micro_agreement']}) | "
                  f"lean {rec['lean_champ']} size={rec['lean_size']} "
                  f"gate={rec['lean_gate']} bounty={rec['lean_bounty']} "
                  f"profit={rec['lean_profit']} acc={rec['macro_accuracy']} "
                  f"(micro-net {rec['macro_accuracy_micro']}/macro-net {rec['macro_accuracy_macro']}, "
                  f"agree={rec['macro_agreement']})")
    # Overall summary.
    accs = [r["mean_accuracy"] for r in all_results["runs"] if r["mean_accuracy"] is not None]
    accs_micro = [r["mean_accuracy_micro"] for r in all_results["runs"] if r["mean_accuracy_micro"] is not None]
    accs_macro = [r["mean_accuracy_macro"] for r in all_results["runs"] if r["mean_accuracy_macro"] is not None]
    syns = [r["synergy_rate"] for r in all_results["runs"] if r["synergy_rate"] is not None]
    lean_pass = sum(1 for r in all_results["runs"] for rec in r["records"] if rec["lean_gate"])
    lean_total = sum(len(r["records"]) for r in all_results["runs"])
    lean_smaller = sum(1 for r in all_results["runs"] for rec in r["records"]
                       if rec["lean_size"] <= rec["fat_size"])
    all_results["summary"] = {
        "mean_accuracy": (sum(accs) / len(accs)) if accs else None,
        "mean_accuracy_micro": (sum(accs_micro) / len(accs_micro)) if accs_micro else None,
        "mean_accuracy_macro": (sum(accs_macro) / len(accs_macro)) if accs_macro else None,
        "synergy_rate": (sum(syns) / len(syns)) if syns else None,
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
