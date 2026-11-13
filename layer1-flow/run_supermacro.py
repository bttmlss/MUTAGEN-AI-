#!/usr/bin/env python3
"""Runner for layer 3 (supermacro) — the tournament over entire
MODELS (Adrian's design, 2026-11-10).

Each layer-3 round: spawn N variants of the base model (Mutagen
mutates their brains — the base policy picks a move, and that move's
identity seeds a Gaussian perturbation of the weights), score each
variant's PRODUCTS (its strip sequence scores: math gate-pass/win
from the net-picks-the-move cycle, code gate-pass/win from the
code-side net-move cycle), plot them on the multidimensional graph
(one axis per engine, darkest = best), and apply THE GATE: the
variant with the best strip scores wins and becomes the next base.

Usage:
  PYTHONHASHSEED=0 python3 run_supermacro.py [--rounds 2] [--variants 4]
      [--seeds 11,22] [--math-rounds 4] [--code-rounds 4]
      [--base-seed 0] [--out supermacro_results.json]
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from net_picks_move import MovePickerPolicy
from supermacro import run_supermacro_cycle


def load_zero_shot_baseline():
    """The cross-domain zero-shot scores from the existing results,
    for comparison (V1 does not compute zero-shot per variant — the
    variant's brain is trained on both engines during scoring, so a
    clean zero-shot split is not well-defined). Returns
    {math_trained_on_code, code_trained_on_math} or Nones."""
    path = os.path.join(HERE, "cross_domain_net_results.json")
    try:
        with open(path) as f:
            r = json.load(f)
        return {
            "math_trained_on_code": r["math_only"]["zero_shot"]["code"].get("accuracy"),
            "code_trained_on_math": r["code_only"]["zero_shot"]["math"].get("accuracy"),
        }
    except Exception as e:
        return {"math_trained_on_code": None,
                "code_trained_on_math": None, "error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--seeds", default="11,22", help="comma-separated seeds")
    ap.add_argument("--math-rounds", type=int, default=4)
    ap.add_argument("--code-rounds", type=int, default=4)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--out", default="supermacro_results.json")
    args = ap.parse_args()

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip() != "")
    base = MovePickerPolicy(seed=args.base_seed)
    t0 = time.time()
    rounds = run_supermacro_cycle(
        base, rounds=args.rounds, variants=args.variants, seed=args.base_seed,
        seeds=seeds, math_rounds=args.math_rounds, code_rounds=args.code_rounds)
    secs = round(time.time() - t0, 1)

    out_rounds = []
    for rec in rounds:
        print(f"round {rec['round']}: base mean {rec['base_scores']['mean']} | "
              f"winner {rec['winner_move']} mean {rec['winner_mean']} "
              f"margin {rec['margin']}")
        for v in rec["variants"]:
            print(f"    {v['move']:>14} mean {v['mean']:.4f} "
                  f"math {v['scores']['math_axis']:.3f} "
                  f"code {v['scores']['code_axis']:.3f} {v['gray_hex']}")
        clean = {k: v for k, v in rec.items() if k != "winner_policy"}
        out_rounds.append(clean)

    winner_means = [r["winner_mean"] for r in out_rounds]
    base_means = [r["base_scores"]["mean"] for r in out_rounds]
    summary = {
        "rounds": args.rounds,
        "variants": args.variants,
        "seeds": list(seeds),
        "math_rounds": args.math_rounds,
        "code_rounds": args.code_rounds,
        "base_seed": args.base_seed,
        "winner_means": winner_means,
        "base_means": base_means,
        "winner_improves_across_rounds": (
            winner_means[-1] > winner_means[0] if len(winner_means) > 1 else None),
        "winner_beats_base_round1": (
            winner_means[0] > base_means[0] if winner_means else None),
        "winner_beats_base_round2": (
            winner_means[1] > base_means[1] if len(winner_means) > 1 else None),
        "secs": secs,
    }
    print("SUMMARY:", json.dumps(summary))
    results = {
        "rounds": args.rounds,
        "variants": args.variants,
        "seeds": list(seeds),
        "math_rounds": args.math_rounds,
        "code_rounds": args.code_rounds,
        "base_seed": args.base_seed,
        "zero_shot_baseline": load_zero_shot_baseline(),
        "summary": summary,
        "round_records": out_rounds,
    }
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
