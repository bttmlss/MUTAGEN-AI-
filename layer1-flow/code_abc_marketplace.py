#!/usr/bin/env python3
"""code_abc_marketplace: Engine G's micro/macro tournaments with the
CODE marketplace pricing the lean (macro) tournament.

HOW THE REWIRING WORKS (code_abc_tournament.py is NOT modified):
- CodeMarketplaceABCTournament subclasses CodeABCTournament and
  overrides run() ONLY for yardstick "lean". For "fat" it delegates
  to the parent unchanged: the predictor still picks the biggest
  program, and the market is NOT touched — micro candidates are
  bloats, not code marketplace moves, so fat evaluation never moves
  the market.
- For "lean" it first calls super().run(), which does exactly what
  it always did — the predictor predicts (pred_lean recorded for
  reporting), all three candidates are evaluated (gate, complexity
  vector, code bounty), and the Pareto/lowest-N measured-best is
  computed. Then the marketplace takes over selection:
    1. Each candidate's producing move is attributed with
       move_sequence_for(fat_prog, cand): [move] for a real
       simplification, [] for the unchanged pad.
    2. In candidate order, each sequence is RECORDED into the
       market (usage +1 per move — record-then-price, mirroring
       run_marketplace.evaluate_mp), and its profit is computed
       from the post-record prices: profit = bounty - avg_cost.
       Recording covers every evaluated lean candidate, gate-pass
       or not — the same as math, where evaluate_mp records every
       evaluated variant. (In practice code_macro_candidates only
       yields gate-passers plus the pad, so the distinction is
       moot in the real cycle and live only in constructed tests.)
    3. The winner is the eligible candidate with the HIGHEST
       profit; ties -> smaller size (node count N), then fewer
       moves (lean_rank_key). The predictor's pick does NOT select
       the winner any more — it is kept as predictor_winner_idx /
       predictor_accuracy for comparison.
- ACCURACY, REDEFINED FOR LEAN (documented change): accuracy is now
  1.0 iff the PROFIT winner is also the Pareto/lowest-N
  measured-best, else 0.0 — i.e. whether profit ranking agrees with
  the Pareto rule the old tournament used. It is directly comparable
  in shape to the Pareto run's macro_accuracy (same measured-best,
  same 1.0/0.0) but measures a different selector (profit, not the
  predictor). The old predictor-vs-measured-best figure is kept as
  predictor_accuracy, so both selectors are visible side by side.
- The cycle, run_code_fat_lean_marketplace_cycle, is a copy of
  run_code_fat_lean_cycle (the same copy pattern
  cross_domain_pricefeat.py documents for its cycle) with the
  tournament swapped for CodeMarketplaceABCTournament and one
  CodeMarketplace per seed-run: micro, macro candidate generation,
  bank recording, held-out verification and banking are identical,
  so the bank results are directly comparable to the Pareto run.
  Per-round records add lean_profit / lean_avg_cost / lean_move /
  lean_move_seq (the winning candidate's) and a market snapshot.
  The market is created fresh per run_seed call and does not persist
  across seeds — same as math (one Marketplace per run).

WHAT MOVES THE MARKET vs WHAT DOES NOT:
- MOVES IT: lean-tournament evaluation — each evaluated lean
  candidate's producing move is recorded (step 2 above).
- DOES NOT MOVE IT: fat (micro) evaluation; price/usage feature
  reads (price_usage_features / features_for_candidate — pure
  reads); the fat-champ / lean-champ re-evaluations
  (evaluate_code_candidate calls in the cycle, which do not
  record); bank recording and held-out verification.
- The pad (unchanged fat program): empty sequence, no recording,
  avg_cost 0.0, profit = bounty = 1.0 — so whenever the pad is
  among the lean candidates it wins on profit (see
  code_marketplace.py). The cycle records lean_move=None for a pad
  win so it is visible in the results.

Usage:
  PYTHONHASHSEED=0 python3 code_abc_marketplace.py
      [--rounds 4] [--seeds 11,22] [--clean C1] [--family mixed]
      [--out code_abc_marketplace_results.json]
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
from code_abc_tournament import (
    CodeABCTournament, CodePredictor, _move_that_produced,
    code_macro_candidates, code_micro_candidates_guarded,
    evaluate_code_candidate)
from code_bloat import generate_challenge
from code_complexity import complexity_vector, dominates
from code_marketplace import (
    CodeMarketplace, features_for_candidate, move_sequence_for)
from code_simplify_bank import SimplifyBank
from code_simplify_moves import move_results
from code_simplify_eval import verify_candidate as _verify


def lean_rank_key(profit, size, n_moves):
    """Lean ranking key: HIGHEST profit first; ties -> smaller size
    (node count N), then fewer moves. Same tie-break as the math
    lean tournament (brief: smaller size, then fewer moves)."""
    return (-profit, size, n_moves)


class CodeMarketplaceABCTournament(CodeABCTournament):
    """CodeABCTournament with the lean tournament ranked by HIGHEST
    PROFIT via a CodeMarketplace. The fat tournament is the parent's,
    unchanged (predictor picks biggest; market untouched)."""

    def __init__(self, predictor, market=None):
        super().__init__(predictor)
        self.market = market if market is not None else CodeMarketplace()

    def run(self, base_prog, candidates, yardstick, label=""):
        if yardstick == "fat":
            # Parent's fat tournament, unchanged; market untouched.
            return super().run(base_prog, candidates, yardstick,
                               label=label)
        assert yardstick == "lean"
        # 1. Parent's machinery: predictions, evals (gate, vector,
        #    bounty), eligibility, Pareto/lowest-N measured-best.
        res = super().run(base_prog, candidates, yardstick, label=label)
        evals = res["evals"]
        # The predictor's pick, kept for comparison (it no longer
        # selects the winner).
        res["predictor_winner_idx"] = res["winner_idx"]
        res["predictor_accuracy"] = res["accuracy"]
        # 2. Attribute moves and record-then-price, in candidate
        #    order (mirrors run_marketplace.evaluate_mp).
        seqs = [move_sequence_for(base_prog, c) for c in candidates]
        profits, avg_costs = [], []
        for i, e in enumerate(evals):
            self.market.record(seqs[i])
            avg_costs.append(self.market.avg_cost(seqs[i]))
            profits.append(self.market.profit(e["bounty"], seqs[i]))
        res["move_seqs"] = seqs
        res["avg_costs"] = avg_costs
        res["profits"] = profits
        # 3. Winner: highest profit among the eligible; ties ->
        #    smaller size, then fewer moves. Accuracy: profit winner
        #    vs the parent's Pareto/lowest-N measured-best.
        winner_idx = None
        if res["eligible"]:
            winner_idx = min(
                res["eligible"],
                key=lambda i: lean_rank_key(profits[i],
                                            evals[i]["size"],
                                            len(seqs[i])))
        res["winner_idx"] = winner_idx
        res["winner_prog"] = (candidates[winner_idx]
                              if winner_idx is not None else None)
        res["winner_move"] = (seqs[winner_idx][0] if winner_idx is not None
                              and seqs[winner_idx] else None)
        if res["eligible"]:
            res["accuracy"] = (1.0 if winner_idx == res["measured_best_idx"]
                               else 0.0)
        else:
            res["accuracy"] = None
        res["market_snapshot"] = self.market.snapshot()
        return res


# ---------------------------------------------------------------- cycle
# A copy of code_abc_tournament.run_code_fat_lean_cycle with the
# tournament swapped for CodeMarketplaceABCTournament (one market per
# cycle run) and lean profit fields added. Micro / macro candidate
# generation, bank recording, held-out verification, banking and the
# train no-op are identical, so the bank is directly comparable.


def run_code_fat_lean_marketplace_cycle(
        base_prog, predictor, rng, rounds=4, label="cycle", bank=None,
        family="mixed", program_id="cycle", held_out_prog=None,
        held_out_id=None, market=None):
    """One fat-then-lean cycle for code with the marketplace pricing
    the lean tournament. Same shape as run_code_fat_lean_cycle, plus
    per-round lean_profit / lean_avg_cost / lean_move /
    lean_move_seq / market_snapshot. Returns (records, market)."""
    base = base_prog
    if market is None:
        market = CodeMarketplace()
    tournament = CodeMarketplaceABCTournament(predictor, market=market)
    if bank is None:
        bank = SimplifyBank()
    if held_out_prog is None:
        from code_bloat import generate_challenge as _gen
        held_out_prog, _ = _gen("C1", "heldout_unused", 999)
        held_out_id = held_out_id or "heldout_unused/C1/s999"
    records = []
    for rno in range(1, rounds + 1):
        # MICRO: fatten (guarded). Parent logic; market untouched.
        micros, micro_gen = code_micro_candidates_guarded(base, rng, k=3)
        if len(micros) < 3:
            raise RuntimeError(f"round {rno}: only {len(micros)} micro candidates")
        micro = tournament.run(base, micros, "fat", label=f"{label}-r{rno}-micro")
        micro["generation"] = micro_gen
        fat_champ = micro["winner_prog"] if micro["winner_prog"] is not None else base
        fat_eval = evaluate_code_candidate(fat_champ, base, label=f"{label}-r{rno}-fat")
        # MACRO: lean the fattest program, ranked by profit.
        macros = code_macro_candidates(fat_champ, k=3, bank=bank)
        macro = tournament.run(fat_champ, macros, "lean", label=f"{label}-r{rno}-macro")
        lean_champ = macro["winner_prog"] if macro["winner_prog"] is not None else fat_champ
        lean_eval = evaluate_code_candidate(lean_champ, fat_champ,
                                            label=f"{label}-r{rno}-lean")
        # Bank recording: identical to run_code_fat_lean_cycle.
        for cand, ev in zip(macros, macro["evals"]):
            move = _move_that_produced(fat_champ, cand)
            if move is None:
                continue
            if move not in ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                            "IDENTITY_REDUCE", "BRANCH_FOLD"):
                continue
            beh_ok = ev["gate_pass"]
            bank.record_application(move, complexity_vector(fat_champ),
                                    ev["vector"], beh_ok, beh_ok,
                                    family, f"{program_id}-r{rno}")
        # Held-out verification: identical to run_code_fat_lean_cycle.
        held_vec = complexity_vector(held_out_prog)
        for move in ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                     "IDENTITY_REDUCE", "BRANCH_FOLD"):
            try:
                outs = move_results(held_out_prog, move)
            except Exception:
                continue
            if not outs:
                continue
            ok_all = True
            for cand in outs:
                ok, _ = _verify(held_out_prog, cand)
                if not ok or not dominates(complexity_vector(cand),
                                          held_vec):
                    ok_all = False
                    break
            bank.record_held_out(move, held_out_id, ok_all)
        for move in ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                     "IDENTITY_REDUCE", "BRANCH_FOLD"):
            bank.bank(move)
        if hasattr(predictor, "train"):
            predictor.train([], round_actual=None)
        w = macro["winner_idx"]
        records.append({
            "round": rno,
            "base_in": base,
            "base_vector": complexity_vector(base),
            "micro": micro,
            "fat_champ": fat_champ,
            "fat_vector": complexity_vector(fat_champ),
            "fat_eval": fat_eval,
            "macro": macro,
            "lean_champ": lean_champ,
            "lean_vector": complexity_vector(lean_champ),
            "lean_eval": lean_eval,
            "lean_profit": macro["profits"][w] if w is not None else None,
            "lean_avg_cost": macro["avg_costs"][w] if w is not None else None,
            "lean_move": macro["winner_move"],
            "lean_move_seq": macro["move_seqs"][w] if w is not None else None,
            "lean_price_features": (
                features_for_candidate(fat_champ, lean_champ, market,
                                       bank=bank)
                if w is not None else None),
            "market_snapshot": dict(macro["market_snapshot"]),
            "bank_snapshot": bank.snapshot(),
        })
        base = lean_champ
    return records, market


# ---------------------------------------------------------------- runner
# Mirrors run_code_abc_tournament.py (same seeds/rounds/clean/family,
# same summary shape) plus marketplace fields.


def _serialize_record(rec):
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
        "macro_predictor_accuracy": macro.get("predictor_accuracy"),
        "lean_profit": rec["lean_profit"],
        "lean_avg_cost": rec["lean_avg_cost"],
        "lean_move": rec["lean_move"],
        "lean_move_seq": rec["lean_move_seq"],
        "lean_price_features": rec["lean_price_features"],
        "market_snapshot": rec["market_snapshot"],
        "banked": {k: v["banked"] for k, v in rec["bank_snapshot"].items()},
    }


def run_seed(seed, rounds, clean, family, verbose=True):
    """One full marketplace cycle for one seed. Returns (records, summary)."""
    bloated, _clean = generate_challenge(clean, family, seed)
    predictor = CodePredictor()
    bank = SimplifyBank()
    market = CodeMarketplace()
    rng = random.Random(seed)
    t0 = time.time()
    records, _ = run_code_fat_lean_marketplace_cycle(
        bloated, predictor, rng, rounds=rounds, label=f"s{seed}",
        bank=bank, family=family, program_id=f"{family}/{clean}/s{seed}",
        market=market)
    secs = round(time.time() - t0, 1)
    accs = []
    for rec in records:
        for a in (rec["micro"]["accuracy"], rec["macro"]["accuracy"]):
            if a is not None:
                accs.append(a)
    lean_gate = sum(1 for r in records if r["lean_eval"]["gate_pass"])
    lean_smaller = sum(1 for r in records
                       if r["lean_vector"][0] <= r["fat_vector"][0])
    lean_profits = [r["lean_profit"] for r in records
                    if r["lean_profit"] is not None]
    summary = {
        "seed": seed,
        "clean": clean,
        "family": family,
        "rounds": rounds,
        "mean_accuracy": round(sum(accs) / len(accs), 3) if accs else None,
        "lean_gate_pass": f"{lean_gate}/{len(records)}",
        "lean_smaller_or_equal": f"{lean_smaller}/{len(records)}",
        "mean_lean_profit": (round(sum(lean_profits) / len(lean_profits), 3)
                             if lean_profits else None),
        "banked": {k: v["banked"] for k, v in
                   records[-1]["bank_snapshot"].items()},
        "bank_successes": {k: v["successes"] for k, v in
                           records[-1]["bank_snapshot"].items()},
        "final_prices": market.snapshot(),
        "secs": secs,
    }
    if verbose:
        print(f"seed {seed} ({clean}/{family}): "
              f"acc={summary['mean_accuracy']} "
              f"lean_gate={summary['lean_gate_pass']} "
              f"lean<=fat={summary['lean_smaller_or_equal']} "
              f"mean_lean_profit={summary['mean_lean_profit']} "
              f"banked={summary['banked']} ({secs}s)", flush=True)
        for rec in records:
            s = _serialize_record(rec)
            print(f"  round {s['round']}: fat {s['fat_vector']} "
                  f"-> lean {s['lean_vector']} "
                  f"| micro_acc={s['micro_accuracy']} "
                  f"macro_acc={s['macro_accuracy']} "
                  f"pred_acc={s['macro_predictor_accuracy']} "
                  f"lean_profit={s['lean_profit']} "
                  f"lean_move={s['lean_move']} "
                  f"mode={s['micro_generation_mode']}", flush=True)
    return records, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="code_abc_marketplace_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    all_accs = []
    lean_gate_total = lean_gate_n = 0
    lean_smaller_total = lean_smaller_n = 0
    lean_profits = []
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
            if rec["lean_profit"] is not None:
                lean_profits.append(rec["lean_profit"])
    overall = {
        "mean_accuracy": round(sum(all_accs) / len(all_accs), 3)
                         if all_accs else None,
        "lean_gate_pass": f"{lean_gate_total}/{lean_gate_n}",
        "lean_smaller_or_equal": f"{lean_smaller_total}/{lean_smaller_n}",
        "mean_lean_profit": (round(sum(lean_profits) / len(lean_profits), 3)
                             if lean_profits else None),
    }
    print(f"SUMMARY: {overall}", flush=True)
    out = {"method": {
        "rule": "lean (macro) ranked by HIGHEST profit = code bounty - "
                "avg_cost via CodeMarketplace; ties -> smaller size (N), "
                "then fewer moves. Fat (micro) unchanged: predictor "
                "picks biggest, market untouched.",
        "prices": "base 1.0, step 0.2 per use; record-then-price in "
                  "candidate order; feature reads never record.",
        "accuracy": "lean accuracy = profit winner == Pareto/lowest-N "
                    "measured-best (predictor_accuracy kept separately).",
        "bank": "identical recording/held-out/banking to the Pareto "
                "cycle, so bank results are directly comparable.",
    }, "seeds": seeds, "rounds": args.rounds, "clean": args.clean,
        "family": args.family, "runs": runs, "summary": overall}
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
