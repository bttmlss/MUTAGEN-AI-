#!/usr/bin/env python3
"""calc_abc_marketplace: Engine E's calculus ABC tournaments with the
calculus marketplace (Adrian's go, 2026-11-11: each engine gets its
own marketplace; only math had one). This file REWIRES the calculus
tournaments WITHOUT modifying calc_abc_tournament.py — everything is
reused from it via import (or subclassed), and no line of it changes.

HOW THE REWIRING WORKS
----------------------
CalcMarketplaceABCTournament subclasses CalcABCTournament and
overrides run() ONLY for the lean yardstick:

  - yardstick "fat" (micro): delegates to super().run() UNCHANGED.
    Biggest wins, no marketplace, no market movement.
  - yardstick "lean" (macro): replays the base run() flow step for
    step — predictor predicts BEFORE evaluation, all three candidates
    are evaluated with evaluate_calc_candidate, eligibility is
    gate-passers only, the winner is the eligible candidate with the
    best PREDICTED lean (the net still controls the tournament, as
    in math's ABCTournament) — with ONE change, the marketplace
    pricing, copied from math's ABCTournament.run (abc_tournament.py,
    Engine A hook-up): each lean candidate is RECORDED into the live
    CalcMarketplace in order (market.record), then its avg_cost and
    profit are computed (profit = bounty - avg_cost, bounty the
    calculus bounty from calc_bounty). The MEASURED-best is then the
    HIGHEST profit; ties -> smaller size (final node count N), then
    fewer moves (len(seq)), then lowest index — the same tie-break
    as math (abc_tournament.py: max by (profit, -size, -len(seq),
    -i)). Accuracy is 1.0 when the net's winner is also the
    profit-best, else 0.0.

One live CalcMarketplace per cycle: run_calc_marketplace_cycle
creates it and passes it to the tournament, so lean prices move as
lean candidates are evaluated across rounds (exactly as math's
run_fat_lean_cycle does with its Marketplace).

WHAT MOVES THE MARKET (and what does not) — the record rule:
  - MOVES IT: lean (macro) tournament evaluation. Each of the 3
    lean candidates is recorded once, in candidate order, before
    its avg_cost/profit are read (record-then-price, Engine A
    pattern). A candidate's own usage counts toward its own price.
  - DOES NOT MOVE IT: micro (fat) tournament evaluation (no market
    involved); the extra fat/lean champion re-evaluations in the
    cycle (evaluate_calc_candidate calls outside the tournament,
    measurement only); and price-feature reads
    (calc_marketplace.calc_price_features — pure reads, no record).

THE GATE — reused whole, NOT weakened: eligibility comes from
evaluate_calc_candidate -> calc_gate_from_eval, imported from
calc_abc_tournament.py. The deriv check runs FIRST: a candidate
that passes every CALC probe but leaves a Deriv unresolved FAILS
the gate (the Engine E gaming catch — a loop once passed 7/7 with
calc_score 0.0 by working around the Derivs). The marketplace
tournament never sees a gate-passer the base tournament would
reject, because it uses the base tournament's own gate function.

THE CYCLE — run_calc_marketplace_cycle mirrors
run_calc_fat_lean_cycle (same guarded micro candidates, same macro
candidates, same bank mining: alive variants' fired prefixes,
length >= 3, minted at min_fire 0.5; same bank install/uninstall
lifecycle) with the tournament swapped for the marketplace one.
No minimalist/maximalist/random nets: the predictor is the same
CalcPredictor (fixed heuristic) the base cycle uses.

CLI: python3 calc_abc_marketplace.py [--rounds 4] [--seeds 11,22]
    [--out calc_abc_marketplace_results.json]
Writes the same per-round shape as calc_abc_tournament_results.json
plus lean_profit / lean_avg_cost and the market snapshot.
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

from calc_abc_tournament import (
    BANK_MIN_FIRE,
    CHAMP22,
    CalcABCTournament,
    CalcPredictor,
    calc_bounty,
    calc_complexity_vector,
    calc_macro_candidates,
    calc_micro_candidates_guarded,
    evaluate_calc_candidate,
)
from calc_marketplace import CalcMarketplace
from macro_bank import mint
from moves import expand_sequence
from run_engine_e import DiverseCalcBank, build_calc7


def calc_lean_rank_key(profit, size, n_moves, idx):
    """Lean ranking key for max(): highest profit wins; ties ->
    smaller size, then fewer moves, then lowest index. The same
    tie-break as math's lean tournament (abc_tournament.py)."""
    return (profit, -size, -n_moves, -idx)


class CalcMarketplaceABCTournament(CalcABCTournament):
    """CalcABCTournament with the calculus marketplace on the lean
    yardstick. The micro (fat) tournament is inherited unchanged."""

    def __init__(self, predictor, market=None):
        super().__init__(predictor)
        # One live market per cycle (created in the cycle runner and
        # passed in); a fresh one per tournament if none is given, so
        # lean prices keep moving across rounds of a cycle.
        self.market = market if market is not None else CalcMarketplace()

    def run(self, base_seq, candidates, yardstick, probes, label=""):
        if yardstick == "fat":
            # Micro: unchanged — biggest wins, no marketplace.
            return super().run(base_seq, candidates, yardstick, probes,
                               label=label)
        assert yardstick == "lean"
        assert len(candidates) == 3, "a calc ABC tournament has exactly 3 candidates"
        candidates = [tuple(c) for c in candidates]
        base_seq = tuple(base_seq)
        # 1. The net predicts BEFORE any candidate is evaluated.
        reset = getattr(self.predictor, "reset", None)
        if callable(reset):
            reset()
        base_context = None
        if hasattr(self.predictor, "base_context"):
            base_context = self.predictor.base_context(base_seq)
        preds = [self.predictor.predict(c, base_seq, base_context)
                 for c in candidates]
        # 2. Evaluate all three (measurement, after prediction).
        evals = [evaluate_calc_candidate(c, base_seq, probes,
                                         label=f"{label}-{i}")
                 for i, c in enumerate(candidates)]
        base_vec = calc_complexity_vector(base_seq, probes)
        for e in evals:
            # Calculus bounty: 1.0 for passing the strict gate
            # (deriv resolution required — reused gate, not weakened),
            # +0.5 for Pareto-improving on the base.
            e["bounty"] = calc_bounty(e["gate_pass"],
                                      e["pareto_improves_on_base"])
        # 2b. Lean: price via the calculus marketplace. Record each
        #     candidate in order, then avg_cost/profit (Engine A
        #     pattern: record then price; the candidate's own usage
        #     counts). THIS is the only evaluation that moves the
        #     market.
        market = self.market
        for i, c in enumerate(candidates):
            market.record(c)
            evals[i]["avg_cost"] = market.avg_cost(c)
            evals[i]["profit"] = market.profit(evals[i]["bounty"], c)
        # 3. Eligibility: gate-passers only (deriv-first gate, reused).
        eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
        # 4. Winner: best PREDICTED lean among the eligible (the net
        #    still controls the tournament, as in math).
        winner_idx = None
        if eligible:
            winner_idx = max(eligible,
                             key=lambda i: (preds[i]["pred_lean"], -i))
        # 5. Prediction accuracy: 1.0 if the net's winner is also the
        #    measured-best eligible candidate, else 0.0.
        #    Lean measured-best = HIGHEST PROFIT, ties smaller size,
        #    then fewer moves (calc_lean_rank_key).
        measured_best_idx = None
        accuracy = None
        if eligible:
            measured_best_idx = max(
                eligible,
                key=lambda i: calc_lean_rank_key(
                    evals[i]["profit"], evals[i]["size"],
                    len(evals[i]["seq"]), i))
            accuracy = 1.0 if winner_idx == measured_best_idx else 0.0
        return {
            "label": label,
            "yardstick": yardstick,
            "base_seq": base_seq,
            "candidates": list(candidates),
            "pred_fat": [p["pred_fat"] for p in preds],
            "pred_lean": [p["pred_lean"] for p in preds],
            "evals": evals,
            "avg_costs": [e.get("avg_cost") for e in evals],
            "profits": [e.get("profit") for e in evals],
            "eligible": eligible,
            "winner_idx": winner_idx,
            "winner_seq": candidates[winner_idx] if winner_idx is not None else None,
            "measured_best_idx": measured_best_idx,
            "accuracy": accuracy,
            "train_records": [],
        }


# ---------------------------------------------------------------- cycle

def run_calc_marketplace_cycle(base_seq, predictor, rng, rounds=4,
                               label="cycle", bank=None, probes=None,
                               market=None):
    """Fat-then-lean cycle with the calculus marketplace on the lean
    tournament. Mirrors run_calc_fat_lean_cycle exactly except the
    tournament is CalcMarketplaceABCTournament with one live
    CalcMarketplace for the whole cycle. Returns per-round records
    in the same shape, plus lean_profit / lean_avg_cost /
    market_snapshot per round."""
    if probes is None:
        probes = build_calc7()
    if bank is None:
        bank = DiverseCalcBank()
    bank.probes = probes
    if market is None:
        market = CalcMarketplace()
    base = tuple(base_seq)
    tournament = CalcMarketplaceABCTournament(predictor, market=market)
    records = []
    try:
        for rno in range(1, rounds + 1):
            # MICRO: fatten (guarded, unchanged, no marketplace).
            micros, micro_gen = calc_micro_candidates_guarded(
                base, rng, k=3, bank=bank, probes=probes)
            if len(micros) < 3:
                raise RuntimeError(f"round {rno}: only {len(micros)} micro candidates")
            micro = tournament.run(base, micros, "fat", probes,
                                   label=f"{label}-r{rno}-micro")
            micro["generation"] = micro_gen
            fat_champ = micro["winner_seq"] if micro["winner_seq"] is not None else base
            fat_eval = evaluate_calc_candidate(fat_champ, base, probes,
                                               label=f"{label}-r{rno}-fat")
            # MACRO: lean the fattest sequence (marketplace ranking).
            macros = calc_macro_candidates(fat_champ, rng, k=3, bank=bank,
                                           probes=probes)
            macro = tournament.run(fat_champ, macros, "lean", probes,
                                   label=f"{label}-r{rno}-macro")
            lean_champ = macro["winner_seq"] if macro["winner_seq"] is not None else fat_champ
            lean_eval = evaluate_calc_candidate(lean_champ, fat_champ, probes,
                                                label=f"{label}-r{rno}-lean")
            # The lean champion's profit / avg_cost (from the macro
            # tournament's pricing; None when no macro winner).
            lean_profit = None
            lean_avg_cost = None
            if macro["winner_idx"] is not None:
                lean_profit = macro["evals"][macro["winner_idx"]].get("profit")
                lean_avg_cost = macro["evals"][macro["winner_idx"]].get("avg_cost")
            # Bank mining (Engine E's run_round_calc): alive variants'
            # fired prefixes, length >= 3, minted at min_fire 0.5.
            pool = []
            for ev in micro["evals"] + macro["evals"]:
                if ev["kills"] == 0:
                    ex = expand_sequence(list(ev["seq"]))
                    L = min(ev["prefix"], len(ex))
                    if L >= 3:
                        pool.append(tuple(ex[:L]))
            banked = mint(pool, probes, bank, rno, min_fire=BANK_MIN_FIRE)
            # Train the net (no-op for the V1 CalcPredictor).
            if hasattr(predictor, "train"):
                predictor.train([], round_actual=None)
            records.append({
                "round": rno,
                "base_in": base,
                "base_vector": calc_complexity_vector(base, probes),
                "micro": micro,
                "fat_champ": fat_champ,
                "fat_vector": calc_complexity_vector(fat_champ, probes),
                "fat_eval": fat_eval,
                "macro": macro,
                "lean_champ": lean_champ,
                "lean_vector": calc_complexity_vector(lean_champ, probes),
                "lean_eval": lean_eval,
                "lean_profit": lean_profit,
                "lean_avg_cost": lean_avg_cost,
                "market_snapshot": market.snapshot(),
                "banked_this_round": banked,
                "bank_snapshot": bank.snapshot(),
            })
            base = lean_champ
        return records
    finally:
        bank.uninstall()


# ---------------------------------------------------------------- runner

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
        "fat_size": rec["fat_vector"][0],
        "fat_bounty": rec["fat_eval"]["bounty"],
        "fat_gate": rec["fat_eval"]["gate_pass"],
        "fat_calc_score": round(rec["fat_eval"]["calc_score"], 3),
        "micro_accuracy": micro["accuracy"],
        "micro_generation_mode": micro["generation"]["mode"],
        "lean_champ": list(rec["lean_champ"]),
        "lean_vector": list(rec["lean_vector"]),
        "lean_size": rec["lean_vector"][0],
        "lean_bounty": rec["lean_eval"]["bounty"],
        "lean_gate": rec["lean_eval"]["gate_pass"],
        "lean_calc_score": round(rec["lean_eval"]["calc_score"], 3),
        "macro_accuracy": macro["accuracy"],
        "lean_profit": (round(rec["lean_profit"], 3)
                        if rec["lean_profit"] is not None else None),
        "lean_avg_cost": (round(rec["lean_avg_cost"], 3)
                          if rec["lean_avg_cost"] is not None else None),
        "macro_profits": [round(p, 3) if p is not None else None
                          for p in macro["profits"]],
        "macro_avg_costs": [round(c, 3) if c is not None else None
                            for c in macro["avg_costs"]],
        "market_snapshot": rec["market_snapshot"],
        "banked_this_round": rec["banked_this_round"],
        "banked": {k: v for k, v in rec["bank_snapshot"].items()},
    }


def run_seed(seed, rounds, verbose=True):
    """One full marketplace cycle for one seed. Returns (records, summary)."""
    probes = build_calc7()
    predictor = CalcPredictor()
    bank = DiverseCalcBank()
    market = CalcMarketplace()
    rng = random.Random(seed)
    t0 = time.time()
    records = run_calc_marketplace_cycle(
        CHAMP22, predictor, rng, rounds=rounds, label=f"s{seed}",
        bank=bank, probes=probes, market=market)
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
        "base": "CHAMP22",
        "rounds": rounds,
        "mean_accuracy": round(sum(accs) / len(accs), 3) if accs else None,
        "lean_gate_pass": f"{lean_gate}/{len(records)}",
        "lean_smaller_or_equal": f"{lean_smaller}/{len(records)}",
        "banked": {k: v for k, v in records[-1]["bank_snapshot"].items()},
        "final_prices": market.snapshot(),
        "secs": secs,
    }
    if verbose:
        print(f"seed {seed} (CHAMP22, marketplace): "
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
                  f"lean_profit={s['lean_profit']} "
                  f"lean_avg_cost={s['lean_avg_cost']} "
                  f"mode={s['micro_generation_mode']} "
                  f"banked={s['banked_this_round']}", flush=True)
    return records, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--out", default="calc_abc_marketplace_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    all_accs = []
    lean_gate_total = lean_gate_n = 0
    lean_smaller_total = lean_smaller_n = 0
    runs = []
    for seed in seeds:
        records, summary = run_seed(seed, args.rounds)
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
    out = {"method": {
        "rule": "lean (macro) tournament measured-best is HIGHEST profit "
                "(bounty - avg_cost) via the calculus marketplace; ties "
                "smaller size, then fewer moves; winner is still the "
                "net's best predicted lean among gate-passers (as in math). "
                "Micro (fat) tournament unchanged: biggest wins, no market.",
        "market": "CalcMarketplace: base price 1.0, PRICE_STEP 0.2, "
                  "price = base + uses*step; cost = avg price of "
                  "original-sequence items; one live market per seed cycle.",
        "gate": "strict calculus gate reused from calc_abc_tournament.py: "
                "forward+alive on all 7 CALC probes AND every Deriv "
                "resolved (deriv check first). Not weakened.",
        "bounty": "calculus bounty: 1.0 gate pass, +0.5 improving on base.",
        "base": "CHAMP22",
    }, "seeds": seeds, "rounds": args.rounds, "base": "CHAMP22",
           "runs": runs, "summary": overall}
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
