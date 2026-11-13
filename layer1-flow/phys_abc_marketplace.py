#!/usr/bin/env python3
"""phys_abc_marketplace: Engine P's micro/macro tournaments with a
physics marketplace on the lean (macro) tournament.

HOW THE REWIRING WORKS (no existing file is modified)
-----------------------------------------------------
phys_abc_tournament.py is untouched. This file wraps it:

1. PhysMarketplaceABCTournament subclasses PhysABCTournament.
   - yardstick "fat" (micro): delegates to super().run() verbatim.
     No market, no profit: biggest size among gate-passers wins,
     exactly as before.
   - yardstick "lean" (macro): re-implements run()'s five steps
     with the marketplace inserted at the pricing step, because the
     base run() hardcodes the Pareto measured-best and exposes no
     hook to change it. The re-implementation reuses the base
     module's own pieces via import — evaluate_phys_candidate,
     phys_complexity_vector, dominates, phys_bounty, phys_gate —
     so the GATE, the evaluation, and the candidate shapes are the
     base's, not copies. Only the measured-best rule changes:
     highest PROFIT wins (ties -> smaller size, then fewer moves),
     mirroring math's ABCTournament (abc_tournament.py, Engine A
     hook-up). The winner is still the net's best PREDICTED lean
     among the eligible; accuracy is 1.0 when the net's winner is
     also the profit-best.
   - Pricing (Engine A record-then-price, same as math): after
     evaluation, each lean candidate is recorded into the live
     market IN ORDER (market.record), then avg_cost and profit are
     computed (profit = tournament bounty - avg_cost). A
     candidate's own usage counts toward its own price; later
     candidates see earlier candidates' usage on shared moves.
     That order-dependence is inherited from math, not introduced
     here.

2. run_phys_marketplace_cycle mirrors run_phys_fat_lean_cycle
   step for step (same guarded micro candidates, same drop-one
   macro candidates, same DiversePhysBank + mint() banking, same
   uninstall in `finally`), with exactly two substitutions: the
   macro tournament is the marketplace tournament above, and one
   live PhysMarketplace is shared across the cycle's rounds (one
   per cycle, per seed — same lifetime as math's). The base cycle
   function cannot accept a tournament class, so the cycle is
   replayed here rather than patched there.

3. Record vs read (which moves the market):
   - RECORDS (moves the market): the 3 macro candidates in each
     lean tournament, via market.record inside the tournament.
   - READS ONLY (never moves the market): the micro tournament
     (no market at all); the fat/lean champion re-evaluations
     (evaluate_phys_candidate — the record=False analogue: they
     re-measure an already-evaluated champion and are never
     charged); phys_price_features diagnostics per round.

THE GATE is unchanged: the strict all-7 physics gate from
phys_abc_tournament.phys_gate (forward+alive AND dimensionally
consistent AND deriv-resolved on every probe), reused via import.
A gate-failing candidate is never eligible, whatever its profit
would be (its tournament bounty is 0.0, so its profit is negative
anyway).

THE BOUNTY priced is the physics tournament bounty
(phys_bounty(): 1.0 gate-pass, +0.5 improving on the base, max
1.5), NOT the per-probe phys_bounty (0..7). See
phys_marketplace.py. This matches math, which prices the
tournament bounty (total_bounty_6).

SATURATION CAVEAT (inherited, reported not hidden): gate-pass
implies phys_score exactly 1.0, so the bounty takes only two
values among eligible candidates (1.0 / 1.5). Profit
discrimination among same-bounty candidates comes entirely from
avg_cost. The runner reports the actual profit distribution and
whether profit ever changes the winner vs the old Pareto rule —
see the "degeneracy" section of the results JSON.

Usage:
  PYTHONHASHSEED=0 python3 phys_abc_marketplace.py [--rounds 4]
      [--seeds 11,22] [--out phys_abc_marketplace_results.json]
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

from macro_bank import mint
from moves import expand_sequence
from mutation import DONOR_D0
from phys_abc_tournament import (PhysABCTournament, PhysPredictor,
                                 dominates, evaluate_phys_candidate,
                                 phys_base_for_seed, phys_bounty,
                                 phys_complexity_vector, phys_gate,
                                 phys_macro_candidates,
                                 phys_micro_candidates_guarded)
from phys_marketplace import PhysMarketplace, phys_price_features
from run_engine_p import DiversePhysBank, build_phys7

BANK_MIN_FIRE = 0.5  # as in run_engine_p.run_round_phys


# ------------------------------------------------------------------ tournament


class PhysMarketplaceABCTournament(PhysABCTournament):
    """PhysABCTournament with a physics marketplace on the lean
    yardstick. Micro ("fat") is byte-identical to the base (delegates
    to super().run(); no market). Macro ("lean") prices candidates
    through one live PhysMarketplace (one per cycle) and ranks the
    measured-best by HIGHEST PROFIT (ties: smaller size, then fewer
    moves). The gate, evaluation, prediction order, and winner rule
    (best predicted lean among eligible) are the base's."""

    def __init__(self, predictor, probes, expected, market=None):
        super().__init__(predictor, probes, expected)
        self.market = market  # PhysMarketplace for macro profit ranking

    def run(self, base_seq, candidates, yardstick, label=""):
        if yardstick == "fat":
            return super().run(base_seq, candidates, yardstick, label=label)
        assert yardstick == "lean"
        assert len(candidates) == 3, "a physics ABC tournament has exactly 3 candidates"
        base_seq = tuple(base_seq)
        cands = [tuple(c) for c in candidates]
        key = "pred_lean"
        # 1. The net predicts BEFORE any candidate is evaluated.
        reset = getattr(self.predictor, "reset", None)
        if callable(reset):
            reset()
        base_context = None
        if hasattr(self.predictor, "base_context"):
            base_context = self.predictor.base_context(base_seq)
        preds = [self.predictor.predict(c, base_seq, base_context)
                 for c in cands]
        # 2. Evaluate all three (measurement, after prediction).
        #    Reuses the base's evaluator (and hence its gate).
        evals = [evaluate_phys_candidate(c, self.probes, self.expected,
                                         label=f"{label}-{i}")
                 for i, c in enumerate(cands)]
        base_vec = phys_complexity_vector(base_seq, self.probes,
                                          self.expected)
        base_size = base_vec[0] + base_vec[1]
        for e in evals:
            e["pareto_improves_on_base"] = dominates(e["vector"], base_vec)
            improves = e["pareto_improves_on_base"]
            e["bounty"] = phys_bounty(e["gate_pass"], improves)
        # 2b. Macro (lean): price via the marketplace. Record each
        #     candidate in order, then avg_cost/profit (Engine A:
        #     record then price; the candidate's own usage counts).
        #     THIS is the step that moves the market.
        market = self.market if self.market is not None else PhysMarketplace()
        if self.market is None:
            # Remember a fresh market so later lean runs on this
            # tournament reuse it (prices keep moving in a cycle).
            self.market = market
        for i, c in enumerate(cands):
            market.record(c)
            evals[i]["avg_cost"] = market.avg_cost(c)
            evals[i]["profit"] = market.profit(evals[i]["bounty"], c)
        # 3. Eligibility: gate-passers only (the strict all-7 gate).
        eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
        # 4. Winner: best PREDICTED lean among the eligible
        #    (ties -> lowest index). The market does not pick the
        #    winner; the net does.
        winner_idx = None
        if eligible:
            winner_idx = max(eligible, key=lambda i: (preds[i][key], -i))
        # 5. Prediction accuracy: 1.0 if the net's winner is also the
        #    measured-best eligible candidate, else 0.0.
        #    Measured-best = highest PROFIT, ties smaller size, then
        #    fewer moves (math's lean rule). The old Pareto rule is
        #    computed alongside, for comparison only (it does not
        #    decide anything here).
        measured_best_idx = None
        pareto_best_idx = None
        accuracy = None
        accuracy_pareto = None
        if eligible:
            measured_best_idx = max(
                eligible,
                key=lambda i: (evals[i]["profit"], -evals[i]["size"],
                               -len(evals[i]["seq"]), -i))
            dom = None
            for i in eligible:
                if all(i == j or dominates(evals[i]["vector"],
                                           evals[j]["vector"])
                       for j in eligible):
                    dom = i
                    break
            if dom is not None:
                pareto_best_idx = dom
            else:
                pareto_best_idx = min(
                    eligible,
                    key=lambda i: (evals[i]["vector"][0],
                                   evals[i]["vector"][1],
                                   evals[i]["vector"][2], i))
            accuracy = 1.0 if winner_idx == measured_best_idx else 0.0
            accuracy_pareto = 1.0 if winner_idx == pareto_best_idx else 0.0
        return {
            "label": label,
            "yardstick": yardstick,
            "base_seq": base_seq,
            "candidates": cands,
            "pred_fat": [p["pred_fat"] for p in preds],
            "pred_lean": [p["pred_lean"] for p in preds],
            "evals": evals,
            "avg_costs": [e.get("avg_cost") for e in evals],
            "profits": [e.get("profit") for e in evals],
            "eligible": eligible,
            "winner_idx": winner_idx,
            "winner_seq": cands[winner_idx] if winner_idx is not None else None,
            "measured_best_idx": measured_best_idx,
            "pareto_best_idx": pareto_best_idx,
            "accuracy": accuracy,
            "accuracy_pareto": accuracy_pareto,
            "train_records": [],
        }


# ------------------------------------------------------------------ cycle


def run_phys_marketplace_cycle(base_seq, predictor, probes, expected,
                               donor_seq=DONOR_D0, rng=None, rounds=4,
                               label="cycle", bank=None, seed=11,
                               market=None):
    """Fat-then-lean cycle with a physics marketplace on the macro
    tournament. Mirrors run_phys_fat_lean_cycle step for step; the
    only substitutions are the marketplace macro tournament and the
    shared per-cycle market. Micro uses a plain PhysABCTournament
    (no market). Bank/mint/uninstall behaviour is identical to the
    base cycle. Returns per-round records (base fields plus
    marketplace fields)."""
    base = tuple(base_seq)
    if rng is None:
        rng = random.Random(seed)
    if market is None:
        market = PhysMarketplace()
    micro_tournament = PhysABCTournament(predictor, probes, expected)
    macro_tournament = PhysMarketplaceABCTournament(
        predictor, probes, expected, market=market)
    if bank is None:
        bank = DiversePhysBank(cap=8, prefix="PHYS")
    bank.probes = probes
    records = []
    try:
        for rno in range(1, rounds + 1):
            # MICRO: fatten (guarded). No market: biggest wins.
            micros, micro_gen = phys_micro_candidates_guarded(
                base, donor_seq, rng, k=3, probes=probes, expected=expected)
            if len(micros) < 3:
                raise RuntimeError(f"round {rno}: only {len(micros)} micro candidates")
            micro = micro_tournament.run(base, micros, "fat",
                                         label=f"{label}-r{rno}-micro")
            micro["generation"] = micro_gen
            fat_champ = micro["winner_seq"] if micro["winner_seq"] is not None else base
            # READ-ONLY re-evaluation: does not record into the market.
            fat_eval = evaluate_phys_candidate(fat_champ, probes, expected,
                                               label=f"{label}-r{rno}-fat")
            # MACRO: lean the fattest sequence, ranked by profit.
            # The tournament records the 3 macro candidates: this is
            # the step that moves the market.
            macros = phys_macro_candidates(fat_champ, k=3, bank=bank)
            macro = macro_tournament.run(fat_champ, macros, "lean",
                                         label=f"{label}-r{rno}-macro")
            lean_champ = macro["winner_seq"] if macro["winner_seq"] is not None else fat_champ
            # READ-ONLY re-evaluation: does not record into the market.
            lean_eval = evaluate_phys_candidate(lean_champ, probes, expected,
                                                label=f"{label}-r{rno}-lean")
            # Bank: offer fired prefixes of this round's evaluated
            # variants to mint() (Engine P pattern). A variant counts
            # if it killed nothing and its fired prefix is >= 3 long.
            pool = []
            for ev in micro["evals"] + macro["evals"]:
                if ev["kills"] == 0:
                    ex = expand_sequence(list(ev["seq"]))
                    L = min(ev["prefix"], len(ex))
                    if L >= 3:
                        pool.append(tuple(ex[:L]))
            banked = mint(pool, probes, bank, rno, min_fire=BANK_MIN_FIRE)
            # Train the net (no-op for the V1 PhysPredictor).
            if hasattr(predictor, "train"):
                predictor.train([], round_actual=None)
            # Diagnostics: price/usage features of the lean champion,
            # READ-ONLY (record=False path — reporting quantities,
            # not market moves).
            lean_pf = phys_price_features(lean_champ, market, bank=bank)
            macro_elig = macro["eligible"]
            elig_profits = [macro["evals"][i]["profit"] for i in macro_elig]
            records.append({
                "round": rno,
                "base_in": base,
                "base_vector": phys_complexity_vector(base, probes, expected),
                "micro": micro,
                "fat_champ": fat_champ,
                "fat_vector": fat_eval["vector"],
                "fat_eval": fat_eval,
                "macro": macro,
                "lean_champ": lean_champ,
                "lean_vector": lean_eval["vector"],
                "lean_eval": lean_eval,
                "lean_profit": (macro["evals"][macro["winner_idx"]]["profit"]
                                if macro["winner_idx"] is not None else None),
                "lean_avg_cost": (macro["evals"][macro["winner_idx"]]["avg_cost"]
                                  if macro["winner_idx"] is not None else None),
                "lean_price_features": lean_pf,
                "macro_accuracy_pareto": macro["accuracy_pareto"],
                "profit_best_differs_from_pareto_best":
                    macro["measured_best_idx"] != macro["pareto_best_idx"]
                    if macro["measured_best_idx"] is not None else None,
                "eligible_macro_profits": elig_profits,
                "distinct_eligible_macro_profits": sorted(set(elig_profits)),
                "banked_this_round": list(banked),
                "bank_snapshot": bank.snapshot(),
                "market_snapshot": market.snapshot(),
            })
            base = lean_champ
    finally:
        # Same ownership rule as the base cycle: the bank's PHYS*
        # names leave the global MACROS, so cycles do not leak.
        bank.uninstall()
    return records


# ------------------------------------------------------------------ runner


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
        "macro_accuracy_pareto": rec["macro_accuracy_pareto"],
        "macro_eligible": macro["eligible"],
        "macro_profits": macro["profits"],
        "macro_avg_costs": macro["avg_costs"],
        "macro_measured_best_idx": macro["measured_best_idx"],
        "macro_pareto_best_idx": macro["pareto_best_idx"],
        "profit_best_differs_from_pareto_best":
            rec["profit_best_differs_from_pareto_best"],
        "lean_profit": rec["lean_profit"],
        "lean_avg_cost": rec["lean_avg_cost"],
        "lean_price_features": rec["lean_price_features"],
        "eligible_macro_profits": rec["eligible_macro_profits"],
        "distinct_eligible_macro_profits":
            rec["distinct_eligible_macro_profits"],
        "banked_this_round": rec["banked_this_round"],
        "banked": {k: v for k, v in rec["bank_snapshot"].items()},
        "market_snapshot": rec["market_snapshot"],
    }


def run_seed(seed, rounds, probes, expected, verbose=True):
    """One full marketplace cycle for one seed. Returns (records, summary)."""
    base = phys_base_for_seed(seed, probes, expected)
    predictor = PhysPredictor(probes, expected)
    bank = DiversePhysBank(cap=8, prefix="PHYS")
    market = PhysMarketplace()
    rng = random.Random(seed)
    t0 = time.time()
    records = run_phys_marketplace_cycle(
        base, predictor, probes, expected, rng=rng, rounds=rounds,
        label=f"s{seed}", bank=bank, seed=seed, market=market)
    secs = round(time.time() - t0, 1)
    accs = []
    accs_pareto = []
    macro_accs = []
    macro_accs_pareto = []
    n_eval = n_gate = 0
    passer_sizes = set()
    passer_scores = set()
    elig_profits = []          # profits of eligible macro candidates
    elig_bounties = set()      # tournament bounties among eligible macro cands
    profit_differs = 0
    for rec in records:
        for a in (rec["micro"]["accuracy"], rec["macro"]["accuracy"]):
            if a is not None:
                accs.append(a)
        for a in (rec["micro"]["accuracy"], rec["macro_accuracy_pareto"]):
            if a is not None:
                accs_pareto.append(a)
        if rec["macro"]["accuracy"] is not None:
            macro_accs.append(rec["macro"]["accuracy"])
        if rec["macro_accuracy_pareto"] is not None:
            macro_accs_pareto.append(rec["macro_accuracy_pareto"])
        if rec["profit_best_differs_from_pareto_best"]:
            profit_differs += 1
        for ev in rec["micro"]["evals"] + rec["macro"]["evals"]:
            n_eval += 1
            if ev["gate_pass"]:
                n_gate += 1
                passer_sizes.add(ev["size"])
                passer_scores.add(ev["phys_score"])
        for i in rec["macro"]["eligible"]:
            elig_profits.append(rec["macro"]["evals"][i]["profit"])
            elig_bounties.add(rec["macro"]["evals"][i]["bounty"])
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
        "mean_accuracy_pareto_rule": round(sum(accs_pareto) / len(accs_pareto), 3)
                                     if accs_pareto else None,
        "macro_accuracy": round(sum(macro_accs) / len(macro_accs), 3)
                          if macro_accs else None,
        "macro_accuracy_pareto_rule": round(sum(macro_accs_pareto) / len(macro_accs_pareto), 3)
                                     if macro_accs_pareto else None,
        "lean_gate_pass": f"{lean_gate}/{len(records)}",
        "lean_smaller_or_equal": f"{lean_smaller}/{len(records)}",
        "banked": {k: v for k, v in records[-1]["bank_snapshot"].items()},
        "gate_pass_rate_all_evals": f"{n_gate}/{n_eval}",
        "distinct_passer_sizes": sorted(passer_sizes),
        "distinct_passer_phys_scores": sorted(passer_scores),
        "eligible_macro_profits": sorted(elig_profits),
        "distinct_eligible_macro_profits": sorted(set(elig_profits)),
        "distinct_eligible_macro_bounties": sorted(elig_bounties),
        "profit_best_differs_from_pareto_best_rounds":
            f"{profit_differs}/{len(records)}",
        "final_prices": market.snapshot(),
        "secs": secs,
    }
    if verbose:
        print(f"seed {seed}: base={list(base)} "
              f"acc={summary['mean_accuracy']} "
              f"acc_pareto_rule={summary['mean_accuracy_pareto_rule']} "
              f"macro_acc={summary['macro_accuracy']} "
              f"macro_acc_pareto={summary['macro_accuracy_pareto_rule']} "
              f"lean_gate={summary['lean_gate_pass']} "
              f"lean<=fat={summary['lean_smaller_or_equal']} "
              f"gate={summary['gate_pass_rate_all_evals']} "
              f"passer_scores={summary['distinct_passer_phys_scores']} "
              f"banked={list(summary['banked'])} "
              f"distinct_profits={summary['distinct_eligible_macro_profits']} "
              f"profit!=pareto={summary['profit_best_differs_from_pareto_best_rounds']} "
              f"({secs}s)", flush=True)
        for rec in records:
            s = _serialize_record(rec)
            print(f"  round {s['round']}: fat {s['fat_vector']} "
                  f"size={s['fat_size']} phys={s['fat_phys_score']} "
                  f"-> lean {s['lean_vector']} size={s['lean_size']} "
                  f"phys={s['lean_phys_score']} "
                  f"| micro_acc={s['micro_accuracy']} "
                  f"macro_acc={s['macro_accuracy']} "
                  f"macro_acc_pareto={s['macro_accuracy_pareto']} "
                  f"profits={s['macro_profits']} "
                  f"mode={s['micro_generation_mode']} "
                  f"banked={s['banked_this_round']}", flush=True)
    return records, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--out", default="phys_abc_marketplace_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    probes, expected = build_phys7()
    all_accs = []
    all_accs_pareto = []
    macro_accs = []
    macro_accs_pareto = []
    lean_gate_total = lean_gate_n = 0
    lean_smaller_total = lean_smaller_n = 0
    gate_total = gate_n = 0
    passer_sizes_all = set()
    passer_scores_all = set()
    elig_profits_all = []
    elig_bounties_all = set()
    profit_differs_total = profit_differs_n = 0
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
            for a in (rec["micro"]["accuracy"], rec["macro_accuracy_pareto"]):
                if a is not None:
                    all_accs_pareto.append(a)
            if rec["macro"]["accuracy"] is not None:
                macro_accs.append(rec["macro"]["accuracy"])
            if rec["macro_accuracy_pareto"] is not None:
                macro_accs_pareto.append(rec["macro_accuracy_pareto"])
            lean_gate_n += 1
            lean_gate_total += 1 if rec["lean_eval"]["gate_pass"] else 0
            lean_smaller_n += 1
            lean_smaller_total += 1 if (rec["lean_vector"][0]
                                        + rec["lean_vector"][1]
                                        <= rec["fat_vector"][0]
                                        + rec["fat_vector"][1]) else 0
            if rec["profit_best_differs_from_pareto_best"]:
                profit_differs_total += 1
            profit_differs_n += 1
            for ev in rec["micro"]["evals"] + rec["macro"]["evals"]:
                gate_n += 1
                if ev["gate_pass"]:
                    gate_total += 1
                    passer_sizes_all.add(ev["size"])
                    passer_scores_all.add(ev["phys_score"])
            for i in rec["macro"]["eligible"]:
                elig_profits_all.append(rec["macro"]["evals"][i]["profit"])
                elig_bounties_all.add(rec["macro"]["evals"][i]["bounty"])
        banked_all.update(summary["banked"])
    # Degeneracy check: does profit discriminate among the eligible
    # macro candidates (the only candidates the ranking ever sees)?
    from collections import Counter
    profit_counts = {round(p, 4): c
                     for p, c in sorted(Counter(round(p, 4)
                                                for p in elig_profits_all).items())}
    overall = {
        "mean_accuracy": round(sum(all_accs) / len(all_accs), 3)
                         if all_accs else None,
        "mean_accuracy_pareto_rule": round(sum(all_accs_pareto) / len(all_accs_pareto), 3)
                                    if all_accs_pareto else None,
        "macro_accuracy": round(sum(macro_accs) / len(macro_accs), 3)
                          if macro_accs else None,
        "macro_accuracy_pareto_rule": round(sum(macro_accs_pareto) / len(macro_accs_pareto), 3)
                                     if macro_accs_pareto else None,
        "lean_gate_pass": f"{lean_gate_total}/{lean_gate_n}",
        "lean_smaller_or_equal": f"{lean_smaller_total}/{lean_smaller_n}",
        "gate_pass_rate_all_evals": f"{gate_total}/{gate_n}",
        "distinct_passer_sizes": sorted(passer_sizes_all),
        "distinct_passer_phys_scores": sorted(passer_scores_all),
        "banked": banked_all,
        "saturation": {
            "gate_discriminates": gate_total < gate_n,
            "phys_score_discriminates_among_passers":
                len(passer_scores_all) > 1,
            "size_discriminates_among_passers":
                len(passer_sizes_all) > 1,
        },
        "degeneracy": {
            "eligible_macro_candidates": len(elig_profits_all),
            "distinct_eligible_macro_profits": sorted(set(elig_profits_all)),
            "profit_counts": profit_counts,
            "profit_min": min(elig_profits_all) if elig_profits_all else None,
            "profit_max": max(elig_profits_all) if elig_profits_all else None,
            "profit_range": (round(max(elig_profits_all) - min(elig_profits_all), 4)
                             if elig_profits_all else None),
            "distinct_eligible_macro_bounties": sorted(elig_bounties_all),
            "profit_discriminates_among_eligible":
                len(set(elig_profits_all)) > 1,
            "profit_best_differs_from_pareto_best_rounds":
                f"{profit_differs_total}/{profit_differs_n}",
            "verdict": ("profit DOES discriminate among eligible macro "
                        "candidates (distinct profit values exist)"
                        if len(set(elig_profits_all)) > 1 else
                        "profit is DEGENERATE: every eligible macro "
                        "candidate has the same profit"),
        },
        "comparison_vs_non_marketplace": {
            "non_marketplace_source": "phys_abc_tournament_results.json",
            "non_marketplace_mean_accuracy": 0.688,
            "non_marketplace_lean_gate_pass": "8/8",
            "non_marketplace_banked": {},
            "note": ("accuracy is NOT directly comparable: the "
                     "marketplace run scores macro accuracy against "
                     "the PROFIT-best, the non-marketplace run "
                     "against the Pareto-best. "
                     "mean_accuracy_pareto_rule above is the "
                     "like-for-like number (same winners, old rule)."),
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
