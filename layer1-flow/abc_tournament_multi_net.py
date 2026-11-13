#!/usr/bin/env python3
"""ABC tournaments, multi-net variant (Adrian's directive, 2026-11-10).

Bring back the multi-net strategy — but NOT the retired three-net
ABC layer (abc_layer.py: minimalist / maximalist / random). That
layer is GONE and is not rebuilt: no minimalist/maximalist framing,
no random control net. The new design is different: ONE NET PER
MARKETPLACE, and the nets synergize.

Architecture (Adrian, do not change):
  - TWO marketplaces, one per tournament. The macro tournament
    already had a live Marketplace (Engine A hook-up). The MICRO
    tournament now gets its own Marketplace too. Each is a separate
    Marketplace instance with its own pricing state.
  - TWO nets, one per marketplace:
      Net_micro: an EditPolicy that controls the micro tournament.
      Net_macro: a separate EditPolicy that controls the macro
        tournament. The nets do not share weights. Each net is
        trained/rewarded on ITS OWN tournament's prediction
        accuracy (REINFORCE on prediction accuracy, as in the
        existing net engine).
  - SYNERGY (the nets work together, not in isolation):
      Combined prediction: when a tournament picks its winner, the
        combined score for each candidate is the AVERAGE of the two
        nets' predicted scores for that candidate. Each net predicts
        a score for every candidate in BOTH tournaments, not just
        its own.
      Agreement bonus: if both nets' top-ranked eligible candidate
        is the same candidate, add a synergy bonus (+0.10) to that
        candidate's combined score. Agreement amplifies the signal.
      (This mirrors the original ABC layer's synergy-bonus concept,
      but here it is agreement between the two marketplace nets,
      not a temperament bonus.)
  - The fat yardstick (micro, biggest) and the lean/profit
    yardstick (macro, profit then lean) are UNCHANGED. The gate
    (forward+alive on all 8 probes) is UNCHANGED. The fat-then-lean
    cycle is UNCHANGED. Only the net architecture changes: from
    one net controlling both tournaments, to two nets (one per
    marketplace) whose predictions combine with a synergy bonus.

Micro marketplace (new here): the micro tournament's scorer owns a
live Marketplace. Micro candidates are recorded in it (Engine A
pattern: record then price) and avg_cost/profit are attached to
each micro eval. The micro MEASURED-best is still by SIZE (biggest
wins) — the fat yardstick is unchanged — so the micro market does
not change the micro ranking. It is the per-marketplace pairing:
Net_micro owns the micro market, Net_macro owns the macro market,
and the market prices are reported per round. (A lean candidate
tends to have high profit because fewer moves = lower avg cost,
which is why the macro ranking by profit and the lean yardstick
agree as often as they do; the micro market gives the same
price visibility on the fat side without changing what wins.)

Prediction honesty: each net predicts BEFORE any candidate is
evaluated (same rule as the single-net tournament). The combined
score is an average of predictions, never of measurements. The
candidate is never evaluated before prediction.

Training: Net_micro trains on micro-tournament records only;
Net_macro trains on macro-tournament records only (each net's own
tournament, per the brief). The pooled actual for observe_round is
per tournament (micro pooled from micro evals, macro pooled from
macro evals), with shrink measured against the fat champion's size
in both cases (the macro's shrink is relative to the fat champion
it started from).

Constraints:
  - Do NOT modify abc_tournament.py, abc_tournament_two_scorer.py,
    run_abc_tournament.py, run_abc_tournament_two_scorer.py,
    marketplace.py, run_marketplace.py, moves.py, net_policy.py,
    run_net_engine.py, or the shipped loop. Reuse via import.
  - Do NOT rebuild the retired three-net ABC layer. TWO nets (one
    per marketplace), not three.
  - Deterministic runs use PYTHONHASHSEED=0. Same 8 gate probes.
"""
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from abc_tournament import (StubPredictor, TournamentPredictor,
                            _pooled_actual, actual_distribution,
                            macro_candidates, micro_candidates,
                            micro_candidates_guarded)
from abc_tournament_two_scorer import (MacroScorer, Scorer,
                                       compare_to_single_scorer)
from marketplace import Marketplace
from mutation import DONOR_D0
from run_crunch import STOCK_MACROS
from run_design_b import build_probes

SYNERGY_BONUS = 0.10  # added to the agreed candidate's combined score


# ------------------------------------------------------------------ tournament
class MultiNetTournament:
    """One ABC tournament with TWO nets (one per marketplace).

    Three candidates compete. EACH net predicts a score for every
    candidate in BOTH tournaments (not just its own). The combined
    score for a candidate is the AVERAGE of the two nets' predicted
    scores for the yardstick key (pred_fat for micro, pred_lean
    for macro). If both nets' top-ranked ELIGIBLE candidate is the
    same candidate, a synergy bonus (+0.10) is added to that
    candidate's combined score. The winner is the best combined
    score among the eligible (ties -> lowest index).

    Evaluation is routed through the yardstick's scorer (micro
    scorer for fat, macro scorer for lean), as in the two-scorer
    variant. The micro scorer owns the micro Marketplace; the macro
    scorer owns the macro Marketplace. Micro measured-best is by
    SIZE (fat yardstick, unchanged); macro measured-best is by
    PROFIT (Engine A ranking via the macro market), ties leaner,
    then fewer moves."""

    def __init__(self, predictor_micro, predictor_macro,
                 micro_scorer, macro_scorer):
        self.predictor_micro = predictor_micro
        self.predictor_macro = predictor_macro
        self.micro_scorer = micro_scorer
        self.macro_scorer = macro_scorer

    def run(self, base_seq, candidates, yardstick, label=""):
        assert yardstick in ("fat", "lean")
        assert len(candidates) == 3, "an ABC tournament has exactly 3 candidates"
        scorer = self.micro_scorer if yardstick == "fat" else self.macro_scorer
        assert scorer.yardstick == yardstick, (
            f"scorer {scorer.label} is yardstick {scorer.yardstick}, not {yardstick}")
        base_seq = tuple(base_seq)
        cands = [tuple(c) for c in candidates]
        key = "pred_fat" if yardstick == "fat" else "pred_lean"
        # 1. BOTH nets predict BEFORE any candidate is evaluated.
        #    Each net predicts on every candidate in BOTH tournaments.
        for pred in (self.predictor_micro, self.predictor_macro):
            reset = getattr(pred, "reset", None)
            if callable(reset):
                reset()
        base_context = None
        if hasattr(self.predictor_micro, "base_context"):
            base_context = self.predictor_micro.base_context(base_seq)
        preds_micro = [self.predictor_micro.predict(c, base_seq, base_context)
                       for c in cands]
        preds_macro = [self.predictor_macro.predict(c, base_seq, base_context)
                       for c in cands]
        # 2. Evaluate all three through THIS tournament's scorer
        #    (measurement, after prediction). The micro scorer's
        #    market records micro candidates; the macro scorer's
        #    market records macro candidates.
        evals = [scorer.evaluate(c, label=f"{label}-{i}")
                 for i, c in enumerate(cands)]
        # 3. Eligibility: gate-passers only.
        eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
        # 4. Combined prediction: average of the two nets' predicted
        #    scores for the yardstick key.
        combined = [(preds_micro[i][key] + preds_macro[i][key]) / 2.0
                    for i in range(len(cands))]
        # 5. Synergy: if both nets' top-ranked ELIGIBLE candidate is
        #    the same candidate, add +0.10 to its combined score.
        top_micro = None
        top_macro = None
        agreement = False
        synergy_bonus_applied = False
        combined_scored = list(combined)
        if eligible:
            top_micro = max(eligible, key=lambda i: (preds_micro[i][key], -i))
            top_macro = max(eligible, key=lambda i: (preds_macro[i][key], -i))
            agreement = (top_micro == top_macro)
            if agreement:
                combined_scored[top_micro] = combined[top_micro] + SYNERGY_BONUS
                synergy_bonus_applied = True
        # 6. Winner: best combined (post-bonus) score among eligible.
        winner_idx = None
        if eligible:
            winner_idx = max(eligible, key=lambda i: (combined_scored[i], -i))
        # 7. Measured-best and accuracies. Combined accuracy: the
        #    combined winner is the measured-best. Per-net accuracy:
        #    each net's own top pick is the measured-best.
        #    Fat: measured-best = biggest size. Lean: measured-best =
        #    highest PROFIT, ties leaner (smaller size), then fewer moves.
        measured_best_idx = None
        accuracy = None
        accuracy_micro = None
        accuracy_macro = None
        if eligible:
            if yardstick == "fat":
                measured_best_idx = max(eligible, key=lambda i: (evals[i]["size"], -i))
            else:
                measured_best_idx = max(
                    eligible,
                    key=lambda i: (evals[i]["profit"], -evals[i]["size"],
                                   -len(evals[i]["seq"]), -i))
            accuracy = 1.0 if winner_idx == measured_best_idx else 0.0
            accuracy_micro = 1.0 if top_micro == measured_best_idx else 0.0
            accuracy_macro = 1.0 if top_macro == measured_best_idx else 0.0
        # 8. Training records, per net (each net's own pstates +
        #    the measured actuals). Only built when a predictor
        #    supplies real pstates (stubs return pstate None).
        train_records_micro = []
        train_records_macro = []
        if (any(p.get("pstate") is not None for p in preds_micro) or
                any(p.get("pstate") is not None for p in preds_macro)):
            base_size = scorer.size_of(base_seq)
            for pm, pa, e in zip(preds_micro, preds_macro, evals):
                ad = actual_distribution(e, base_size)
                if pm.get("pstate") is not None:
                    train_records_micro.append((pm["pstate"], ad))
                if pa.get("pstate") is not None:
                    train_records_macro.append((pa["pstate"], ad))
        return {
            "label": label,
            "yardstick": yardstick,
            "scorer": scorer.label,
            "base_seq": base_seq,
            "candidates": cands,
            "pred_fat_micro": [p["pred_fat"] for p in preds_micro],
            "pred_lean_micro": [p["pred_lean"] for p in preds_micro],
            "pred_fat_macro": [p["pred_fat"] for p in preds_macro],
            "pred_lean_macro": [p["pred_lean"] for p in preds_macro],
            "combined": combined,
            "combined_scored": combined_scored,
            "agreement": agreement,
            "synergy_bonus_applied": synergy_bonus_applied,
            "top_micro": top_micro,
            "top_macro": top_macro,
            "evals": evals,
            "avg_costs": [e.get("avg_cost") for e in evals],
            "profits": [e.get("profit") for e in evals],
            "eligible": eligible,
            "winner_idx": winner_idx,
            "winner_seq": cands[winner_idx] if winner_idx is not None else None,
            "measured_best_idx": measured_best_idx,
            "accuracy": accuracy,
            "accuracy_micro": accuracy_micro,
            "accuracy_macro": accuracy_macro,
            "train_records_micro": train_records_micro,
            "train_records_macro": train_records_macro,
        }


# ------------------------------------------------------------------ the cycle
def run_multi_net_cycle(base_seq, predictor_micro, predictor_macro,
                        micro_scorer, macro_scorer, donor_seq, rng,
                        rounds=4, label="cycleM"):
    """One fat-then-lean cycle with two nets (one per marketplace):
    each round runs a micro tournament (fat yardstick, through the
    MICRO scorer + micro market) then a macro tournament (lean /
    profit yardstick, through the MACRO scorer + macro market).
    The next round starts from the lean champion. Mirrors
    run_two_scorer_cycle with the tournament routed through
    MultiNetTournament. Each net trains on ITS OWN tournament's
    records only (Net_micro on micro, Net_macro on macro).
    Returns per-round records."""
    base = tuple(base_seq)
    tournament = MultiNetTournament(predictor_micro, predictor_macro,
                                    micro_scorer, macro_scorer)
    bank = getattr(predictor_micro, "bank", None)
    records = []
    for rno in range(1, rounds + 1):
        # MICRO: fatten, evaluated by the micro scorer (+ micro market).
        # Stall guard (Claude's, 2026-11-10): same guard as the
        # single-scorer cycle, so the multi-net cycle does not stall
        # when the champion collapses to a single macro.
        micros, micro_gen = micro_candidates_guarded(
            base, donor_seq, rng, k=3, probes=micro_scorer.probes)
        if len(micros) < 3:
            raise RuntimeError(f"round {rno}: only {len(micros)} micro candidates")
        micro = tournament.run(base, micros, "fat", label=f"{label}-r{rno}-micro")
        micro["generation"] = micro_gen
        fat_champ = micro["winner_seq"] if micro["winner_seq"] is not None else base
        # record=False: the fat champion was already recorded in the
        # micro market as a tournament candidate; a second record
        # here would move the micro market one extra step per round.
        fat_eval = micro_scorer.evaluate(fat_champ, label=f"{label}-r{rno}-fat",
                                         record=False)
        # MACRO: lean the fattest champion, evaluated by the macro
        # scorer (profit ranking via its marketplace; banked macro
        # in play).
        macros = macro_candidates(fat_champ, k=3, bank=bank,
                                  stock_macros=STOCK_MACROS)
        if len(macros) == 3:
            macro = tournament.run(fat_champ, macros, "lean",
                                   label=f"{label}-r{rno}-macro")
            lean_champ = macro["winner_seq"] if macro["winner_seq"] is not None else fat_champ
        else:
            macro = None
            lean_champ = fat_champ
        # record=False: the lean champion was already recorded in
        # the macro market as a tournament candidate.
        lean_eval = macro_scorer.evaluate(lean_champ, label=f"{label}-r{rno}-lean",
                                          record=False)
        # The lean champion's profit (from the macro tournament's
        # pricing; None when no macro tournament ran this round).
        lean_profit = None
        lean_avg_cost = None
        if macro is not None and macro["winner_idx"] is not None:
            lean_profit = macro["evals"][macro["winner_idx"]].get("profit")
            lean_avg_cost = macro["evals"][macro["winner_idx"]].get("avg_cost")
        # Train EACH net on ITS OWN tournament's actuals only.
        if hasattr(predictor_micro, "train") and micro["train_records_micro"]:
            pooled = _pooled_actual([e for e in micro["evals"]],
                                    fat_eval["size"])
            predictor_micro.train(micro["train_records_micro"],
                                  round_actual=pooled)
        if macro is not None and hasattr(predictor_macro, "train") \
                and macro["train_records_macro"]:
            pooled = _pooled_actual([e for e in macro["evals"]],
                                    fat_eval["size"])
            predictor_macro.train(macro["train_records_macro"],
                                  round_actual=pooled)
        records.append({
            "round": rno,
            "base_in": base,
            "micro": micro,
            "fat_champ": fat_champ,
            "fat_eval": fat_eval,
            "macro": macro,
            "lean_champ": lean_champ,
            "lean_eval": lean_eval,
            "lean_profit": lean_profit,
            "lean_avg_cost": lean_avg_cost,
            "micro_market_snapshot": (micro_scorer.market.snapshot()
                                      if micro_scorer.market is not None else {}),
            "macro_market_snapshot": (macro_scorer.market.snapshot()
                                      if macro_scorer.market is not None else {}),
        })
        base = lean_champ
    return records
