#!/usr/bin/env python3
"""ABC tournaments, two-scorer variant (tangent run, Adrian's request,
2026-11-10).

Same architecture as abc_tournament.py — one net controls two ABC
tournaments in layer 1, micro (fat yardstick, biggest) then macro
(lean yardstick, fattest -> lean) — but with TWO separate scorers
instead of one shared scorer.

The difference from the single-scorer version:
  - Single-scorer: both tournaments evaluate candidates through the
    one module-level evaluate_candidate() (SAME GATES, shared call).
  - Two-scorer: each tournament has its OWN Scorer instance. The
    micro tournament calls micro_scorer.evaluate(); the macro
    tournament calls macro_scorer.evaluate(). Each Scorer instance
    carries its own state (its own probe dict reference, its own
    evaluation cache, its own eval_count), so the macro scorer does
    NOT reuse the micro scorer's gate evaluation: a candidate the
    micro scorer already evaluated is still a fresh evaluation (cache
    miss, eval_count increment) for the macro scorer. Each scorer can
    be configured independently (own probes, own yardstick label).
  - The yardsticks are unchanged: fat score = size (sequence length
    + summed final node counts over the gate probes), higher = fatter;
    lean = lowest size among gate-passers. The gate is unchanged
    (forward+alive on the same 8 probes). The net is unchanged (one
    EditPolicy, reused from abc_tournament.py via import — the net
    code is NOT duplicated).

Marketplace hook-up (Engine A, Adrian's directive 2026-11-10):
  The MACRO scorer owns a live Marketplace instance (one per run,
  created in MacroScorer.__init__). Macro candidates are priced
  through it (profit = bounty - avg_cost, Engine A ranking), and
  the macro tournament's measured-best is by PROFIT (highest wins;
  ties leaner, then fewer moves) — the same hook-up as the
  single-scorer version. The micro scorer has no market (fat
  yardstick, unchanged). Each scorer's market is independent,
  consistent with the two-scorer separation (the macro scorer's
  market is its own; the micro scorer has none). Recording: every
  evaluate() call records the candidate in the macro market (even
  cache hits), matching the single-scorer tournament's per-candidate
  recording frequency, so the two runs' markets evolve identically
  and the single-vs-two comparison still holds. Profit is always
  recomputed from CURRENT market prices (a cached gate eval never
  carries a stale profit)."""
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from abc_tournament import (StubPredictor, TournamentPredictor,
                            _pooled_actual, actual_distribution,
                            evaluate_candidate, macro_candidates,
                            micro_candidates, micro_candidates_guarded)
from marketplace import Marketplace
from mutation import DONOR_D0
from run_crunch import STOCK_MACROS
from run_design_b import build_probes

GATE_PROBES = ["SYNTH", "SYNTH2", "SYNTH3", "SYNTH4", "SYNTH5",
               "E0", "E1", "E2"]  # the 8 gate probes


# ------------------------------------------------------------------ scorers
class Scorer:
    """One independent scorer instance: gate evaluation + yardstick
    for one tournament.

    State (per instance, never shared):
      - probes: this scorer's probe dict (defaults to the 8 gate
        probes; a scorer may be constructed with its own probe dict).
      - yardstick: "fat" or "lean" (which end of the size scale wins).
      - cache: seq -> evaluation dict, private to this instance.
        A cache hit here does NOT count as a hit in any other scorer.
      - eval_count: number of evaluations actually performed by this
        instance (cache misses). Proves the instance did its own work.
    """

    def __init__(self, probes=None, yardstick="fat", label="scorer",
                 market=None):
        assert yardstick in ("fat", "lean")
        self.probes = probes if probes is not None else build_probes()
        self.yardstick = yardstick
        self.label = label
        self.cache = {}
        self.eval_count = 0
        # Marketplace for profit pricing (macro only; None for micro).
        # A market may be passed in (e.g. pre-seeded for tests) or
        # created by the subclass. Recording happens on EVERY
        # evaluate() call (even cache hits), matching the
        # single-scorer tournament's per-candidate recording, so the
        # two runs' markets evolve identically.
        self.market = market

    def evaluate(self, seq, label="cand", record=True):
        """Evaluate a candidate through THIS scorer only. Cache is
        per-instance: another scorer evaluating the same sequence
        still performs its own evaluation. When this scorer has a
        market (macro) and record=True, the sequence is recorded in
        the market on every call and avg_cost/profit are computed
        fresh from CURRENT prices (a cached gate eval never carries
        a stale profit). The cache saves only the gate evaluation.
        Pass record=False when the sequence was already recorded as
        a tournament candidate (e.g. the lean champion's post-round
        eval): the market then evolves exactly like the single-scorer
        cycle's (one record per candidate per round), so the two runs
        stay identical."""
        seq = tuple(seq)
        hit = self.cache.get(seq)
        if hit is not None:
            res = dict(hit)  # copy; profit recomputed below, cache untouched
        else:
            res = evaluate_candidate(seq, self.probes, label=label)
            self.cache[seq] = res
            self.eval_count += 1
        if self.market is not None:
            if record:
                self.market.record(seq)
            res = dict(res)
            res["avg_cost"] = self.market.avg_cost(seq)
            res["profit"] = self.market.profit(res["total_bounty_6"], seq)
        return res

    def size_of(self, seq):
        """SIZE of a candidate via this scorer = len(seq) + summed
        final node counts over this scorer's gate probes."""
        return self.evaluate(seq)["size"]

    def clear_cache(self):
        """Drop this scorer's cache (does not touch any other scorer)."""
        self.cache = {}


class MicroScorer(Scorer):
    """The micro tournament's scorer: fat yardstick (biggest wins)."""

    def __init__(self, probes=None, label="micro"):
        super().__init__(probes=probes, yardstick="fat", label=label)


class MacroScorer(Scorer):
    """The macro tournament's scorer: lean yardstick (leanest
    gate-passer wins) + Engine A marketplace. Owns a live Marketplace
    (one per run); macro candidates are priced through it and the
    measured-best is by PROFIT (highest wins; ties leaner, then
    fewer moves). A market may be passed in (tests pre-seed it)."""

    def __init__(self, probes=None, label="macro", market=None):
        super().__init__(probes=probes, yardstick="lean", label=label,
                         market=market if market is not None else Marketplace())


# ------------------------------------------------------------------ tournament
class TwoScorerABCTournament:
    """One ABC tournament routed through a single scorer instance.

    Mirrors ABCTournament (abc_tournament.py) exactly — three
    candidates compete, the net predicts BEFORE any candidate is
    evaluated, only gate-passers are eligible, the winner is the
    best PREDICTED score among the eligible, accuracy is 1.0 when
    the net's winner is also the measured-best eligible candidate —
    with the one change that every evaluation goes through
    self.scorer.evaluate() instead of the module-level
    evaluate_candidate()."""

    def __init__(self, predictor, scorer):
        self.predictor = predictor
        self.scorer = scorer
        self.probes = scorer.probes

    def run(self, base_seq, candidates, yardstick, label=""):
        assert yardstick in ("fat", "lean")
        assert yardstick == self.scorer.yardstick, (
            f"scorer {self.scorer.label} is yardstick {self.scorer.yardstick}, "
            f"not {yardstick}")
        assert len(candidates) == 3, "an ABC tournament has exactly 3 candidates"
        base_seq = tuple(base_seq)
        cands = [tuple(c) for c in candidates]
        key = "pred_fat" if yardstick == "fat" else "pred_lean"
        # 1. The net predicts BEFORE any candidate is evaluated.
        reset = getattr(self.predictor, "reset", None)
        if callable(reset):
            reset()
        base_context = None
        if hasattr(self.predictor, "base_context"):
            base_context = self.predictor.base_context(base_seq)
        preds = [self.predictor.predict(c, base_seq, base_context) for c in cands]
        # 2. Evaluate all three through THIS scorer (measurement, after
        #    prediction). Another scorer's cache does not apply here.
        evals = [self.scorer.evaluate(c, label=f"{label}-{i}")
                 for i, c in enumerate(cands)]
        # 3. Eligibility: gate-passers only.
        eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
        # 4. Winner: best PREDICTED score among the eligible (ties -> lowest index).
        winner_idx = None
        if eligible:
            winner_idx = max(eligible, key=lambda i: (preds[i][key], -i))
        # 5. Prediction accuracy: 1.0 if the net's winner is also the
        #    measured-best eligible candidate, else 0.0.
        #    Fat: measured-best = biggest size. Lean: measured-best =
        #    highest PROFIT (Engine A ranking via this scorer's
        #    marketplace), ties leaner (smaller size), then fewer moves.
        measured_best_idx = None
        accuracy = None
        if eligible:
            if yardstick == "fat":
                measured_best_idx = max(eligible, key=lambda i: (evals[i]["size"], -i))
            else:
                measured_best_idx = max(
                    eligible,
                    key=lambda i: (evals[i]["profit"], -evals[i]["size"],
                                   -len(evals[i]["seq"]), -i))
            accuracy = 1.0 if winner_idx == measured_best_idx else 0.0
        # 6. Training records (pstate + actual distribution per candidate).
        train_records = []
        if any(p.get("pstate") is not None for p in preds):
            base_size = self.scorer.size_of(base_seq)
            for p, e in zip(preds, evals):
                ps = p.get("pstate")
                if ps is not None:
                    train_records.append((ps, actual_distribution(e, base_size)))
        return {
            "label": label,
            "yardstick": yardstick,
            "scorer": self.scorer.label,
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
            "accuracy": accuracy,
            "train_records": train_records,
        }


# ------------------------------------------------------------------ the cycle
def run_two_scorer_cycle(base_seq, predictor, micro_scorer, macro_scorer,
                         donor_seq, rng, rounds=4, label="cycle2"):
    """One fat-then-lean cycle with two independent scorers: each round
    runs a micro tournament (fat yardstick, through the MICRO scorer)
    then a macro tournament (lean yardstick, through the MACRO scorer).
    The next round starts from the lean champion. Mirrors
    run_fat_lean_cycle (abc_tournament.py) with the evaluation routed
    through the two scorer instances. Returns per-round records."""
    base = tuple(base_seq)
    micro_t = TwoScorerABCTournament(predictor, micro_scorer)
    macro_t = TwoScorerABCTournament(predictor, macro_scorer)
    bank = getattr(predictor, "bank", None)
    records = []
    for rno in range(1, rounds + 1):
        # MICRO: fatten, evaluated by the micro scorer.
        micros, micro_gen = micro_candidates_guarded(
            base, donor_seq, rng, k=3, probes=micro_scorer.probes)
        if len(micros) < 3:
            raise RuntimeError(f"round {rno}: only {len(micros)} micro candidates")
        micro = micro_t.run(base, micros, "fat", label=f"{label}-r{rno}-micro")
        micro["generation"] = micro_gen
        fat_champ = micro["winner_seq"] if micro["winner_seq"] is not None else base
        fat_eval = micro_scorer.evaluate(fat_champ, label=f"{label}-r{rno}-fat")
        # MACRO: lean the fattest champion, evaluated by the macro scorer
        # (profit ranking via its marketplace; banked macro in play).
        macros = macro_candidates(fat_champ, k=3, bank=bank,
                                  stock_macros=STOCK_MACROS)
        if len(macros) == 3:
            macro = macro_t.run(fat_champ, macros, "lean", label=f"{label}-r{rno}-macro")
            lean_champ = macro["winner_seq"] if macro["winner_seq"] is not None else fat_champ
        else:
            macro = None
            lean_champ = fat_champ
        # record=False: the lean champion was already recorded in the
        # macro market as a tournament candidate; a second record
        # here would move the market one extra step per round and
        # drift the two-scorer run from the single-scorer run.
        lean_eval = macro_scorer.evaluate(lean_champ, label=f"{label}-r{rno}-lean",
                                          record=False)
        # The lean champion's profit (from the macro tournament's
        # pricing; None when no macro tournament ran this round).
        lean_profit = None
        lean_avg_cost = None
        if macro is not None and macro["winner_idx"] is not None:
            lean_profit = macro["evals"][macro["winner_idx"]].get("profit")
            lean_avg_cost = macro["evals"][macro["winner_idx"]].get("avg_cost")
        # Train the net on this round's actuals.
        train_records = list(micro["train_records"])
        if macro is not None:
            train_records.extend(macro["train_records"])
        if hasattr(predictor, "train") and train_records:
            pooled = _pooled_actual([e for e in micro["evals"]] +
                                    ([e for e in macro["evals"]] if macro else []),
                                    fat_eval["size"])
            predictor.train(train_records, round_actual=pooled)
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
            "market_snapshot": (macro_scorer.market.snapshot()
                                if macro_scorer.market is not None else {}),
        })
        base = lean_champ
    return records


def compare_to_single_scorer(two_scorer_runs, single_path):
    """Compare two-scorer cycle records against the single-scorer
    results JSON (same seeds, same rounds). Returns a dict with
    per-round fat/lean size matches and a summary. Missing or
    unreadable single-scorer file -> {'compared': False, ...}."""
    out = {"compared": False, "single_path": single_path, "rounds": []}
    try:
        import json
        with open(single_path) as f:
            single = json.load(f)
    except (OSError, ValueError) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    single_runs = {r["seed"]: r for r in single.get("runs", [])}
    out["compared"] = True
    n_match = 0
    n_total = 0
    for run in two_scorer_runs:
        srun = single_runs.get(run["seed"])
        if srun is None:
            continue
        srecs = {rec["round"]: rec for rec in srun["records"]}
        for rec in run["records"]:
            srec = srecs.get(rec["round"])
            if srec is None:
                continue
            n_total += 1
            fat_match = (rec["fat_size"] == srec["fat_size"] and
                         list(rec["fat_champ"]) == list(srec["fat_champ"]))
            lean_match = (rec["lean_size"] == srec["lean_size"] and
                          list(rec["lean_champ"]) == list(srec["lean_champ"]))
            if fat_match and lean_match:
                n_match += 1
            out["rounds"].append({
                "seed": run["seed"],
                "round": rec["round"],
                "fat_size_two": rec["fat_size"],
                "fat_size_one": srec["fat_size"],
                "fat_champ_match": fat_match,
                "lean_size_two": rec["lean_size"],
                "lean_size_one": srec["lean_size"],
                "lean_champ_match": lean_match,
            })
    out["summary"] = {
        "rounds_compared": n_total,
        "rounds_identical": n_match,
        "identical": bool(n_total and n_match == n_total),
    }
    return out
