#!/usr/bin/env python3
"""phys_loop: the shipped loop for the PHYSICS engine (Adrian's go,
2026-11-11: "lets fuckin close it" — give physics the loop machinery
only math has).

Mirrors run_marketplace.py (math's shipped loop) structure for
structure: 6 rounds of micro -> crunch -> macro per seed, rank by
HIGHEST PROFIT through the physics marketplace, bank cap 8, advance
on the macro champion (micro fallback). The physics pieces are reused
via import, not rebuilt:

  - batch generation: mutation.generate_batch (point edit / crossover
    / macro insert), the same generator phys_abc_tournament uses.
  - evaluation + gate: run_engine_p.evaluate_phys (forward+alive AND
    dimensionally consistent AND deriv-resolved on ALL 7 probes).
    The gate is the physics gate; there is no physics macro_gate.
  - size / improves: phys_abc_tournament.phys_complexity_vector and
    dominates (micro improves = size N+L bigger than the base; macro
    improves = Pareto-dominates the fat champion's vector).
  - pricing: phys_marketplace.PhysMarketplace (profit = tournament
    bounty - avg_cost; base 1.0, step 0.2). The priced bounty is the
    TOURNAMENT bounty (phys_bounty: 1.0 gate-pass, +0.5 improving,
    max 1.5), NOT the per-probe phys_bounty (0..7), matching math.
  - banking: run_engine_p.DiversePhysBank (cap 8, prefix PHYS) +
    macro_bank.verify_combo, the same verification the ABC cycle's
    mint() uses on physics probes.

DEVIATIONS from math's loop (deliberate, recorded):
  1. Micro batch is generate_batch, NOT run_macro_bank.batch: the
     brief directs generate_batch. Consequence: micro variants
     cannot directly insert banked macros (batch's "bank" arm does
     that for math). Banked macros reach the next round only through
     the macro champion becoming the base. The bank parameter is
     therefore absent from micro_phase.
  2. Eligibility is gate-only. Math also requires macro_gate (a
     macro firing on >= MACRO_MIN_PROBES probes); physics has no
     macro_gate in its evaluation path — the ABC tournament's
     eligibility is gate-only too.
  3. No held-out readout: physics has no held-out probe builder
     (math's held_out_probes is a math-probe generator).
  4. No prediction accuracy: the loop has no predictor (no net, no
     minimalist/maximalist/random layer — retired, not rebuilt). It
     selects BY the measured rule (highest profit), so "accuracy"
     is not defined here; the ABC run's 0.688 is predictor accuracy
     and is NOT comparable. Gate-pass rates are reported instead.
  5. Eviction is DiversePhysBank's diversity-aware eviction
     (replaceability + punch), NOT math's plain worst-punch
     eviction: the physics bank IS DiversePhysBank (the bank Engine
     P and the ABC cycle use). Cap is still 8.
  6. Crunch verifies with verify_combo on the PHYSICS probes
     (precedent: the ABC cycle's mint() does exactly this). The
     dense criterion (every step fires on a probe) is nearly
     unsatisfiable for long champion prefixes on physics probes —
     see the crunch records' fire_rate values (0.0 throughout the
     run below). Short combos CAN verify (e.g. ('EXPAND_POW',
     'FACTOR', 'ADD_CANCEL') fires 0.571); the champion prefixes
     cannot. If the bank stays 0, that is the reason, reported
     with the numbers rather than hidden.

RECORD vs READ (which moves the market):
  - RECORDS (moves the market): evaluate_phys_mp — every micro and
    macro candidate is recorded exactly once, in order, then priced
    (Engine A record-then-price: a candidate's own usage counts
    toward its own price). This is the loop's own pricing.
  - READS ONLY (never moves the market): phys_complexity_vector
    (size measurement), phys_price_features (lean-champion
    diagnostics), market.snapshot(). Price/usage feature reads are
    the record=False path.

Usage:
  PYTHONHASHSEED=0 python3 phys_loop.py [--rounds 6]
      [--seeds 11,22] [--out phys_loop_results.json]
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

from macro_bank import MAX_COMBO, MIN_COMBO, combo_ok_shape, verify_combo
from moves import MACROS, VOCAB, expand_sequence
from mutation import DONOR_D0, generate_batch
from phys_abc_tournament import (BANK_MIN_FIRE, dominates,
                                 phys_base_for_seed, phys_bounty,
                                 phys_complexity_vector)
from phys_marketplace import PhysMarketplace, phys_price_features
from run_engine_p import (PHYS_ORDER, DiversePhysBank, build_phys7,
                          evaluate_phys)

# Stock macros for the macro phase: every macro in the physics
# vocabulary (MACRO2..MACRO14, definition order), mirroring math's
# STOCK_MACROS (MACRO2..MACRO12). Banked/crunched PHYS* names join
# them at macro time via bank.entries.
PHYS_STOCK_MACROS = tuple(m for m in VOCAB if m in MACROS)

BANK_CAP = 8


# ------------------------------------------------------------------ evaluation


def evaluate_phys_mp(seq, probes, expected, market,
                     base_size=None, base_vec=None, phase="micro"):
    """evaluate_phys + tournament bounty + marketplace pricing.

    `improves` follows the ABC tournament: micro improves = size
    (N+L) strictly bigger than the base; macro improves = the
    candidate's (N, L, D) vector Pareto-dominates the fat
    champion's vector. RECORDS the candidate into the market
    (moves it), then prices it — the loop's own pricing path.
    Returns the eval dict with bounty / avg_cost / profit / total
    attached (plus vector, size, punch, prefix, kills)."""
    assert phase in ("micro", "macro")
    seq = tuple(seq)
    ev = evaluate_phys(seq, probes, expected)
    vec = phys_complexity_vector(seq, probes, expected)
    if phase == "micro":
        improves = (vec[0] + vec[1]) > base_size
    else:
        improves = dominates(vec, base_vec)
    ev["vector"] = vec
    ev["size"] = vec[0] + vec[1]
    # Keep the per-probe physics bounty (0..7) under its own name;
    # "bounty" is the TOURNAMENT bounty that the market prices.
    ev["phys_bounty"] = ev["bounty"]
    ev["bounty"] = phys_bounty(ev["gate"], improves)
    ev["pareto_improves_on_base"] = improves
    market.record(seq)
    ev["avg_cost"] = market.avg_cost(seq)
    ev["profit"] = market.profit(ev["bounty"], seq)
    ev["total"] = market.total(ev["bounty"], seq)
    return ev


def rank_profit(v):
    # Highest profit (bounty - avg_cost) first; ties -> more punch,
    # then fewer items. (The 2026-11-07 profit flip, as in math.)
    return (-v["profit"], -v["punch"], len(v["seq"]))


# ------------------------------------------------------------------ phases


def micro_phase(base, probes, expected, rng, rno, market):
    """Free variants from base (generate_batch: point edit /
    crossover / macro insert), rank eligible gate-passers by
    HIGHEST profit. k = 16 in round 1, else 12 (math's loop)."""
    k = 16 if rno == 1 else 12
    base_vec = phys_complexity_vector(base, probes, expected)
    base_size = base_vec[0] + base_vec[1]
    variants = [evaluate_phys_mp(v.seq, probes, expected, market,
                                 base_size=base_size, phase="micro")
                for v in generate_batch(base, DONOR_D0, rng, k, "base")]
    elig = [v for v in variants if v["gate"]]
    cands = sorted(elig, key=rank_profit)
    champ = cands[0] if cands else None
    return variants, champ


def crunch_phys_micro_champ(micro_champ, probes, bank, rno):
    """Crunch the micro champion's dense prefix into one macro,
    mirroring run_crunch.crunch_micro_champ: the prefix is the
    3rd-largest fired prefix across the 7 probes, capped at
    MAX_COMBO singles; verified with verify_combo on the physics
    probes (fire_rate >= min_fire, >= 2 types, padding <= len//3,
    no kills); banked into the DiversePhysBank via bank.add (which
    returns (name, reason) — clone / known / protected / full are
    reported, not silently dropped). Evicted names (cap) are
    diffed from the bank snapshot, since bank.add does not report
    its victim. Returns a dict describing the crunch (name set
    only if banked)."""
    seq = tuple(micro_champ["seq"])
    ex = expand_sequence(list(seq))
    L = min(micro_champ["prefix"], len(ex), MAX_COMBO)
    if L < MIN_COMBO:
        return {"name": None, "reason": f"prefix too short (L={L})",
                "candidate": None, "fire_rate": None, "punch": None,
                "evicted": []}
    cand = tuple(ex[:L])
    if not combo_ok_shape(cand):
        return {"name": None,
                "reason": "shape rejected (padding/type/length)",
                "candidate": list(cand), "fire_rate": None, "punch": None,
                "evicted": []}
    v = verify_combo(cand, probes)
    if v["kills"] > 0:
        return {"name": None,
                "reason": f"kill in verification ({v['kills']} kills)",
                "candidate": list(cand),
                "fire_rate": round(v["fire_rate"], 2),
                "punch": round(v["punch"], 2), "evicted": []}
    min_fire = v.get("min_fire", BANK_MIN_FIRE)
    if v["fire_rate"] < min_fire:
        return {"name": None,
                "reason": f"fire_rate {v['fire_rate']:.2f} < {min_fire:.2f}",
                "candidate": list(cand),
                "fire_rate": round(v["fire_rate"], 2),
                "punch": round(v["punch"], 2), "evicted": []}
    before = set(bank.entries)
    name, why = bank.add(cand, v["punch"], v["fire_rate"], rno)
    evicted = sorted(before - set(bank.entries))
    if name is None:
        return {"name": None,
                "reason": f"verified but not banked ({why})",
                "candidate": list(cand),
                "fire_rate": round(v["fire_rate"], 2),
                "punch": round(v["punch"], 2), "evicted": evicted}
    return {"name": name, "expansion": list(cand), "expanded_len": len(cand),
            "fire_rate": round(v["fire_rate"], 2),
            "punch": round(v["punch"], 2), "reason": None,
            "evicted": evicted}


def macro_phase(probes, expected, bank, market, fat_champ, fat_vec):
    """Single-macro variants only: one macro item each, stock +
    banked/crunched, rank eligible gate-passers by HIGHEST profit.
    The fat champion's vector is the 'improves' baseline (a macro
    improves iff it Pareto-dominates the fat champion)."""
    names = list(PHYS_STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_phys_mp((name,), probes, expected, market,
                                 base_vec=fat_vec, phase="macro")
                for name in names]
    elig = [v for v in variants if v["gate"]]
    cands = sorted(elig, key=rank_profit)
    champ = cands[0] if cands else None
    # Pareto-best among the eligible, for comparison only (does
    # profit ever pick a different winner than the old lean rule?).
    pareto_best = None
    if elig:
        dom = None
        for e in elig:
            if all(e is o or dominates(e["vector"], o["vector"])
                   for o in elig):
                dom = e
                break
        if dom is not None:
            pareto_best = dom
        else:
            pareto_best = min(
                elig, key=lambda e: (e["vector"][0], e["vector"][1],
                                     e["vector"][2], e["seq"]))
    return variants, champ, pareto_best


# ------------------------------------------------------------------ loop


def run_phys_loop(seed, probes, expected, rounds=6):
    """One shipped-loop run for one seed: 6 rounds micro -> crunch
    -> macro, advance on the macro champion (micro fallback). One
    PhysMarketplace and one DiversePhysBank (cap 8) per run; the
    bank is uninstalled at the end (its PHYS* names leave the
    global MACROS). Returns the run record."""
    market = PhysMarketplace()
    bank = DiversePhysBank(cap=BANK_CAP, prefix="PHYS")
    bank.probes = probes
    rng = random.Random(seed)
    base = phys_base_for_seed(seed, probes, expected)
    base_vec = phys_complexity_vector(base, probes, expected)
    rounds_rec = []
    t0 = time.time()
    try:
        for rno in range(1, rounds + 1):
            # 1. micro (free, rank by highest profit)
            micro_vars, micro_champ = micro_phase(
                base, probes, expected, rng, rno, market)
            if micro_champ is None:
                micro_rec = {"champ": None, "champ_expanded_len": None,
                             "champ_bounty": None, "champ_avg_cost": None,
                             "champ_profit": None, "champ_punch": None,
                             "champ_phys_score": None,
                             "champ_phys_bounty": None, "champ_items": None,
                             "champ_uses_banked": [],
                             "variants": len(micro_vars), "eligible": 0,
                             "eligible_profits": [],
                             "distinct_eligible_profits": []}
                crunch_rec = {"name": None, "reason": "no micro champion",
                              "candidate": None, "fire_rate": None,
                              "punch": None, "evicted": []}
                fat_champ, fat_vec = base, base_vec
            else:
                mseq = tuple(micro_champ["seq"])
                banked_items = [it for it in mseq if it in bank.entries]
                micro_rec = {
                    "champ": list(mseq),
                    "champ_expanded_len": len(expand_sequence(list(mseq))),
                    "champ_bounty": micro_champ["bounty"],
                    "champ_avg_cost": round(micro_champ["avg_cost"], 2),
                    "champ_profit": round(micro_champ["profit"], 2),
                    "champ_punch": micro_champ["punch"],
                    "champ_phys_score": micro_champ["phys_score"],
                    "champ_phys_bounty": micro_champ["phys_bounty"],
                    "champ_items": len(mseq),
                    "champ_uses_banked": banked_items,
                    "variants": len(micro_vars),
                    "eligible": sum(1 for v in micro_vars if v["gate"]),
                    "eligible_profits": sorted(
                        round(v["profit"], 4)
                        for v in micro_vars if v["gate"]),
                    "distinct_eligible_profits": sorted(
                        {round(v["profit"], 4)
                         for v in micro_vars if v["gate"]}),
                }
                # 2. crunch the micro champion's dense prefix
                crunch_rec = crunch_phys_micro_champ(
                    micro_champ, probes, bank, rno)
                fat_champ, fat_vec = mseq, micro_champ["vector"]
            # 3. macro (single macros only, rank by highest profit)
            macro_vars, macro_champ, pareto_best = macro_phase(
                probes, expected, bank, market, fat_champ, fat_vec)
            if macro_champ is None:
                macro_rec = {"champ": None, "champ_expansion": None,
                             "champ_expanded_len": None,
                             "champ_bounty": None, "champ_avg_cost": None,
                             "champ_profit": None, "champ_punch": None,
                             "champ_phys_score": None,
                             "champ_phys_bounty": None,
                             "variants": len(macro_vars), "eligible": 0,
                             "eligible_profits": [],
                             "distinct_eligible_profits": [],
                             "pareto_best": None,
                             "profit_best_differs_from_pareto_best": None}
            else:
                mname = macro_champ["seq"][0]
                macro_rec = {
                    "champ": mname,
                    "champ_expansion": list(expand_sequence([mname])),
                    "champ_expanded_len": len(expand_sequence([mname])),
                    "champ_bounty": macro_champ["bounty"],
                    "champ_avg_cost": round(macro_champ["avg_cost"], 2),
                    "champ_profit": round(macro_champ["profit"], 2),
                    "champ_punch": macro_champ["punch"],
                    "champ_phys_score": macro_champ["phys_score"],
                    "champ_phys_bounty": macro_champ["phys_bounty"],
                    "variants": len(macro_vars),
                    "eligible": sum(1 for v in macro_vars if v["gate"]),
                    "eligible_profits": sorted(
                        round(v["profit"], 4)
                        for v in macro_vars if v["gate"]),
                    "distinct_eligible_profits": sorted(
                        {round(v["profit"], 4)
                         for v in macro_vars if v["gate"]}),
                    "pareto_best": (pareto_best["seq"][0]
                                    if pareto_best is not None else None),
                    "profit_best_differs_from_pareto_best":
                        (macro_champ["seq"] != pareto_best["seq"]
                         if pareto_best is not None else None),
                }
            # 4. advance
            if macro_champ is not None:
                base = (macro_champ["seq"][0],)
                via = "macro"
            elif micro_champ is not None:
                base = tuple(micro_champ["seq"])
                via = "micro-fallback"
            else:
                via = "none"
            base_vec = phys_complexity_vector(base, probes, expected)
            # Diagnostics (READ-ONLY: never move the market).
            lean_champ_seq = (macro_champ["seq"] if macro_champ is not None
                              else fat_champ)
            lean_pf = phys_price_features(lean_champ_seq, market, bank=bank)
            # Saturation check inputs: phys_score / size among this
            # round's gate-passers (both phases pooled).
            passer_scores = sorted(
                {v["phys_score"] for v in micro_vars + macro_vars
                 if v["gate"]})
            passer_sizes = sorted(
                {v["size"] for v in micro_vars + macro_vars if v["gate"]})
            rounds_rec.append({
                "round": rno, "micro": micro_rec, "crunch": crunch_rec,
                "macro": macro_rec, "base_next": list(base),
                "advanced_via": via,
                "passer_phys_scores": passer_scores,
                "passer_sizes": passer_sizes,
                "bank_snapshot": bank.snapshot(),
                "market_snapshot": market.snapshot(),
                "lean_price_features": lean_pf,
            })
        secs = round(time.time() - t0, 1)
        return _summarize(seed, base, rounds_rec, bank, market, secs)
    finally:
        bank.uninstall()


def _summarize(seed, base, rounds_rec, bank, market, secs):
    """Per-seed summary: bank fill, gate rates, lean profits, and
    the profit-degeneracy diagnostics."""
    n_eval = n_gate = 0
    micro_eval = micro_gate = 0
    macro_eval = macro_gate = 0
    passer_scores_all, passer_sizes_all = set(), set()
    elig_micro_profits, elig_macro_profits = [], []
    lean_gate = 0
    lean_profits, micro_champ_profits = [], []
    profit_differs = 0
    profit_differs_n = 0
    banked_names = set()
    evicted_names = []
    advance_counts = {"macro": 0, "micro-fallback": 0, "none": 0}
    for rec in rounds_rec:
        advance_counts[rec["advanced_via"]] += 1
        if rec["micro"]["champ"] is not None:
            micro_champ_profits.append(rec["micro"]["champ_profit"])
        if rec["macro"]["champ"] is not None:
            lean_profits.append(rec["macro"]["champ_profit"])
            if rec["macro"]["champ_phys_score"] == 1.0:
                lean_gate += 1
        if rec["macro"]["profit_best_differs_from_pareto_best"] is not None:
            profit_differs_n += 1
            if rec["macro"]["profit_best_differs_from_pareto_best"]:
                profit_differs += 1
        banked_names |= set(rec["bank_snapshot"])
        evicted_names += rec["crunch"]["evicted"]
        passer_scores_all |= set(rec["passer_phys_scores"])
        passer_sizes_all |= set(rec["passer_sizes"])
        # Gate rates and passer sets are recomputed from the stored
        # eligible counts / profits (the eval dicts themselves are
        # not kept in the records); totals come from variants.
        micro_eval += rec["micro"]["variants"]
        micro_gate += rec["micro"]["eligible"]
        macro_eval += rec["macro"]["variants"]
        macro_gate += rec["macro"]["eligible"]
        elig_micro_profits += rec["micro"]["eligible_profits"]
        elig_macro_profits += rec["macro"]["eligible_profits"]
    n_eval = micro_eval + macro_eval
    n_gate = micro_gate + macro_gate
    final_bank = rounds_rec[-1]["bank_snapshot"] if rounds_rec else {}
    summary = {
        "seed": seed,
        "base": list(base) if isinstance(base, tuple) else base,
        "rounds": len(rounds_rec),
        "bank_cap": BANK_CAP,
        "banked": final_bank,
        "bank_size": len(final_bank),
        "banked_ever": sorted(banked_names),
        "evicted_ever": evicted_names,
        "eviction_fired": len(evicted_names) > 0,
        "gate_pass_rate_all_evals": f"{n_gate}/{n_eval}",
        "micro_gate_pass_rate": f"{micro_gate}/{micro_eval}",
        "macro_gate_pass_rate": f"{macro_gate}/{macro_eval}",
        "distinct_passer_phys_scores": sorted(passer_scores_all),
        "distinct_passer_sizes": sorted(passer_sizes_all),
        "lean_gate_pass": f"{lean_gate}/{len(rounds_rec)}",
        "mean_lean_profit": (round(sum(lean_profits) / len(lean_profits), 4)
                             if lean_profits else None),
        "lean_profits": lean_profits,
        "mean_micro_champ_profit": (
            round(sum(micro_champ_profits) / len(micro_champ_profits), 4)
            if micro_champ_profits else None),
        "micro_champ_profits": micro_champ_profits,
        "advance_counts": advance_counts,
        "eligible_micro_profits": sorted(elig_micro_profits),
        "eligible_macro_profits": sorted(elig_macro_profits),
        "distinct_eligible_micro_profits": sorted(set(elig_micro_profits)),
        "distinct_eligible_macro_profits": sorted(set(elig_macro_profits)),
        "profit_best_differs_from_pareto_best_macro":
            f"{profit_differs}/{profit_differs_n}",
        "final_prices": market.snapshot(),
        "secs": secs,
    }
    return {"seed": seed, "rounds": rounds_rec, "summary": summary}


# ------------------------------------------------------------------ runner


def _serialize_record(rec):
    micro, macro, crunch = rec["micro"], rec["macro"], rec["crunch"]
    return {
        "round": rec["round"],
        "micro": micro,
        "crunch": crunch,
        "macro": macro,
        "base_next": rec["base_next"],
        "advanced_via": rec["advanced_via"],
        "passer_phys_scores": rec["passer_phys_scores"],
        "passer_sizes": rec["passer_sizes"],
        "banked": {k: v for k, v in rec["bank_snapshot"].items()},
        "market_snapshot": rec["market_snapshot"],
        "lean_price_features": rec["lean_price_features"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--out", default="phys_loop_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    probes, expected = build_phys7()
    runs = []
    all_lean_profits, all_micro_profits = [], []
    gate_total = gate_n = 0
    lean_gate_total = lean_gate_n = 0
    banked_all, evicted_all = {}, []
    profit_differs_total = profit_differs_n = 0
    elig_micro_all, elig_macro_all = [], []
    passer_scores_all, passer_sizes_all = set(), set()
    for seed in seeds:
        run = run_phys_loop(seed, probes, expected, rounds=args.rounds)
        s = run["summary"]
        passer_scores_all |= set(s["distinct_passer_phys_scores"])
        passer_sizes_all |= set(s["distinct_passer_sizes"])
        runs.append({"seed": seed,
                     "summary": s,
                     "records": [_serialize_record(r)
                                 for r in run["rounds"]]})
        all_lean_profits += s["lean_profits"]
        all_micro_profits += s["micro_champ_profits"]
        g, n = (int(x) for x in s["gate_pass_rate_all_evals"].split("/"))
        gate_total += g
        gate_n += n
        lg, ln = (int(x) for x in s["lean_gate_pass"].split("/"))
        lean_gate_total += lg
        lean_gate_n += ln
        banked_all.update(s["banked"])
        evicted_all += s["evicted_ever"]
        d, dn = (int(x) for x in
                 s["profit_best_differs_from_pareto_best_macro"].split("/"))
        profit_differs_total += d
        profit_differs_n += dn
        elig_micro_all += s["eligible_micro_profits"]
        elig_macro_all += s["eligible_macro_profits"]
        print(f"seed {seed}: bank={sorted(s['banked'])} "
              f"bank_size={s['bank_size']} "
              f"lean_gate={s['lean_gate_pass']} "
              f"mean_lean_profit={s['mean_lean_profit']} "
              f"gate={s['gate_pass_rate_all_evals']} "
              f"advance={s['advance_counts']} "
              f"({s['secs']}s)", flush=True)
        for rec in run["rounds"]:
            print(f"  round {rec['round']}: micro champ "
                  f"profit={rec['micro']['champ_profit']} "
                  f"bounty={rec['micro']['champ_bounty']} "
                  f"eligible={rec['micro']['eligible']}/"
                  f"{rec['micro']['variants']} "
                  f"| crunch={rec['crunch']['name']} "
                  f"({rec['crunch']['reason']}) "
                  f"fire_rate={rec['crunch']['fire_rate']} "
                  f"| macro champ={rec['macro']['champ']} "
                  f"profit={rec['macro']['champ_profit']} "
                  f"eligible={rec['macro']['eligible']}/"
                  f"{rec['macro']['variants']} "
                  f"via={rec['advanced_via']}", flush=True)
    # Degeneracy verdicts (reported, not hidden).
    all_elig = elig_micro_all + elig_macro_all
    overall = {
        "seeds": seeds,
        "rounds": args.rounds,
        "prediction_accuracy": None,
        "prediction_accuracy_note": (
            "no predictor in the shipped loop (no net): the loop "
            "selects BY the measured rule (highest profit), so "
            "prediction accuracy is not defined. The ABC run's "
            "0.688 is predictor accuracy and is NOT comparable."),
        "banked": banked_all,
        "bank_size": len(banked_all),
        "bank_cap": BANK_CAP,
        "evicted_ever": evicted_all,
        "eviction_fired": len(evicted_all) > 0,
        "gate_pass_rate_all_evals": f"{gate_total}/{gate_n}",
        "lean_gate_pass": f"{lean_gate_total}/{lean_gate_n}",
        "distinct_passer_phys_scores": sorted(passer_scores_all),
        "distinct_passer_sizes": sorted(passer_sizes_all),
        "mean_lean_profit": (round(sum(all_lean_profits)
                                   / len(all_lean_profits), 4)
                             if all_lean_profits else None),
        "lean_profits": all_lean_profits,
        "mean_micro_champ_profit": (
            round(sum(all_micro_profits) / len(all_micro_profits), 4)
            if all_micro_profits else None),
        "micro_champ_profits": all_micro_profits,
        "degeneracy": {
            "eligible_candidates": len(all_elig),
            "distinct_eligible_profits": sorted(set(all_elig)),
            "profit_min": min(all_elig) if all_elig else None,
            "profit_max": max(all_elig) if all_elig else None,
            "profit_range": (round(max(all_elig) - min(all_elig), 4)
                             if all_elig else None),
            "distinct_eligible_micro_profits":
                sorted(set(elig_micro_all)),
            "distinct_eligible_macro_profits":
                sorted(set(elig_macro_all)),
            "profit_discriminates_among_eligible":
                len(set(all_elig)) > 1,
            "all_eligible_profits_negative":
                bool(all_elig) and all(p < 0 for p in all_elig),
            "profit_best_differs_from_pareto_best_macro_rounds":
                f"{profit_differs_total}/{profit_differs_n}",
            "verdict": (
                "profit DOES discriminate among eligible candidates "
                "(distinct profit values exist)"
                if len(set(all_elig)) > 1 else
                "profit is DEGENERATE: every eligible candidate has "
                "the same profit"),
        },
        "saturation": {
            "note": ("gate-pass implies phys_score exactly 1.0, so "
                     "the tournament bounty takes only two values "
                     "among eligible candidates (1.0 / 1.5); profit "
                     "discrimination among same-bounty candidates "
                     "comes entirely from avg_cost."),
        },
        "comparison_vs_phys_abc_marketplace": {
            "source": "phys_abc_marketplace_results.json",
            "abc_marketplace_mean_accuracy": 0.688,
            "abc_marketplace_lean_gate_pass": "8/8",
            "abc_marketplace_banked": {},
            "abc_marketplace_gate_pass_rate": "34/48",
            "note": ("accuracy is NOT comparable (predictor accuracy "
                     "vs no predictor in the loop). Lean-gate and "
                     "bank-fill ARE comparable: same strict all-7 "
                     "physics gate, same DiversePhysBank cap 8."),
        },
    }
    print(f"SUMMARY: {overall}", flush=True)
    out = {"method": {
        "loop": "micro (generate_batch free variants, rank by HIGHEST "
                "profit via PhysMarketplace) -> crunch (micro champion "
                "dense prefix, verify_combo on physics probes, banked "
                "into DiversePhysBank cap 8) -> macro (single-macro "
                "variants only, stock + banked/crunched, rank by "
                "highest profit); advance on macro champ, micro "
                "fallback",
        "gate": "forward+alive AND dimensionally consistent AND "
                "deriv-resolved on ALL 7 physics probes (gate-only "
                "eligibility; no physics macro_gate)",
        "bounty_priced": "tournament bounty (1.0 gate-pass, +0.5 "
                         "improving, max 1.5); per-probe phys_bounty "
                         "(0..7) reported separately, never priced",
        "improves": "micro: size N+L bigger than base; macro: vector "
                    "(N,L,D) Pareto-dominates the fat champion",
        "market": "one PhysMarketplace per seed; evaluation RECORDS "
                  "(moves market), feature reads never do",
        "stock_macros": list(PHYS_STOCK_MACROS),
        "bank": "DiversePhysBank cap 8 prefix PHYS; eviction is "
                "diversity-aware (replaceability + punch), not "
                "worst-punch",
        "rounds": args.rounds, "seeds": seeds,
    }, "runs": runs, "summary": overall}
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
