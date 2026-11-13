#!/usr/bin/env python3
"""calc_loop_v2: the CALCULUS loop v2 (Adrian's go, 2026-11-11:
"tell your agents to go for it, tell them, if they see a way.
make it happen").

Fixes the three measured v1 failures (calc_loop.py /
calc_loop_results.json — bank 0/8 both seeds, crunch 0/12,
macro gate 0/12, mean micro profit -14.81/-8.85):

  FIX 1 — Crunch SHORT combos, not the champion's long prefix.
    v1 took exactly one candidate: the champion's expanded prefix
    capped at MAX_COMBO (L=12-14), which verified at fire_rate 0.0
    on every live round. v2 enumerates, from the micro champion
    AND every eligible micro variant:
      tier A: short prefixes, L=3..7, plus the v1 long candidate
              and the champion's per-probe fired prefixes;
      tier B: sliding windows (contiguous short sub-sequences) of
              the expanded sequences, L=3..7 on the champion,
              L=3..4 on the other variants.
    Candidates are verified with the UNCHANGED verify_combo bar
    (kills==0, fire_rate >= the combo's own min_fire) and banked
    best-punch-first, up to 2 per round (mint's take=2).
    MEASURED (prototype, round-1 batches, both seeds): tier A
    alone still fires 0/76 short prefixes — a short prefix of a
    CHAMP22-lineage sequence is dense on only 1/7 probes, below
    the 0.5 floor. Tier B is what banks: 11 passers per round-1
    batch, best punch 0.86 at fire_rate 0.29 (2/7 probes), e.g.
    (ADD_CANCEL, EXPAND_POW, DERIV_LIFT) and
    (DERIV_MERGE, DERIV_EXPAND, EXPAND_POW). So Fix 1 as literally
    specified (shorter prefixes) does NOT unblock the bank; the
    window tier (Fix 1b, same "short combos" idea, contiguous
    sub-sequences instead of prefixes) does. Both tiers are kept
    and the distinction is reported, not hidden.
    CAVEAT, stated plainly: the banked windows are WEAK entries —
    fire_rate 0.14-0.29, punch 0.43-0.86 — against Engine E's
    CALC1 (fire_rate 1.0, punch 3.0). They pass the pre-existing
    new-move min_fire floor (1/7 for combos containing a Batch 2/3
    single; macro_bank.min_fire_for, reused, NOT lowered), so the
    bar is unchanged — but the bank fills with 1-2-probe firers,
    not with CALC1-grade combos. Bank fill is real; bank QUALITY
    is the open item.

  FIX 2 — Record FEWER evaluations into the market.
    v1 recorded EVERY evaluated variant (record-then-price):
    ~29 variant-records/round, ~160/seed, each recording every
    item of a 12-27-item sequence — prices inflated ~+5/round
    (MACRO3 hit 54.8) and selection became price-avoidance.
    v2 rule (documented, counted): evaluation NEVER records.
    evaluate_calc_v2 reads prices only (market.avg_cost /
    market.profit — pure reads, same as the calc_price_features
    path, which is also never recorded through). AFTER ranking,
    exactly ONE record is made per phase: the phase champion's
    sequence — micro champion always (1/round), macro champion
    only if one exists (0/round while no single macro passes the
    gate). Total: 1-2 variant-records/round vs v1's 29.
    Ranking therefore uses the market state ENTERING the round,
    and a candidate's own usage never inflates its own price.
    The champion's reported profit is its ranking-time profit.

  FIX 3 — Rescale the bounty ABOVE the 1.5 cap.
    v1 bounty maxed at 1.5 while avg_cost climbed past 2.4-3.0,
    so every lean profit was negative and profit could not rank.
    v2: BOUNTY_SCALE = 7.0 — one unit per CALC probe (the gate
    spans 7 probes; the v1 scale treated the whole 7-probe gate
    as one probe). bounty_v2 = 7.0 * calc_bounty(...): 7.0 for a
    gate pass, 10.5 for a gate pass that improves on the base,
    0.0 otherwise. ONLY the bounty NUMBER rescales; the GATE is
    identical (same evaluate_calc_candidate gate_pass, same
    eligibility) — proven in test_calc_loop_v2.py (t4), where
    every sequence's gate verdict is identical under v1 and v2
    and Engine E's old base / MACRO13 / MACRO14 still fail.

  WHAT v2 DOES NOT CHANGE (constraints from the brief):
    - calc_loop.py, calc_mutation.py, calc_marketplace.py and all
      other existing files are untouched; v2 reuses them via
      import (CALC_STOCK_MACROS, rank_calc_profit from calc_loop;
      calc_generate_batch from calc_mutation; CalcMarketplace
      from calc_marketplace; the gate/bounty/evaluator from
      calc_abc_tournament; DiverseCalcBank / build_calc7 from
      run_engine_e; verify_combo / combo_ok_shape from
      macro_bank).
    - The macro phase is still single-macro variants only
      (stock + banked). No stock macro passes the strict gate and
      no banked window combo passes it alone either (verified in
      the prototype: every banked window fails the gate), so the
      macro champion is STILL expected to be None and advance
      still goes via micro-fallback. That is reported, not fixed
      by weakening anything: a single item that alone passes all
      7 CALC probes + deriv resolution does not exist in the
      current vocabulary, and inventing one is out of scope.
    - No ABC three-net layer, no prediction machine, no shape
      engines B/C, no simplification D, no NX, no fit-back gate.

Usage: CALC_LOOP_V2_SEEDS=11,22 CALC_LOOP_V2_ROUNDS=6 python3 calc_loop_v2.py
Defaults: seeds 11,22; 6 rounds. Writes calc_loop_v2_results.json.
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

os.environ.setdefault("PYTHONHASHSEED", "0")

from calc_abc_tournament import (BANK_MIN_FIRE, CHAMP22, calc_bounty,
                                 calc_complexity_vector,
                                 evaluate_calc_candidate)
from calc_loop import CALC_STOCK_MACROS, rank_calc_profit
from calc_marketplace import CalcMarketplace
from calc_mutation import calc_generate_batch
from macro_bank import (MAX_COMBO, MIN_COMBO, combo_ok_shape,
                        verify_combo)
from moves import expand_sequence
from run_engine_e import CALC_ORDER, DiverseCalcBank, build_calc7

N_ROUNDS = int(os.environ.get("CALC_LOOP_V2_ROUNDS", 6))
SEEDS = [int(s) for s in os.environ.get("CALC_LOOP_V2_SEEDS", "11,22").split(",")]
RESULTS = os.path.join(HERE, "calc_loop_v2_results.json")
V1_RESULTS = os.path.join(HERE, "calc_loop_results.json")

# FIX 3: one bounty unit per CALC probe (7 probes in the gate).
BOUNTY_SCALE = 7.0
# FIX 1: bank at most this many crunched combos per round (mint's take=2).
MAX_BANK_PER_ROUND = 2
# FIX 1 tiers: short-prefix lengths and window lengths tried.
SHORT_PREFIX_MAX = 7
CHAMP_WINDOW_MAX = 7
OTHER_WINDOW_MAX = 4
BASE = CHAMP22


def calc_bounty_v2(gate_pass, improves):
    """FIX 3: the v1 bounty (1.0 gate pass, +0.5 improving, max 1.5)
    rescaled by BOUNTY_SCALE=7 (one unit per CALC probe): 7.0 /
    10.5 / 0.0. The gate itself is untouched — only this number
    rescales, and it is used for profit ranking only."""
    return BOUNTY_SCALE * calc_bounty(gate_pass, improves)


def evaluate_calc_v2(seq, probes, market, base_seq, lean=False):
    """FIX 2: evaluate WITHOUT recording. Prices are pure reads
    (market.avg_cost / market.profit), so evaluating a variant
    never moves the market — the same record=False property the
    calc_price_features path already has. Bounty is the rescaled
    v2 bounty; bounty_v1 is kept alongside for comparison.
    Eligibility (gate_pass) is the UNCHANGED strict gate from
    evaluate_calc_candidate."""
    seq = tuple(seq)
    ev = evaluate_calc_candidate(seq, base_seq, probes)
    ev["avg_cost"] = market.avg_cost(seq)
    base_vec = calc_complexity_vector(tuple(base_seq), probes)
    if lean:
        improves = ev["pareto_improves_on_base"]
    else:
        improves = ev["size"] > base_vec[0]
    ev["bounty_v1"] = calc_bounty(ev["gate_pass"], improves)
    ev["bounty"] = calc_bounty_v2(ev["gate_pass"], improves)
    ev["profit"] = market.profit(ev["bounty"], seq)
    ev["profit_v1"] = market.profit(ev["bounty_v1"], seq)
    ev["total"] = market.total(ev["bounty"], seq)
    return ev


def micro_phase_v2(base, probes, rng, rno, bank, market):
    """FIX 2 micro phase: generate the batch, evaluate every variant
    WITHOUT recording, rank eligible variants by HIGHEST PROFIT
    (v2 bounty), then record ONLY the champion — one
    market.record() call. Returns (variants, champ, n_recorded)."""
    k = 16 if rno == 1 else 12
    variants = [evaluate_calc_v2(s, probes, market, base)
                for s in calc_generate_batch(base, rng, k, bank)]
    elig = [v for v in variants if v["gate_pass"]]
    cands = sorted(elig, key=rank_calc_profit)
    champ = cands[0] if cands else None
    n_recorded = 0
    if champ is not None:
        market.record(tuple(champ["seq"]))
        n_recorded = 1
    return variants, champ, n_recorded


def crunch_candidates_v2(micro_champ, micro_variants):
    """FIX 1 candidate enumeration. Tier A: short prefixes
    (L=MIN_COMBO..SHORT_PREFIX_MAX) of the champion and of every
    eligible variant, plus the champion's v1 long candidate and
    its per-probe fired prefixes. Tier B: sliding windows
    (contiguous short sub-sequences) of the expanded sequences —
    L=3..CHAMP_WINDOW_MAX on the champion, L=3..OTHER_WINDOW_MAX
    on the other variants. Deduped, shape-checked, in a fixed
    deterministic order (tier A first, then tier B)."""
    seen = set()
    cands = []

    def add(c):
        c = tuple(c)
        if c not in seen and combo_ok_shape(c):
            seen.add(c)
            cands.append(c)

    champ_seq = tuple(micro_champ["seq"])
    ex = expand_sequence(list(champ_seq))
    # Tier A, champion: short prefixes.
    for L in range(MIN_COMBO,
                   min(micro_champ["prefix"], len(ex),
                       SHORT_PREFIX_MAX) + 1):
        add(ex[:L])
    # Tier A, champion: the v1 long candidate (kept for continuity).
    L1 = min(micro_champ["prefix"], len(ex), MAX_COMBO)
    if L1 >= MIN_COMBO:
        add(ex[:L1])
    # Tier A, champion: per-probe fired prefixes.
    for p in CALC_ORDER:
        Lp = micro_champ.get("per", {}).get(p, {}).get("prefix")
        if Lp is not None and Lp >= MIN_COMBO:
            add(ex[:min(Lp, len(ex))])
    # Tier A, other eligible variants: short prefixes.
    for v in micro_variants:
        if tuple(v["seq"]) == champ_seq:
            continue
        exv = expand_sequence(list(v["seq"]))
        for L in range(MIN_COMBO,
                       min(v["prefix"], len(exv), SHORT_PREFIX_MAX) + 1):
            add(exv[:L])
    # Tier B, champion: sliding windows.
    for L in range(MIN_COMBO, CHAMP_WINDOW_MAX + 1):
        for i in range(len(ex) - L + 1):
            add(ex[i:i + L])
    # Tier B, other eligible variants: short sliding windows.
    for v in micro_variants:
        if tuple(v["seq"]) == champ_seq:
            continue
        exv = expand_sequence(list(v["seq"]))
        for L in range(MIN_COMBO, OTHER_WINDOW_MAX + 1):
            for i in range(len(exv) - L + 1):
                add(exv[i:i + L])
    return cands


def crunch_calc_champ_v2(micro_champ, micro_variants, probes, bank, rno,
                         max_bank=MAX_BANK_PER_ROUND):
    """FIX 1 crunch. Verifies every enumerated candidate with the
    UNCHANGED verify_combo bar (kills==0, fire_rate >= the combo's
    own min_fire), sorts passers best-punch-first, and banks up to
    max_bank of them (bank.add handles known/clone/cap). Returns a
    dict describing the crunch: names banked (possibly empty),
    counts tried/passed, and the best passer."""
    cands = crunch_candidates_v2(micro_champ, micro_variants)
    passed = []
    for c in cands:
        v = verify_combo(c, probes)
        if v["kills"] == 0 and v["fire_rate"] >= v["min_fire"]:
            passed.append((v["punch"], v["fire_rate"], c, v))
    passed.sort(key=lambda t: (-t[0], -t[1], len(t[2]), t[2]))
    names = []
    attempts = []
    for punch, fr, c, v in passed:
        if len(names) >= max_bank:
            break
        res = bank.add(c, v["punch"], v["fire_rate"], rno)
        name = res[0] if isinstance(res, tuple) else res
        attempts.append({"combo": list(c),
                         "fire_rate": round(fr, 3),
                         "punch": round(punch, 3),
                         "banked_as": name})
        if name is not None:
            names.append(name)
    best = None
    if passed:
        best = {"combo": list(passed[0][2]),
                "fire_rate": round(passed[0][1], 3),
                "punch": round(passed[0][0], 3)}
    return {"names": names, "name": names[0] if names else None,
            "tried": len(cands), "passed": len(passed),
            "best": best, "attempts": attempts,
            "reason": (None if names else
                       ("no passer" if not passed else
                        "passers not banked (known/clone/cap)"))}


def macro_phase_v2(probes, bank, market, base_seq):
    """FIX 2 macro phase: single-macro variants only (stock +
    banked), evaluated WITHOUT recording, ranked by HIGHEST PROFIT
    (v2 bounty, lean sense). The macro champion — if one exists —
    is recorded once; with no gate-passer, nothing is recorded.
    Returns (variants, champ, profit_best, n_recorded)."""
    names = list(CALC_STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_calc_v2((name,), probes, market, base_seq,
                                 lean=True)
                for name in names]
    elig = [v for v in variants if v["gate_pass"]]
    cands = sorted(elig, key=rank_calc_profit)
    champ = cands[0] if cands else None
    ranked_all = sorted(variants, key=rank_calc_profit)
    profit_best = ranked_all[0] if ranked_all else None
    n_recorded = 0
    if champ is not None:
        market.record(tuple(champ["seq"]))
        n_recorded = 1
    return variants, champ, profit_best, n_recorded


def run_calc_loop_v2(seed, rounds=N_ROUNDS, probes=None):
    """One v2 shipped-loop run for one seed. Returns (records,
    summary). The bank/market live for the whole run; the bank is
    uninstalled on exit (try/finally)."""
    if probes is None:
        probes = build_calc7()
    market = CalcMarketplace()
    bank = DiverseCalcBank(cap=8, prefix="CALC")
    bank.probes = probes
    rng = random.Random(seed)
    base = tuple(BASE)
    records = []
    t0 = time.time()
    try:
        for rno in range(1, rounds + 1):
            usage_before = sum(market.usage.values())
            # 1. micro (free, rank by highest v2 profit; record champ only)
            micro_vars, micro_champ, n_rec_micro = micro_phase_v2(
                base, probes, rng, rno, bank, market)
            if micro_champ is None:
                micro_rec = {"champ": None, "champ_bounty": None,
                             "champ_bounty_v1": None,
                             "champ_avg_cost": None, "champ_profit": None,
                             "champ_profit_v1": None,
                             "champ_calc_score": None, "champ_items": None,
                             "variants": len(micro_vars), "eligible": 0,
                             "profit_min": None, "profit_max": None,
                             "profit_mean": None, "profit_positive": 0,
                             "profit_mean_v1": None}
                crunch_rec = {"names": [], "name": None, "tried": 0,
                              "passed": 0, "best": None, "attempts": [],
                              "reason": "no micro champion"}
                elig_sorted = []
            else:
                mseq = tuple(micro_champ["seq"])
                profits = [v["profit"] for v in micro_vars]
                profits_v1 = [v["profit_v1"] for v in micro_vars]
                micro_rec = {
                    "champ": list(mseq),
                    "champ_expanded_len": len(expand_sequence(list(mseq))),
                    "champ_bounty": micro_champ["bounty"],
                    "champ_bounty_v1": micro_champ["bounty_v1"],
                    "champ_avg_cost": round(micro_champ["avg_cost"], 3),
                    "champ_profit": round(micro_champ["profit"], 3),
                    "champ_profit_v1": round(micro_champ["profit_v1"], 3),
                    "champ_calc_score": round(micro_champ["calc_score"], 3),
                    "champ_items": len(mseq),
                    "variants": len(micro_vars),
                    "eligible": sum(1 for v in micro_vars if v["gate_pass"]),
                    "profit_min": round(min(profits), 3),
                    "profit_max": round(max(profits), 3),
                    "profit_mean": round(sum(profits) / len(profits), 3),
                    "profit_positive": sum(1 for p in profits if p > 0),
                    "profit_mean_v1": round(sum(profits_v1) / len(profits_v1), 3),
                }
                # 2. crunch short combos (champion + all eligible variants)
                elig_sorted = sorted(
                    [v for v in micro_vars if v["gate_pass"]],
                    key=rank_calc_profit)
                crunch_rec = crunch_calc_champ_v2(
                    micro_champ, elig_sorted, probes, bank, rno)
            # 3. macro (single macros only, rank by highest v2 profit)
            macro_base = (tuple(micro_champ["seq"]) if micro_champ is not None
                          else base)
            macro_vars, macro_champ, profit_best, n_rec_macro = macro_phase_v2(
                probes, bank, market, macro_base)
            macro_profits = [v["profit"] for v in macro_vars]
            macro_profits_v1 = [v["profit_v1"] for v in macro_vars]
            if macro_champ is None:
                macro_rec = {"champ": None, "champ_bounty": None,
                             "champ_avg_cost": None, "champ_profit": None,
                             "champ_calc_score": None,
                             "variants": len(macro_vars),
                             "eligible": 0,
                             "profit_min": round(min(macro_profits), 3),
                             "profit_max": round(max(macro_profits), 3),
                             "profit_mean": round(sum(macro_profits) / len(macro_profits), 3),
                             "profit_positive": sum(1 for p in macro_profits if p > 0),
                             "profit_mean_v1": round(sum(macro_profits_v1) / len(macro_profits_v1), 3)}
            else:
                mname = macro_champ["seq"][0]
                macro_rec = {"champ": mname,
                             "champ_expansion": list(expand_sequence([mname])),
                             "champ_expanded_len": len(expand_sequence([mname])),
                             "champ_bounty": macro_champ["bounty"],
                             "champ_avg_cost": round(macro_champ["avg_cost"], 3),
                             "champ_profit": round(macro_champ["profit"], 3),
                             "champ_calc_score": round(macro_champ["calc_score"], 3),
                             "variants": len(macro_vars),
                             "eligible": sum(1 for v in macro_vars if v["gate_pass"]),
                             "profit_min": round(min(macro_profits), 3),
                             "profit_max": round(max(macro_profits), 3),
                             "profit_mean": round(sum(macro_profits) / len(macro_profits), 3),
                             "profit_positive": sum(1 for p in macro_profits if p > 0),
                             "profit_mean_v1": round(sum(macro_profits_v1) / len(macro_profits_v1), 3)}
            profit_best_rec = None
            if profit_best is not None:
                profit_best_rec = {"name": profit_best["seq"][0],
                                   "profit": round(profit_best["profit"], 3),
                                   "avg_cost": round(profit_best["avg_cost"], 3),
                                   "bounty": profit_best["bounty"],
                                   "gate_pass": bool(profit_best["gate_pass"])}
            # 4. advance
            if macro_champ is not None:
                base = (macro_champ["seq"][0],)
                via = "macro"
            elif micro_champ is not None:
                base = tuple(micro_champ["seq"])
                via = "micro-fallback"
            else:
                via = "none"
            n_recorded = n_rec_micro + n_rec_macro
            item_uses = sum(market.usage.values()) - usage_before
            records.append({"round": rno, "micro": micro_rec,
                            "crunch": crunch_rec, "macro": macro_rec,
                            "macro_profit_best": profit_best_rec,
                            "n_banked": len(bank.entries),
                            "bank_snapshot": bank.snapshot(),
                            "recordings_this_round": n_recorded,
                            "item_uses_this_round": item_uses,
                            "base_next": list(base), "advanced_via": via})
        secs = round(time.time() - t0, 1)
        micro_means = [r["micro"]["profit_mean"] for r in records
                       if r["micro"]["profit_mean"] is not None]
        micro_means_v1 = [r["micro"]["profit_mean_v1"] for r in records
                          if r["micro"]["profit_mean_v1"] is not None]
        macro_means = [r["macro"]["profit_mean"] for r in records
                       if r["macro"]["profit_mean"] is not None]
        macro_means_v1 = [r["macro"]["profit_mean_v1"] for r in records
                          if r["macro"]["profit_mean_v1"] is not None]
        champ_scores = [r["micro"]["champ_calc_score"] for r in records
                        if r["micro"]["champ_calc_score"] is not None]
        summary = {
            "seed": seed,
            "base": "CHAMP22",
            "rounds": rounds,
            "banked": {k: v for k, v in records[-1]["bank_snapshot"].items()},
            "n_banked": records[-1]["n_banked"],
            "micro_gate_pass": (
                f"{sum(r['micro']['eligible'] for r in records)}/"
                f"{sum(r['micro']['variants'] for r in records)}"),
            "micro_gate_rate": round(
                sum(r["micro"]["eligible"] for r in records)
                / max(1, sum(r["micro"]["variants"] for r in records)), 3),
            "macro_gate_pass_rounds": (
                f"{sum(1 for r in records if r['macro']['champ'] is not None)}/"
                f"{len(records)}"),
            "macro_gate_pass_variants": (
                f"{sum(r['macro']['eligible'] for r in records)}/"
                f"{sum(r['macro']['variants'] for r in records)}"),
            "advanced_via_macro": sum(1 for r in records
                                      if r["advanced_via"] == "macro"),
            "advanced_via_micro": sum(1 for r in records
                                      if r["advanced_via"] == "micro-fallback"),
            "mean_micro_profit": (round(sum(micro_means) / len(micro_means), 3)
                                  if micro_means else None),
            "mean_micro_profit_v1scale": (round(sum(micro_means_v1) / len(micro_means_v1), 3)
                                          if micro_means_v1 else None),
            "mean_macro_profit": (round(sum(macro_means) / len(macro_means), 3)
                                  if macro_means else None),
            "mean_macro_profit_v1scale": (round(sum(macro_means_v1) / len(macro_means_v1), 3)
                                          if macro_means_v1 else None),
            "mean_champ_calc_score": (round(sum(champ_scores) / len(champ_scores), 3)
                                      if champ_scores else None),
            "crunch_fired_rounds": (
                f"{sum(1 for r in records if r['crunch']['names'])}/"
                f"{len(records)}"),
            "recordings_per_round": [r["recordings_this_round"] for r in records],
            "total_recordings": sum(r["recordings_this_round"] for r in records),
            "mean_recordings_per_round": round(
                sum(r["recordings_this_round"] for r in records) / len(records), 3),
            "total_item_uses": sum(r["item_uses_this_round"] for r in records),
            "mean_item_uses_per_round": round(
                sum(r["item_uses_this_round"] for r in records) / len(records), 3),
            "final_prices": market.snapshot(),
            "max_price": max(market.snapshot().values()) if market.snapshot() else None,
            "secs": secs,
        }
        return records, summary
    finally:
        bank.uninstall()


def _v1_comparison(summaries):
    """Comparison vs the v1 loop run (calc_loop_results.json), read
    live when present; falls back to the documented v1 numbers."""
    v1 = {"n_banked": 0, "mean_micro_profit": None,
          "mean_macro_profit": None, "micro_gate_pass": None,
          "macro_gate_pass_rounds": "0/6", "recordings_per_round": 29,
          "max_price": None}
    try:
        with open(V1_RESULTS) as f:
            data = json.load(f)
        runs = data.get("runs", [])
        if runs:
            v1["n_banked"] = max(r["summary"]["n_banked"] for r in runs)
            v1["mean_micro_profit"] = round(
                sum(r["summary"]["mean_micro_profit"] for r in runs) / len(runs), 3)
            v1["mean_macro_profit"] = round(
                sum(r["summary"]["mean_macro_profit"] for r in runs) / len(runs), 3)
            v1["micro_gate_pass"] = "+".join(
                r["summary"]["micro_gate_pass"] for r in runs)
            v1["macro_gate_pass_rounds"] = "+".join(
                r["summary"]["macro_gate_pass_rounds"] for r in runs)
            v1["recordings_per_round"] = 29  # 16+13 round 1, 12+13 after
            v1["max_price"] = max(
                max(r["summary"]["final_prices"].values()) for r in runs
                if r["summary"]["final_prices"])
    except Exception as e:  # noqa: BLE001 — comparison is best-effort
        v1["note"] = f"v1 file unreadable ({e}); fallback numbers used"
    v2 = {"n_banked": [s["n_banked"] for s in summaries],
          "mean_micro_profit": round(
              sum(s["mean_micro_profit"] for s in summaries) / len(summaries), 3),
          "mean_macro_profit": round(
              sum(s["mean_macro_profit"] for s in summaries) / len(summaries), 3),
          "micro_gate_pass": "+".join(s["micro_gate_pass"] for s in summaries),
          "macro_gate_pass_rounds": "+".join(
              s["macro_gate_pass_rounds"] for s in summaries),
          "mean_recordings_per_round": round(
              sum(s["mean_recordings_per_round"] for s in summaries)
              / len(summaries), 3),
          "max_price": max(s["max_price"] for s in summaries
                           if s["max_price"] is not None)}
    return {"v1": v1, "v2": v2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=N_ROUNDS)
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--out", default="calc_loop_v2_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    probes = build_calc7()
    runs = []
    for seed in seeds:
        records, summary = run_calc_loop_v2(seed, rounds=args.rounds,
                                            probes=probes)
        runs.append({"seed": seed, "summary": summary, "records": records})
        print(f"seed {seed}: bank={summary['n_banked']} "
              f"micro_gate={summary['micro_gate_pass']} "
              f"macro_champ_rounds={summary['macro_gate_pass_rounds']} "
              f"via_macro={summary['advanced_via_macro']} "
              f"via_micro={summary['advanced_via_micro']} "
              f"mean_micro_profit={summary['mean_micro_profit']} "
              f"(v1scale {summary['mean_micro_profit_v1scale']}) "
              f"mean_macro_profit={summary['mean_macro_profit']} "
              f"recordings/round={summary['mean_recordings_per_round']} "
              f"max_price={summary['max_price']} "
              f"({summary['secs']}s)", flush=True)
        for rec in records:
            print(f"  r{rec['round']}: micro champ profit="
                  f"{rec['micro']['champ_profit']} "
                  f"eligible={rec['micro']['eligible']}/{rec['micro']['variants']} "
                  f"| crunch={rec['crunch']['names'] or rec['crunch']['reason']} "
                  f"(tried {rec['crunch']['tried']}, passed "
                  f"{rec['crunch']['passed']}) "
                  f"| macro champ={rec['macro']['champ']} "
                  f"profit_best={rec['macro_profit_best']} "
                  f"| bank={rec['n_banked']} "
                  f"recordings={rec['recordings_this_round']} "
                  f"via={rec['advanced_via']}",
                  flush=True)
    comp = _v1_comparison([r["summary"] for r in runs])
    out = {"method": {
        "rule": "v2 shipped loop: micro (free variants, HIGHEST v2 "
                "profit, record champion only) -> crunch (bank short "
                "combos: short prefixes + sliding windows, best "
                "punch first, max 2/round) -> macro (single-macro "
                "variants only, stock + banked, HIGHEST v2 profit, "
                "record champion only if one exists). Champion must "
                "pass the strict calculus gate.",
        "fix1": "crunch enumerates short prefixes (L=3..7, champ + "
                "every eligible variant, plus the v1 long candidate "
                "and per-probe fired prefixes) AND sliding windows "
                "(L=3..7 champ, L=3..4 others); verified with the "
                "unchanged verify_combo bar; banked best-punch-first, "
                "max 2/round. Measured: short prefixes alone fire "
                "0/76 on round-1 batches; windows are what banks "
                "(11 passers/round-1 batch, best punch 0.86).",
        "fix2": "evaluation NEVER records (pure price reads only). "
                "Only phase champions are recorded: micro champion "
                "1/round, macro champion 1/round if one exists — "
                "1-2 variant-records/round vs v1's 29. Ranking uses "
                "the market state entering the round.",
        "fix3": "bounty rescaled by BOUNTY_SCALE=7.0 (one unit per "
                "CALC probe): gate pass 7.0, improving 10.5, else "
                "0.0. Only the bounty NUMBER rescales; the gate "
                "(7 CALC probes + deriv resolution) is unchanged.",
        "market": "CalcMarketplace: base price 1.0, PRICE_STEP 0.2, "
                  "profit = bounty - avg_cost; one live market per "
                  "seed run. No price-feature reads are made "
                  "anywhere in this loop.",
        "gate": "strict calculus gate reused from "
                "calc_abc_tournament.py: forward+alive on all 7 "
                "CALC probes AND every Deriv resolved (deriv check "
                "first). Not weakened; verified identical to v1 in "
                "test_calc_loop_v2.py.",
        "bounty": "calculus bounty v2: 7.0 gate pass, +3.5 improving "
                  "on base (micro: more final nodes; macro: "
                  "Pareto-dominating the micro champion). Max 10.5.",
        "base": "CHAMP22",
        "rounds": args.rounds, "seeds": seeds,
        "bank": "DiverseCalcBank cap 8, prefix CALC; eviction is "
                "diversity-aware (DiverseCalcBank.add), not pure "
                "worst-punch.",
        "macro_phase_note": "no stock macro passes the strict gate "
                            "and no banked window combo passes it "
                            "alone either, so the macro champion is "
                            "still expected to be None and advance "
                            "goes via micro-fallback. That is a "
                            "structural property of the vocabulary, "
                            "not a v2 failure to fix by weakening.",
        "bank_quality_caveat": "banked v2 entries are weak "
                               "1-2-probe firers (fire_rate "
                               "0.14-0.29, punch 0.43-0.86) vs "
                               "Engine E's CALC1 (1.0 / 3.0). They "
                               "pass the pre-existing new-move "
                               "min_fire floor (1/7), which v1 "
                               "already used — the bar is unchanged — "
                               "but bank QUALITY, not fill, is the "
                               "open item.",
    }, "seeds": seeds, "rounds": args.rounds, "base": "CHAMP22",
           "comparison_vs_v1": comp,
           "runs": runs}
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
