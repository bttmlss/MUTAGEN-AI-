#!/usr/bin/env python3
"""calc_loop: the SHIPPED loop for the CALCULUS engine (Adrian's go,
2026-11-11: "lets fuckin close it" — give calculus the loop
machinery only math has).

Mirrors run_marketplace.py (math's shipped loop) phase for phase,
with the calculus pieces substituted whole:

  MICRO  free variants from base (calc_generate_batch: point edit /
         crossover / macro insert, calc_mutation.py), ranked by
         HIGHEST PROFIT via the calculus marketplace
         (calc_marketplace.CalcMarketplace: profit = bounty -
         avg_cost, prices 1.0 + 0.2/use). k = 16 round 1, else 12.
  CRUNCH the micro champion's dense prefix into ONE macro and mint
         it into the calculus bank (DiverseCalcBank, cap 8) —
         crunch_calc_champ mirrors run_crunch.crunch_micro_champ
         exactly: expanded prefix capped at MAX_COMBO, shape check,
         verify_combo on the CALC probes, fire_rate >= the combo's
         own min_fire (1/7 for new-move combos, else 0.5), no kills.
  MACRO  single-macro variants only: stock macros + banked/crunched
         names, ranked by HIGHEST PROFIT. The macro champion (a
         single macro) becomes the next base; if no single macro
         passes the gate, the micro champion does (micro-fallback),
         exactly as in run_marketplace.py.
  ADVANCE per round; 6 rounds per seed (math's count), seeds 11, 22.

THE GATE (unchanged, reused whole): the strict calculus gate from
calc_abc_tournament.py — forward+alive on ALL 7 CALC probes AND
every Deriv resolved (deriv check first). Eligibility in both
phases is gate_pass only; there is no macro-gate analogue for
calculus. The starting base is CHAMP22 (Engine E's seed-22
champion, self-contained and gate-passing); Engine E's own base
fails the strict gate, so the cycle starts from the champion, as
in calc_abc_tournament.py.

THE BOUNTY (calculus, reused): 1.0 for passing the gate, +0.5 for
improving on the base — micro: strictly more total final nodes
than the base; macro: Pareto-dominating the micro champion's
complexity vector. Max 1.5. Profit = bounty - avg_cost.

WHAT MOVES THE MARKET (and what does not) — the record rule:
  - MOVES IT: candidate evaluation in evaluate_calc_mp. Every
    micro and macro variant is recorded once, in order, before its
    avg_cost/profit are read (record-then-price, the math pattern).
    A candidate's own usage counts toward its own price.
  - DOES NOT MOVE IT: anything else. The loop makes NO price-feature
    reads at all (calc_price_features is never called here), so
    there is no feature-read path to confuse with evaluation; the
    only market writes are the evaluate_calc_mp records.

BANK — DiverseCalcBank (the calculus bank), cap 8, prefix CALC.
Its eviction is diversity-aware (DiverseCalcBank.add), NOT math's
pure worst-punch eviction: a full bank evicts the most replaceable
entry whose move types the newcomer covers, and protects entries
holding a move type the newcomer lacks. n_banked = len(bank.entries)
is reported live every round. The bank's install/uninstall
lifecycle is owned here (try/finally), so no banked name leaks.

STRUCTURAL FINDING (measured, not assumed — see the run): NO
single stock macro passes the strict calculus gate (every one of
MACRO2..MACRO14 fails on deriv_unresolved; MACRO13/14 come
closest, failing only CALC4/CALC7), so the macro phase's eligible
set is EMPTY until the bank holds a crunched combo long enough to
resolve every Deriv on its own. The loop records that plainly:
macro champ None, advance via micro-fallback, and the profit-best
single macro is reported as a diagnostic (it is ranked, just not
eligible). Likewise the crunch verification bar is real: every
live micro champion's expanded prefix verified at fire_rate 0.0
on the CALC probes in the prototype survey (long prefixes are
never dense across verify_combo's 35 applications), so the bank
may stay at 0 even though the crunch mechanism itself is proven
by the constructed case in test_calc_loop.py.

Usage: CALC_LOOP_SEEDS=11,22 CALC_LOOP_ROUNDS=6 python3 calc_loop.py
Defaults: seeds 11,22; 6 rounds. Writes calc_loop_results.json.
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
from calc_marketplace import CalcMarketplace
from calc_mutation import calc_generate_batch
from macro_bank import MAX_COMBO, MIN_COMBO, combo_ok_shape, verify_combo
from moves import expand_sequence
from run_engine_e import DiverseCalcBank, build_calc7

N_ROUNDS = int(os.environ.get("CALC_LOOP_ROUNDS", 6))
SEEDS = [int(s) for s in os.environ.get("CALC_LOOP_SEEDS", "11,22").split(",")]
RESULTS = os.path.join(HERE, "calc_loop_results.json")

# Stock macros for the macro phase: every stock macro (MACRO2..14),
# including the DERIV-only MACRO13/MACRO14. Banked/crunched names
# (CALC<n>) are appended live from the bank.
CALC_STOCK_MACROS = tuple(f"MACRO{i}" for i in range(2, 15))
BASE = CHAMP22


def evaluate_calc_mp(seq, probes, market, base_seq):
    """evaluate_calc_candidate + marketplace recording, avg_cost,
    profit, total. THIS record is the only thing that moves the
    market. Bounty: 1.0 gate pass, +0.5 improving on base_seq
    (micro: strictly more final nodes; the caller sets the
    improvement sense by passing the right base — for the macro
    phase the base is the micro champion, so the improvement is
    the Pareto one evaluate_calc_candidate already computed)."""
    seq = tuple(seq)
    ev = evaluate_calc_candidate(seq, base_seq, probes)
    market.record(seq)
    ev["avg_cost"] = market.avg_cost(seq)
    base_vec = calc_complexity_vector(tuple(base_seq), probes)
    # Micro sense (size) is the caller's default; the macro phase
    # passes lean=True to use the Pareto sense instead.
    improves = ev["size"] > base_vec[0]
    ev["bounty"] = calc_bounty(ev["gate_pass"], improves)
    ev["profit"] = market.profit(ev["bounty"], seq)
    ev["total"] = market.total(ev["bounty"], seq)
    return ev


def evaluate_calc_mp_lean(seq, probes, market, base_seq):
    """Macro-phase evaluation: same record-then-price, but the
    bounty improvement is Pareto-dominance of the base vector
    (the lean sense, as in calc_abc_marketplace.py)."""
    seq = tuple(seq)
    ev = evaluate_calc_candidate(seq, base_seq, probes)
    market.record(seq)
    ev["avg_cost"] = market.avg_cost(seq)
    ev["bounty"] = calc_bounty(ev["gate_pass"],
                               ev["pareto_improves_on_base"])
    ev["profit"] = market.profit(ev["bounty"], seq)
    ev["total"] = market.total(ev["bounty"], seq)
    return ev


def rank_calc_profit(v):
    """Highest profit first; ties -> higher calc_score, then fewer
    items. (Math: -profit, -punch, len; calculus has no punch in
    the candidate eval, so calc_score is the tie-break.)"""
    return (-v["profit"], -v["calc_score"], len(v["seq"]))


def micro_phase(base, probes, rng, rno, bank, market):
    """Free variants from base (point edit / crossover / macro
    insert); pick the micro champion by HIGHEST PROFIT among
    gate-passers. The base itself pads a short batch (cycle
    invariant: the base passes the gate), so an eligible champion
    always exists."""
    k = 16 if rno == 1 else 12
    variants = [evaluate_calc_mp(s, probes, market, base)
                for s in calc_generate_batch(base, rng, k, bank)]
    elig = [v for v in variants if v["gate_pass"]]
    cands = sorted(elig, key=rank_calc_profit)
    champ = cands[0] if cands else None
    return variants, champ


def crunch_calc_champ(micro_champ, probes, bank, rno):
    """Crunch the micro champion's dense prefix into one macro.
    Mirrors run_crunch.crunch_micro_champ exactly, on CALC probes:
    expanded prefix capped at MAX_COMBO, shape check, verify_combo,
    fire_rate >= the combo's own min_fire (1/7 for new-move combos,
    else BANK_MIN_FIRE 0.5), no kills. bank.add differs by bank
    type: DiverseCalcBank.add returns (name, reason), MacroBank.add
    returns a bare name — both are handled. Returns a dict
    describing the crunch (name set only if banked)."""
    seq = tuple(micro_champ["seq"])
    ex = expand_sequence(list(seq))
    L = min(micro_champ["prefix"], len(ex), MAX_COMBO)
    if L < MIN_COMBO:
        return {"name": None, "reason": f"prefix too short (L={L})",
                "candidate": None, "fire_rate": None, "punch": None}
    cand = tuple(ex[:L])
    if not combo_ok_shape(cand):
        return {"name": None,
                "reason": "shape rejected (padding/type/length)",
                "candidate": list(cand), "fire_rate": None, "punch": None}
    v = verify_combo(cand, probes)
    if v["kills"] > 0:
        return {"name": None,
                "reason": f"kill in verification ({v['kills']} kills)",
                "candidate": list(cand), "fire_rate": round(v["fire_rate"], 2),
                "punch": round(v["punch"], 2)}
    min_fire = v.get("min_fire", BANK_MIN_FIRE)
    if v["fire_rate"] < min_fire:
        return {"name": None,
                "reason": f"fire_rate {v['fire_rate']:.2f} < {min_fire:.2f}",
                "candidate": list(cand), "fire_rate": round(v["fire_rate"], 2),
                "punch": round(v["punch"], 2)}
    res = bank.add(cand, v["punch"], v["fire_rate"], rno)
    name = res[0] if isinstance(res, tuple) else res
    if name is None:
        reason = (res[1] if isinstance(res, tuple) and len(res) > 1
                  else "already known / cap")
        return {"name": None,
                "reason": f"verified but not banked ({reason})",
                "candidate": list(cand), "fire_rate": round(v["fire_rate"], 2),
                "punch": round(v["punch"], 2)}
    return {"name": name, "expansion": list(cand), "expanded_len": len(cand),
            "fire_rate": round(v["fire_rate"], 2), "punch": round(v["punch"], 2),
            "reason": None}


def macro_phase(probes, bank, market, base_seq):
    """Single-macro variants only: one macro item each, stock +
    banked/crunched. Rank by HIGHEST PROFIT. Returns (variants,
    champ, profit_best): champ is the profit-best GATE-PASSER
    (None when no single macro passes the strict gate — the
    structural case for calculus, since no stock macro resolves
    every Deriv); profit_best is the profit-best variant overall,
    reported as a diagnostic so the phase's ranking stays visible
    even when the eligible set is empty."""
    names = list(CALC_STOCK_MACROS) + list(bank.entries.keys())
    variants = [evaluate_calc_mp_lean((name,), probes, market, base_seq)
                for name in names]
    elig = [v for v in variants if v["gate_pass"]]
    cands = sorted(elig, key=rank_calc_profit)
    champ = cands[0] if cands else None
    ranked_all = sorted(variants, key=rank_calc_profit)
    profit_best = ranked_all[0] if ranked_all else None
    return variants, champ, profit_best


def run_calc_loop(seed, rounds=N_ROUNDS, probes=None):
    """One shipped-loop run for one seed. Returns (records,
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
            # 1. micro (free, rank by highest profit)
            micro_vars, micro_champ = micro_phase(base, probes, rng, rno,
                                                  bank, market)
            if micro_champ is None:
                micro_rec = {"champ": None, "champ_bounty": None,
                             "champ_avg_cost": None, "champ_profit": None,
                             "champ_calc_score": None, "champ_items": None,
                             "variants": len(micro_vars), "eligible": 0,
                             "profit_min": None, "profit_max": None,
                             "profit_mean": None, "profit_positive": 0}
                crunch_rec = {"name": None, "reason": "no micro champion",
                              "candidate": None, "fire_rate": None,
                              "punch": None}
            else:
                mseq = tuple(micro_champ["seq"])
                profits = [v["profit"] for v in micro_vars]
                micro_rec = {
                    "champ": list(mseq),
                    "champ_expanded_len": len(expand_sequence(list(mseq))),
                    "champ_bounty": micro_champ["bounty"],
                    "champ_avg_cost": round(micro_champ["avg_cost"], 3),
                    "champ_profit": round(micro_champ["profit"], 3),
                    "champ_calc_score": round(micro_champ["calc_score"], 3),
                    "champ_items": len(mseq),
                    "variants": len(micro_vars),
                    "eligible": sum(1 for v in micro_vars if v["gate_pass"]),
                    "profit_min": round(min(profits), 3),
                    "profit_max": round(max(profits), 3),
                    "profit_mean": round(sum(profits) / len(profits), 3),
                    "profit_positive": sum(1 for p in profits if p > 0),
                }
                # 2. crunch the micro champion's dense prefix
                crunch_rec = crunch_calc_champ(micro_champ, probes, bank, rno)
            # 3. macro (single macros only, rank by highest profit)
            macro_base = (tuple(micro_champ["seq"]) if micro_champ is not None
                          else base)
            macro_vars, macro_champ, profit_best = macro_phase(
                probes, bank, market, macro_base)
            macro_profits = [v["profit"] for v in macro_vars]
            if macro_champ is None:
                macro_rec = {"champ": None, "champ_bounty": None,
                             "champ_avg_cost": None, "champ_profit": None,
                             "champ_calc_score": None, "variants": len(macro_vars),
                             "eligible": 0,
                             "profit_min": round(min(macro_profits), 3),
                             "profit_max": round(max(macro_profits), 3),
                             "profit_mean": round(sum(macro_profits) / len(macro_profits), 3),
                             "profit_positive": sum(1 for p in macro_profits if p > 0)}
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
                             "profit_positive": sum(1 for p in macro_profits if p > 0)}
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
            records.append({"round": rno, "micro": micro_rec,
                            "crunch": crunch_rec, "macro": macro_rec,
                            "macro_profit_best": profit_best_rec,
                            "n_banked": len(bank.entries),
                            "bank_snapshot": bank.snapshot(),
                            "base_next": list(base), "advanced_via": via})
        secs = round(time.time() - t0, 1)
        all_micro_profits = [v for r in records for v in [r["micro"]["profit_mean"]]
                             if v is not None]
        summary = {
            "seed": seed,
            "base": "CHAMP22",
            "rounds": rounds,
            "banked": {k: v for k, v in records[-1]["bank_snapshot"].items()},
            "n_banked": records[-1]["n_banked"],
            "micro_gate_pass": (
                f"{sum(r['micro']['eligible'] for r in records)}/"
                f"{sum(r['micro']['variants'] for r in records)}"),
            "macro_gate_pass_rounds": (
                f"{sum(1 for r in records if r['macro']['champ'] is not None)}/"
                f"{len(records)}"),
            "advanced_via_macro": sum(1 for r in records
                                      if r["advanced_via"] == "macro"),
            "advanced_via_micro": sum(1 for r in records
                                      if r["advanced_via"] == "micro-fallback"),
            "mean_micro_profit": (round(sum(all_micro_profits) / len(all_micro_profits), 3)
                                  if all_micro_profits else None),
            "mean_macro_profit": (round(sum(r["macro"]["profit_mean"] for r in records
                                            if r["macro"]["profit_mean"] is not None)
                                      / len(records), 3)
                                  if records else None),
            "final_prices": market.snapshot(),
            "secs": secs,
        }
        return records, summary
    finally:
        bank.uninstall()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=N_ROUNDS)
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--out", default="calc_loop_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    probes = build_calc7()
    runs = []
    for seed in seeds:
        records, summary = run_calc_loop(seed, rounds=args.rounds,
                                         probes=probes)
        runs.append({"seed": seed, "summary": summary, "records": records})
        print(f"seed {seed}: bank={summary['n_banked']} "
              f"micro_gate={summary['micro_gate_pass']} "
              f"macro_champ_rounds={summary['macro_gate_pass_rounds']} "
              f"via_macro={summary['advanced_via_macro']} "
              f"via_micro={summary['advanced_via_micro']} "
              f"mean_micro_profit={summary['mean_micro_profit']} "
              f"mean_macro_profit={summary['mean_macro_profit']} "
              f"({summary['secs']}s)", flush=True)
        for rec in records:
            print(f"  r{rec['round']}: micro champ profit="
                  f"{rec['micro']['champ_profit']} "
                  f"eligible={rec['micro']['eligible']}/{rec['micro']['variants']} "
                  f"| crunch={rec['crunch']['name'] or rec['crunch']['reason']} "
                  f"| macro champ={rec['macro']['champ']} "
                  f"profit_best={rec['macro_profit_best']} "
                  f"| bank={rec['n_banked']} via={rec['advanced_via']}",
                  flush=True)
    out = {"method": {
        "rule": "shipped loop mirrored from run_marketplace.py: micro "
                "(free variants, HIGHEST profit) -> crunch (bank the "
                "micro champion's dense prefix) -> macro (single-macro "
                "variants only, stock + banked, HIGHEST profit). "
                "Champion must pass the strict calculus gate.",
        "market": "CalcMarketplace: base price 1.0, PRICE_STEP 0.2, "
                  "profit = bounty - avg_cost; one live market per seed run. "
                  "Only evaluate_calc_mp / evaluate_calc_mp_lean record "
                  "into it; no price-feature reads are made anywhere in "
                  "this loop.",
        "gate": "strict calculus gate reused from calc_abc_tournament.py: "
                "forward+alive on all 7 CALC probes AND every Deriv "
                "resolved (deriv check first). Not weakened.",
        "bounty": "calculus bounty: 1.0 gate pass, +0.5 improving on base "
                  "(micro: more final nodes; macro: Pareto-dominating "
                  "the micro champion). Max 1.5.",
        "base": "CHAMP22",
        "rounds": args.rounds, "seeds": seeds,
        "bank": "DiverseCalcBank cap 8, prefix CALC; eviction is "
                "diversity-aware (DiverseCalcBank.add), not pure "
                "worst-punch.",
        "macro_phase_note": "no stock macro passes the strict gate "
                            "(all fail deriv_unresolved; MACRO13/14 "
                            "closest, CALC4/CALC7 only), so the macro "
                            "champion is None until the bank holds a "
                            "crunched combo that resolves every Deriv "
                            "alone. macro_profit_best reports the "
                            "ranking even when the eligible set is empty.",
    }, "seeds": seeds, "rounds": args.rounds, "base": "CHAMP22",
           "runs": runs}
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
