#!/usr/bin/env python3
"""test_calc_loop_v2: independent tests for the calculus loop v2
(calc_loop_v2.py). Run: python3 test_calc_loop_v2.py. Prints
PASS/FAIL per test and a summary. Exit code 0 iff all pass.

Proves:
  (a) crunch fires on a short prefix (constructed CALC1 case, as in
      v1 t2) AND on a live-style champion via short windows where
      the v1 crunch refuses (CHAMP22, prefix 12 — v1 banks nothing,
      v2 banks >= 1 window combo).
  (b) recordings/round are counted and LOWER than v1: a 1-round v2
      run records exactly 1 variant (the micro champion; no macro
      champion exists) vs v1's 29/round — and evaluation itself
      never records.
  (c) the rescaled bounty exceeds avg_cost for a gate-passer
      (constructed case, fresh market AND a pre-inflated market
      where the v1 bounty scale goes negative but the v2 scale
      stays positive).
  (d) the GATE is unchanged: every sequence's gate verdict is
      identical under v1 and v2 evaluation, and the known
      gate-failers (Engine E's old base, MACRO13, MACRO14) still
      fail under v2.
  (e) one loop round runs end to end (smoke): micro champion
      exists, the bank is NON-empty after round 1 (v1: still 0),
      macro champion is still None (structural — no single macro
      passes the strict gate), advance via micro-fallback.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

import calc_loop
import calc_loop_v2
from calc_abc_tournament import (CHAMP22, calc_bounty, calc_gate,
                                 evaluate_calc_candidate)
from calc_loop_v2 import (BOUNTY_SCALE, calc_bounty_v2,
                          crunch_calc_champ_v2, evaluate_calc_v2,
                          run_calc_loop_v2)
from calc_marketplace import CalcMarketplace
from moves import expand_sequence
from run_engine_e import DiverseCalcBank, build_calc7

FAILURES = []
PASSES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}" + (f": {detail}" if detail else ""))
        PASSES.append(name)
    else:
        print(f"FAIL {name}" + (f": {detail}" if detail else ""))
        FAILURES.append(name)


S57 = ("DERIV_EXPAND", "MACRO3", "SPLIT_COEFF", "MACRO10", "MACRO6",
       "MACRO2", "MACRO9", "EXPAND_POW", "MACRO14", "MACRO8",
       "MACRO6", "COLLECT")
S103 = tuple(CHAMP22) + ("MACRO3",)
# Engine E's banked CALC1 combo: verifies at fire_rate 1.0.
CALC1_COMBO = ("ADD_CANCEL", "DERIV_EXPAND", "COLLECT")
# Engine E's old base: passes some probes but leaves Derivs
# unresolved — the gaming catch. Must FAIL under v2 as under v1.
E_BASE = ("DERIV_EXPAND", "EXPAND_POW", "COLLECT")


def _probes():
    return build_calc7()


# ---------------------------------------------------------------- (a) crunch fires


def t1_crunch_banks_short_prefix():
    """Constructed verifiable winner, as in v1 t2: a micro champ
    whose expanded prefix IS the CALC1 combo (fire_rate 1.0).
    v2 crunch banks it as CALC1; bank size grows 0 -> 1."""
    probes = _probes()
    bank = DiverseCalcBank(cap=8, prefix="CALC")
    bank.probes = probes
    try:
        champ = {"seq": CALC1_COMBO + ("MACRO3", "MACRO6"), "prefix": 3}
        variants = [evaluate_calc_candidate(champ["seq"], CHAMP22, probes)]
        rec = crunch_calc_champ_v2(champ, variants, probes, bank, 1)
        snap = bank.snapshot()
        # v2 banks up to 2/round best-punch-first: the L=4 prefix
        # (CALC1 + EXPAND_POW, punch 3.43) sorts above CALC1 itself
        # (punch 3.0), so CALC1 lands as CALC2. Assert on the combo,
        # not the name: CALC1 is banked, at fire_rate 1.0 / punch 3.0.
        calc1_names = [n for n, e in snap.items()
                       if e["combo"] == list(CALC1_COMBO)]
        check("t1_crunch_banks_short_prefix",
              len(calc1_names) == 1 and len(bank.entries) == 2
              and snap[calc1_names[0]]["fire_rate"] == 1.0
              and snap[calc1_names[0]]["punch"] == 3.0
              and rec["names"] == ["CALC1", "CALC2"],
              f"rec names={rec['names']} bank={snap}")
    finally:
        bank.uninstall()


def t1b_crunch_banks_live_champ_where_v1_refuses():
    """The Fix 1 contrast, on the exact live case v1 t2b rejects:
    CHAMP22 itself, prefix 12. v1's crunch banks NOTHING
    (fire_rate 0.00 < 0.14). v2's crunch banks >= 1 short combo,
    and every banked combo is a contiguous window (or short
    prefix) of the champion's expanded sequence — i.e. it comes
    from the champion, not from nowhere."""
    probes = _probes()
    bank_v1 = DiverseCalcBank(cap=8, prefix="CALC")
    bank_v1.probes = probes
    bank_v2 = DiverseCalcBank(cap=8, prefix="CALC")
    bank_v2.probes = probes
    try:
        champ = {"seq": CHAMP22, "prefix": 12}
        rec_v1 = calc_loop.crunch_calc_champ(champ, probes, bank_v1, 1)
        variants = [evaluate_calc_candidate(CHAMP22, CHAMP22, probes)]
        rec_v2 = crunch_calc_champ_v2(champ, variants, probes, bank_v2, 1)
        ex = expand_sequence(list(CHAMP22))
        banked = [bank_v2.entries[n]["combo"]
                  for n in rec_v2["names"]]
        def is_window(combo):
            combo = tuple(combo)
            return any(tuple(ex[i:i + len(combo)]) == combo
                       for i in range(len(ex) - len(combo) + 1))
        check("t1b_crunch_banks_live_champ_where_v1_refuses",
              rec_v1["name"] is None and len(bank_v1.entries) == 0
              and len(rec_v2["names"]) >= 1
              and len(bank_v2.entries) >= 1
              and all(is_window(c) for c in banked)
              and all(bank_v2.entries[n]["punch"] > 0
                      for n in rec_v2["names"]),
              f"v1={rec_v1['name']}/{rec_v1['reason']} "
              f"v2 names={rec_v2['names']} combos={banked} "
              f"tried={rec_v2['tried']} passed={rec_v2['passed']}")
    finally:
        bank_v1.uninstall()
        bank_v2.uninstall()


# ---------------------------------------------------------------- (b) fewer recordings


def t2b_evaluation_never_records():
    """FIX 2 at the unit level: evaluating variants through
    evaluate_calc_v2 leaves market.usage exactly untouched, and
    the avg_costs read are the pre-record prices (1.0 on a fresh
    market)."""
    probes = _probes()
    market = CalcMarketplace()
    evals = [evaluate_calc_v2(s, probes, market, CHAMP22)
             for s in (S57, CHAMP22, S103)]
    check("t2b_evaluation_never_records",
          market.usage == {}
          and all(v["avg_cost"] == 1.0 for v in evals),
          f"usage={market.usage} avg_costs={[v['avg_cost'] for v in evals]}")


def t2_recordings_counted_and_lower_than_v1():
    """FIX 2 at the loop level: one v2 round (seed 11) records
    exactly 1 variant — the micro champion — vs v1's 29
    variant-records in round 1 (16 micro + 13 macro). The
    item-uses that round equal exactly the champion's item count
    (one record of one sequence), and the market's total usage
    agrees."""
    records, summary = run_calc_loop_v2(11, rounds=1)
    rec = records[0]
    v1_round1_records = 29
    champ_len = len(rec["micro"]["champ"])
    check("t2_recordings_counted_and_lower_than_v1",
          rec["recordings_this_round"] == 1
          and rec["recordings_this_round"] < v1_round1_records
          and summary["total_recordings"] == 1
          and summary["mean_recordings_per_round"] == 1.0
          and rec["item_uses_this_round"] == champ_len
          and summary["total_item_uses"] == champ_len,
          f"recordings={rec['recordings_this_round']} (v1: "
          f"{v1_round1_records}) item_uses={rec['item_uses_this_round']} "
          f"champ_items={champ_len} total_recordings="
          f"{summary['total_recordings']}")


# ---------------------------------------------------------------- (c) rescaled bounty


def t3_rescaled_bounty_exceeds_avg_cost():
    """FIX 3, fresh market: gate-passers carry bounty 7.0 (S57,
    no improvement) / 10.5 (S103, improves) against avg_cost
    1.0, so profit is positive — 7x the v1 bounty, as specified.
    And on a PRE-INFLATED market (CHAMP22 recorded 8x, shared
    items at price 2.6): the v2 profit of a gate-passer is still
    positive (7.0 - ~2.6) while the v1-scale profit is negative
    (1.0 - ~2.6) — the exact v1 failure (bounty capped at 1.5,
    avg_cost past 2.4) repaired by the rescale alone."""
    probes = _probes()
    market = CalcMarketplace()
    evals = {s: evaluate_calc_v2(s, probes, market, CHAMP22)
             for s in (S57, CHAMP22, S103)}
    fresh_ok = (evals[S57]["bounty"] == 7.0
                and evals[S103]["bounty"] == 10.5
                and evals[CHAMP22]["bounty"] == 7.0
                and all(v["profit"] > 0 for v in evals.values())
                and all(v["bounty"] == BOUNTY_SCALE * v["bounty_v1"]
                        for v in evals.values()))
    hot = CalcMarketplace()
    for _ in range(8):
        hot.record(CHAMP22)
    ev_hot = evaluate_calc_v2(S57, probes, hot, CHAMP22)
    hot_ok = (ev_hot["avg_cost"] > 1.5
              and ev_hot["profit"] > 0
              and ev_hot["profit_v1"] < 0)
    check("t3_rescaled_bounty_exceeds_avg_cost",
          fresh_ok and hot_ok,
          f"fresh bounties={[evals[s]['bounty'] for s in (S57, CHAMP22, S103)]} "
          f"profits={[round(evals[s]['profit'], 2) for s in (S57, CHAMP22, S103)]} "
          f"hot avg_cost={ev_hot['avg_cost']:.2f} "
          f"profit_v2={ev_hot['profit']:.2f} profit_v1={ev_hot['profit_v1']:.2f}")


# ---------------------------------------------------------------- (d) gate unchanged


def t4_gate_unchanged():
    """FIX 3 changes the bounty NUMBER only. For every probe
    sequence — gate-passers (CHAMP22, S57, S103) and known
    failers (E_BASE, MACRO13 alone, MACRO14 alone) — the v2
    gate verdict equals the v1 verdict (evaluate_calc_candidate
    gate_pass and the direct calc_gate), and the failers still
    fail on deriv_unresolved. Bounty rescales exactly 7x in both
    directions (0 stays 0)."""
    probes = _probes()
    market = CalcMarketplace()
    seqs = {"CHAMP22": CHAMP22, "S57": S57, "S103": S103,
            "E_BASE": E_BASE, "MACRO13": ("MACRO13",),
            "MACRO14": ("MACRO14",)}
    ok = True
    detail = []
    for name, s in seqs.items():
        ev1 = evaluate_calc_candidate(s, CHAMP22, probes)
        ev2 = evaluate_calc_v2(s, probes, market, CHAMP22)
        ok1, why1 = calc_gate(s, probes)
        same = (ev2["gate_pass"] == ev1["gate_pass"] == ok1
                and ev2["bounty"] == BOUNTY_SCALE * ev2["bounty_v1"])
        detail.append(f"{name}: gate={ev2['gate_pass']} "
                      f"(v1 {ev1['gate_pass']}) bounty_v2={ev2['bounty']}")
        ok = ok and same
    ok_e, why_e = calc_gate(E_BASE, probes)
    ok_13, why_13 = calc_gate(("MACRO13",), probes)
    ok_14, why_14 = calc_gate(("MACRO14",), probes)
    check("t4_gate_unchanged",
          ok and ok_e is False and why_e.startswith("deriv_unresolved")
          and ok_13 is False and why_13.startswith("deriv_unresolved")
          and ok_14 is False and why_14.startswith("deriv_unresolved"),
          "; ".join(detail) + f" | E_BASE why={why_e} "
          f"MACRO13 why={why_13} MACRO14 why={why_14}")


# ---------------------------------------------------------------- (e) loop smoke


def t5_loop_round_smoke_v2():
    """One v2 loop round (seed 11) runs end to end: a micro
    champion exists (profit-ranked, gate-passing, positive v2
    profit), the bank is NON-empty after round 1 (v1: still 0 —
    the headline fix), the macro champion is still None (no
    single macro passes the strict gate — structural, reported
    not hidden), the base advances via micro-fallback, and only
    1 recording was made."""
    records, summary = run_calc_loop_v2(11, rounds=1)
    rec = records[0]
    check("t5_loop_round_smoke_v2",
          len(records) == 1 and rec["micro"]["champ"] is not None
          and rec["micro"]["champ_profit"] is not None
          and rec["micro"]["champ_profit"] > 0
          and rec["macro"]["champ"] is None
          and rec["macro_profit_best"] is not None
          and rec["advanced_via"] == "micro-fallback"
          and rec["n_banked"] >= 1 and summary["n_banked"] >= 1
          and len(rec["crunch"]["names"]) >= 1
          and rec["recordings_this_round"] == 1
          and len(summary["final_prices"]) > 0,
          f"micro_champ_profit={rec['micro']['champ_profit']} "
          f"crunch_names={rec['crunch']['names']} "
          f"bank={rec['n_banked']} macro_champ={rec['macro']['champ']} "
          f"profit_best={rec['macro_profit_best']} "
          f"via={rec['advanced_via']} "
          f"recordings={rec['recordings_this_round']} "
          f"market_items={len(summary['final_prices'])}")


def main():
    t1_crunch_banks_short_prefix()
    t1b_crunch_banks_live_champ_where_v1_refuses()
    t2b_evaluation_never_records()
    t2_recordings_counted_and_lower_than_v1()
    t3_rescaled_bounty_exceeds_avg_cost()
    t4_gate_unchanged()
    t5_loop_round_smoke_v2()
    total = len(PASSES) + len(FAILURES)
    print(f"\nTEST_CALC_LOOP_V2 {len(PASSES)}/{total} passed")
    if FAILURES:
        print(f"FAILURES: {FAILURES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
