#!/usr/bin/env python3
"""test_calc_loop: independent tests for the shipped calculus loop
(calc_loop.py) and its batch generation (calc_mutation.py).
Run: python3 test_calc_loop.py. Prints PASS/FAIL per test and a
summary. Exit code 0 iff all pass.

Proves:
  (a) micro ranks by HIGHEST PROFIT (constructed case, verified
      against an independent shadow-market simulation).
  (b) crunch banks a winner (bank size grows) on a constructed
      verifiable winner — AND rejects a live-style prefix whose
      fire_rate is 0.0, so the verification bar is real.
  (c) macro uses stock + banked names, ranks them by profit, and
      reports the profit-best even when no single macro passes
      the strict gate.
  (d) eviction fires at cap 8 (a 9th entry evicts one, size stays 8).
  (e) a crossover of two gate-passing sequences can produce a
      gate-passing child (constructed case), and the deriv guard
      preserves calculus content in children that would otherwise
      have none.
  (f) the batch generator mixes crossover children into the batch.
  (g) one loop round runs end to end (smoke).
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

import calc_loop
from calc_abc_tournament import (CHAMP22, CHAMP33, calc_bounty, calc_gate,
                                 calc_complexity_vector,
                                 evaluate_calc_candidate)
from calc_loop import (CALC_STOCK_MACROS, crunch_calc_champ, macro_phase,
                       micro_phase, rank_calc_profit, run_calc_loop)
from calc_marketplace import CalcMarketplace
from calc_mutation import (calc_crossover, calc_ensure_deriv,
                           calc_generate_batch)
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


# Verified gate-passing sequences with DISTINCT sizes/bounties
# (as in test_calc_marketplace.py):
#   S57     vec (57, 0, 5)   micro bounty 1.5 (size < base? no — see below)
#   CHAMP22 vec (58, 0, 5)   base itself
#   S103    vec (103, 0, 3)  micro bounty 1.5 (size > base)
S57 = ("DERIV_EXPAND", "MACRO3", "SPLIT_COEFF", "MACRO10", "MACRO6",
       "MACRO2", "MACRO9", "EXPAND_POW", "MACRO14", "MACRO8",
       "MACRO6", "COLLECT")
S103 = tuple(CHAMP22) + ("MACRO3",)
# Engine E's banked CALC1 combo: verifies at fire_rate 1.0 on the
# CALC probes (engine_e_results.json, seed 11). The constructed
# crunch winner.
CALC1_COMBO = ("ADD_CANCEL", "DERIV_EXPAND", "COLLECT")


def _probes():
    return build_calc7()


def _shadow_profits(cands, bounties):
    """Independent simulation of record-then-price on a fresh shadow
    market. Returns (profits, avg_costs)."""
    shadow = CalcMarketplace()
    profits, costs = [], []
    for c, b in zip(cands, bounties):
        shadow.record(c)
        costs.append(shadow.avg_cost(c))
        profits.append(shadow.profit(b, c))
    return profits, costs


# ---------------------------------------------------------------- (a) micro ranks by profit


def t1_micro_ranks_by_profit():
    """Constructed case: force the micro batch to [S57, CHAMP22,
    S103] and check the champion is the profit-best per an
    independent shadow market, with profits/avg_costs matching
    exactly. Micro bounty is size-based: S57 (57) does NOT improve
    on base 58 -> 1.0; S103 (103) does -> 1.5; CHAMP22 is the base
    -> 1.0."""
    probes = _probes()
    cands = [S57, CHAMP22, S103]
    base_vec = calc_complexity_vector(CHAMP22, probes)
    bounties = []
    for c in cands:
        ev = evaluate_calc_candidate(c, CHAMP22, probes)
        bounties.append(calc_bounty(ev["gate_pass"],
                                    ev["size"] > base_vec[0]))
    assert bounties == [1.0, 1.0, 1.5], f"t1: bounties {bounties}"
    exp_profits, exp_costs = _shadow_profits(cands, bounties)
    exp_best = min(range(3),
                   key=lambda i: calc_loop.rank_calc_profit(
                       {"profit": exp_profits[i],
                        "calc_score": evaluate_calc_candidate(
                            cands[i], CHAMP22, probes)["calc_score"],
                        "seq": cands[i]}))
    real_gen = calc_loop.calc_generate_batch
    calc_loop.calc_generate_batch = lambda b, r, k, bank=None, partners=(): list(cands)
    try:
        market = CalcMarketplace()
        bank = DiverseCalcBank()
        bank.probes = probes
        try:
            variants, champ = micro_phase(CHAMP22, probes, random.Random(11),
                                          1, bank, market)
        finally:
            bank.uninstall()
    finally:
        calc_loop.calc_generate_batch = real_gen
    got_profits = [v["profit"] for v in variants]
    got_costs = [v["avg_cost"] for v in variants]
    check("t1_micro_ranks_by_profit",
          got_profits == exp_profits and got_costs == exp_costs
          and champ is not None and tuple(champ["seq"]) == cands[exp_best]
          and all(v["gate_pass"] for v in variants),
          f"profits={got_profits} expected={exp_profits} "
          f"champ={champ['seq'] if champ else None} "
          f"expected_best={cands[exp_best]}")


def t1b_rank_key_orders_profit_first():
    """The rank key itself: higher profit wins regardless of score;
    equal profit -> higher calc_score wins; then fewer items."""
    a = {"profit": 0.5, "calc_score": 0.5, "seq": ("MACRO3",) * 12}
    b = {"profit": 0.5, "calc_score": 0.9, "seq": ("MACRO3",) * 12}
    c = {"profit": -0.2, "calc_score": 0.9, "seq": ("MACRO3",)}
    d = {"profit": 0.5, "calc_score": 0.9, "seq": ("MACRO3",)}
    order = sorted([a, b, c, d], key=rank_calc_profit)
    check("t1b_rank_key_orders_profit_first",
          order[0] is d and order[1] is b and order[2] is a
          and order[3] is c,
          "profit first, then calc_score, then fewer items")


# ---------------------------------------------------------------- (b) crunch banks a winner / rejects a loser


def t2_crunch_banks_a_winner():
    """Constructed verifiable winner: a micro champ whose expanded
    prefix IS the CALC1 combo (ADD_CANCEL, DERIV_EXPAND, COLLECT —
    fire_rate 1.0, punch 3.0 on CALC probes). Crunch banks it as
    CALC1; bank size grows 0 -> 1; the banked combo is exactly the
    candidate."""
    probes = _probes()
    bank = DiverseCalcBank(cap=8, prefix="CALC")
    bank.probes = probes
    try:
        champ = {"seq": CALC1_COMBO + ("MACRO3", "MACRO6"),
                 "prefix": 3}
        rec = crunch_calc_champ(champ, probes, bank, 1)
        snap = bank.snapshot()
        check("t2_crunch_banks_a_winner",
              rec["name"] == "CALC1" and rec["reason"] is None
              and len(bank.entries) == 1
              and snap["CALC1"]["combo"] == list(CALC1_COMBO)
              and snap["CALC1"]["fire_rate"] == 1.0
              and snap["CALC1"]["punch"] == 3.0,
              f"rec={rec} bank={snap}")
    finally:
        bank.uninstall()


def t2b_crunch_rejects_zero_fire_rate_prefix():
    """The verification bar is real: a live-style micro champion
    (CHAMP22 itself, prefix 12 — its expanded prefix verifies at
    fire_rate 0.0 on CALC probes) is NOT banked; the bank stays
    empty and the reason names the fire_rate shortfall."""
    probes = _probes()
    bank = DiverseCalcBank(cap=8, prefix="CALC")
    bank.probes = probes
    try:
        champ = {"seq": CHAMP22, "prefix": 12}
        rec = crunch_calc_champ(champ, probes, bank, 1)
        check("t2b_crunch_rejects_zero_fire_rate_prefix",
              rec["name"] is None and len(bank.entries) == 0
              and rec["reason"] is not None
              and rec["reason"].startswith("fire_rate 0.00 <"),
              f"rec={rec} bank_size={len(bank.entries)}")
    finally:
        bank.uninstall()


# ---------------------------------------------------------------- (c) macro uses stock + banked


def t3_macro_uses_stock_and_banked():
    """Macro phase over a bank holding CALC1: the evaluated variants
    are exactly the 13 stock macros + CALC1; the profit-best is the
    rank-best over all of them; the champion is None (no single
    macro passes the strict gate — every stock macro fails on
    deriv_unresolved)."""
    probes = _probes()
    market = CalcMarketplace()
    bank = DiverseCalcBank(cap=8, prefix="CALC")
    bank.probes = probes
    try:
        res = bank.add(CALC1_COMBO, punch=3.0, fire_rate=1.0, born=1)
        assert res[0] == "CALC1", f"t3: bank.add -> {res}"
        variants, champ, profit_best = macro_phase(probes, bank, market,
                                                   CHAMP22)
        names = {v["seq"][0] for v in variants}
        expected = set(CALC_STOCK_MACROS) | {"CALC1"}
        best = min(variants, key=rank_calc_profit)
        check("t3_macro_uses_stock_and_banked",
              names == expected and len(variants) == 14
              and champ is None
              and profit_best is not None
              and profit_best["seq"][0] == best["seq"][0]
              and all(v["gate_pass"] is False for v in variants),
              f"names={sorted(names)} champ={champ} "
              f"profit_best={profit_best['seq'][0] if profit_best else None} "
              f"profit={profit_best['profit'] if profit_best else None}")
    finally:
        bank.uninstall()


# ---------------------------------------------------------------- (d) eviction at cap 8


def t4_eviction_fires_at_cap_8():
    """Fill a cap-8 bank with 8 distinct combos (punch 1..8), then
    add a 9th with punch 99: size stays 8, the newcomer is in as
    CALC9, and one incumbent is gone (CALC2, the lowest-punch
    replaceable entry — the bank's eviction is diversity-aware,
    see calc_loop.py)."""
    probes = _probes()
    bank = DiverseCalcBank(cap=8, prefix="CALC")
    bank.probes = probes
    try:
        combos = [
            ("DERIV_EXPAND", "EXPAND_POW", "COLLECT"),
            ("DERIV_EXPAND", "DISTRIBUTE", "COLLECT"),
            ("DERIV_EXPAND", "FACTOR", "COLLECT"),
            ("DERIV_MERGE", "EXPAND_POW", "COLLECT"),
            ("DERIV_LIFT", "EXPAND_POW", "COLLECT"),
            ("ADD_CANCEL", "DERIV_MERGE", "COLLECT"),
            ("DERIV_EXPAND", "EXPAND_POW", "DISTRIBUTE"),
            ("DERIV_EXPAND", "SPLIT_COEFF", "COLLECT"),
        ]
        for i, cb in enumerate(combos, 1):
            name, _ = bank.add(cb, punch=float(i), fire_rate=0.9, born=i)
            assert name == f"CALC{i}", f"t4: add {i} -> {name}"
        assert len(bank.entries) == 8
        name, reason = bank.add(("DERIV_EXPAND", "COMBINE_POW", "COLLECT"),
                                punch=99.0, fire_rate=0.9, born=9)
        check("t4_eviction_fires_at_cap_8",
              name == "CALC9" and len(bank.entries) == 8
              and "CALC9" in bank.entries
              and "CALC2" not in bank.entries
              and bank.entries["CALC9"]["punch"] == 99.0,
              f"9th={name} reason={reason} size={len(bank.entries)} "
              f"entries={sorted(bank.entries)}")
    finally:
        bank.uninstall()


# ---------------------------------------------------------------- (e) crossover


def t5_crossover_can_produce_gate_passing_child():
    """Constructed case: CHAMP22[:9] + S57[6:] (single-point splice
    of two gate-passers, genuinely mixed — neither parent) passes
    the strict gate. And the reverse direction (S57[:9] +
    CHAMP22[6:]) also passes — crossover is not a one-off
    accident. (Note: CHAMP22[:6] + S57[6:] is exactly S57, since
    the parents share their first 9 items — not a real splice.)"""
    probes = _probes()
    c1 = calc_crossover(CHAMP22, S57, cut1=9, cut2=6)
    c2 = calc_crossover(S57, CHAMP22, cut1=9, cut2=6)
    ok1, why1 = calc_gate(c1, probes)
    ok2, why2 = calc_gate(c2, probes)
    check("t5_crossover_can_produce_gate_passing_child",
          ok1 and ok2 and tuple(c1) != tuple(CHAMP22)
          and tuple(c1) != tuple(S57),
          f"child1={c1} gate={ok1} {why1}; child2 gate={ok2} {why2}")


def t5b_deriv_guard_preserves_calculus():
    """A splice of two Deriv-free sequences would have no calculus
    content; the guard prepends DERIV_EXPAND. And a child that
    already carries a Deriv move is left untouched."""
    bare = calc_crossover(("MACRO3",), ("MACRO6",), cut1=1, cut2=1)
    kept = calc_crossover(CHAMP22, S57, cut1=9, cut2=6)
    check("t5b_deriv_guard_preserves_calculus",
          bare[0] == "DERIV_EXPAND"
          and kept == tuple(CHAMP22[:9]) + tuple(S57[6:]),
          f"bare={bare} kept_head={kept[:3]}")
    # ensure_deriv directly: a Deriv-free sequence gains the prefix,
    # a Deriv-carrying one is unchanged.
    check("t5b_ensure_deriv",
          calc_ensure_deriv(("MACRO3", "MACRO6"))[0] == "DERIV_EXPAND"
          and calc_ensure_deriv(CHAMP22) == tuple(CHAMP22),
          "prepend iff no DERIV_* in expansion")


# ---------------------------------------------------------------- (f) batch mixes crossover


def t6_batch_mixes_crossover_children():
    """calc_generate_batch (seed 11, k=12, partner S57) returns 12
    distinct non-base variants, every one deriv-guarded (its
    expansion carries a DERIV_* move), and at least one variant is
    a single-point splice of CHAMP22 x S57 (the crossover
    signature — a plain point-edit/macro-insert batch has no such
    member by construction of the splice set check)."""
    probes = _probes()
    bank = DiverseCalcBank()
    bank.probes = probes
    try:
        batch = calc_generate_batch(CHAMP22, random.Random(11), 12,
                                    bank, partners=[S57])
        splices = set()
        for i in range(len(CHAMP22) + 1):
            for j in range(len(S57) + 1):
                splices.add(tuple(CHAMP22[:i]) + tuple(S57[j:]))
        n_splice = sum(1 for v in batch
                       if v in splices and v != CHAMP22 and v != S57)
        guarded = all(
            any(m in ("DERIV_EXPAND", "DERIV_MERGE", "DERIV_LIFT")
                for m in expand_sequence(list(v)))
            for v in batch)
        check("t6_batch_mixes_crossover_children",
              len(batch) == 12 and len(set(batch)) == 12
              and CHAMP22 not in batch and guarded and n_splice >= 1,
              f"len={len(batch)} distinct={len(set(batch))} "
              f"splice_members={n_splice} guarded={guarded}")
    finally:
        bank.uninstall()


# ---------------------------------------------------------------- (g) loop smoke


def t7_loop_round_smoke():
    """One loop round (seed 11) runs end to end: a micro champion
    exists (profit-ranked, gate-passing), the market moved, the
    macro champion is None (no single macro passes the strict
    gate), the base advances via micro-fallback, and the bank is
    still empty after round 1 (no live prefix verifies — t2b)."""
    records, summary = run_calc_loop(11, rounds=1)
    rec = records[0]
    check("t7_loop_round_smoke",
          len(records) == 1 and rec["micro"]["champ"] is not None
          and rec["micro"]["champ_profit"] is not None
          and rec["macro"]["champ"] is None
          and rec["macro_profit_best"] is not None
          and rec["advanced_via"] == "micro-fallback"
          and rec["n_banked"] == 0 and summary["n_banked"] == 0
          and len(summary["final_prices"]) > 0,
          f"micro_champ_profit={rec['micro']['champ_profit']} "
          f"macro_champ={rec['macro']['champ']} "
          f"profit_best={rec['macro_profit_best']} "
          f"via={rec['advanced_via']} bank={rec['n_banked']} "
          f"market_items={len(summary['final_prices'])}")


def main():
    t1_micro_ranks_by_profit()
    t1b_rank_key_orders_profit_first()
    t2_crunch_banks_a_winner()
    t2b_crunch_rejects_zero_fire_rate_prefix()
    t3_macro_uses_stock_and_banked()
    t4_eviction_fires_at_cap_8()
    t5_crossover_can_produce_gate_passing_child()
    t5b_deriv_guard_preserves_calculus()
    t6_batch_mixes_crossover_children()
    t7_loop_round_smoke()
    total = len(PASSES) + len(FAILURES)
    print(f"\nTEST_CALC_LOOP {len(PASSES)}/{total} passed")
    if FAILURES:
        print(f"FAILURES: {FAILURES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
