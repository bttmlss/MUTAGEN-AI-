#!/usr/bin/env python3
"""test_code_loop: independent tests for the CODE shipped loop
(code_loop.py) and its batch generation (code_mutation.py).
Run: PYTHONHASHSEED=0 python3 test_code_loop.py. Prints PASS/FAIL
per check and a summary. Exit code 0 iff all pass.

Proves (the brief's acceptance item 2, each by a constructed case
except the loop smoke):
  (a) micro ranks by PROFIT (not bounty): a cheap 1.0-bounty
      candidate beats an expensive 1.5-bounty candidate.
  (b) crunch banks a winner: a dominating 2-move chain mints a
      CRUNCH<n> entry and the bank grows.
  (c) macro uses stock + banked: the macro variants include stock
      moves AND a banked CRUNCH<n> combo.
  (d) eviction fires at cap 8: the 9th combo evicts the worst
      punch; a weaker 10th is rejected.
  (e) a crossover of two gate-passing programs can produce a
      gate-passing child (dead-binding splice primitive + the
      crossover() search, both constructed).
Plus the market discipline (feature reads never move the market;
evaluation does) and a 2-round loop smoke with determinism.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from expr import Add, Const, Let, Var, render
from code_abc_tournament import code_gate
from code_bloat import bloat, generate_challenge
from code_complexity import complexity_vector, dominates
from code_loop import (
    CodeLoopBank, crunch_micro_champ, evaluate_mp, macro_phase,
    micro_phase, rank_profit, run_seed)
from code_marketplace import CodeMarketplace, features_for_candidate
from code_mutation import (
    CROSSOVER, apply_move_sequence, code_macro_variants,
    crossover, dead_binding_splices)
from code_simplify_bank import SimplifyBank
from code_simplify_moves import move_results

FAILURES = []


def check(name, cond, detail):
    if cond:
        print(f"PASS {name}: {detail}", flush=True)
    else:
        print(f"FAIL {name}: {detail}", flush=True)
        FAILURES.append(name)


# ---------------------------------------------------------------- (a) micro ranks by profit


def t1_micro_ranks_by_profit():
    # Base with both a REMOVE_UNUSED site and a CONSTANT_FOLD site.
    # Both moves dominate (bounty 1.5); a bloated child does not
    # (bounty 1.0). Pre-inflate REMOVE_UNUSED so it is expensive.
    base = Let("u", Add((Const(1), Const(2))), Var("x"))
    market = CodeMarketplace()
    for _ in range(5):
        market.record(("REMOVE_UNUSED",))  # price 2.0
    a_prog = move_results(base, "REMOVE_UNUSED")[0]    # x
    b_prog = move_results(base, "CONSTANT_FOLD")[0]    # let u = 3 in x
    c_prog = Let("w", Const(9), base)                  # bloated child
    assert code_gate(base, a_prog)[0] and code_gate(base, b_prog)[0]
    assert code_gate(base, c_prog)[0]
    assert dominates(complexity_vector(a_prog), complexity_vector(base))
    assert dominates(complexity_vector(b_prog), complexity_vector(base))
    assert not dominates(complexity_vector(c_prog), complexity_vector(base))
    a = evaluate_mp(a_prog, base, ("REMOVE_UNUSED",), market)
    b = evaluate_mp(b_prog, base, ("CONSTANT_FOLD",), market)
    c = evaluate_mp(c_prog, base, (CROSSOVER,), market)
    check("t1_a_profit_is_bounty_minus_cost",
          abs(a["profit"] - (1.5 - 2.2)) < 1e-9
          and abs(b["profit"] - (1.5 - 1.2)) < 1e-9,
          f"A profit={a['profit']:.2f} (1.5-2.2), "
          f"B profit={b['profit']:.2f} (1.5-1.2)")
    ranked = sorted([a, b, c], key=rank_profit)
    check("t1_cheap_beats_expensive_same_bounty",
          ranked[0] is b and ranked[0]["seq"] == ["CONSTANT_FOLD"],
          f"order={[v['seq'] for v in ranked]}")
    check("t1_cheap_low_bounty_beats_expensive_high_bounty",
          ranked[1] is c and c["bounty"] == 1.0 and a["bounty"] == 1.5,
          f"middle={c['seq']} bounty={c['bounty']} profit={c['profit']:.2f} "
          f"beats A bounty={a['bounty']} profit={a['profit']:.2f} — "
          f"profit, not bounty, ranks")
    check("t1_expensive_champ_last",
          ranked[2] is a,
          f"last={[ranked[2]['seq']]} profit={ranked[2]['profit']:.2f}")


# ---------------------------------------------------------------- (b) crunch banks a winner


def t2_crunch_banks_winner():
    base, _ = generate_challenge("C1", "mixed", 11)
    held, _ = generate_challenge("C1", "heldout_unused", 999)
    market = CodeMarketplace()
    bank = CodeLoopBank(cap=8, prefix="CRUNCH")
    seq = ("CONSTANT_FOLD", "INLINE_LET")
    chain_prog = apply_move_sequence(base, seq)
    assert chain_prog is not None
    champ = evaluate_mp(chain_prog, base, seq, market)
    check("t2_chain_champ_dominates",
          champ["gate_pass"] and champ["bounty"] == 1.5,
          f"chain {render(chain_prog)} vec={champ['vector']} "
          f"bounty={champ['bounty']}")
    rec = crunch_micro_champ(champ, base, held, bank, 1)
    check("t2_crunch_banks",
          rec["name"] == "CRUNCH1" and len(bank) == 1,
          f"crunch={rec}")
    check("t2_crunch_combo_and_fire_rate",
          bank.entries["CRUNCH1"]["combo"] == seq
          and rec["fire_rate"] == 0.5 and rec["punch"] == 1.0,
          f"combo={bank.entries['CRUNCH1']['combo']} "
          f"fire_rate={rec['fire_rate']} (base fires, held-out has "
          f"no CONSTANT_FOLD site) punch={rec['punch']}")
    rec2 = crunch_micro_champ(champ, base, held, bank, 2)
    check("t2_crunch_duplicate_rejected",
          rec2["name"] is None and len(bank) == 1,
          f"second crunch of the same combo: {rec2['reason']}")
    # A length-1 champion (a point edit) is never crunched.
    single = evaluate_mp(move_results(base, "INLINE_LET")[0], base,
                         ("INLINE_LET",), market)
    rec3 = crunch_micro_champ(single, base, held, bank, 3)
    check("t2_crunch_single_move_refused",
          rec3["name"] is None and "too short" in rec3["reason"]
          and len(bank) == 1,
          f"point-edit champ: {rec3['reason']}")
    # A single-type pair is never crunched either.
    pair_prog = apply_move_sequence(base, ("INLINE_LET", "INLINE_LET"))
    pair = evaluate_mp(pair_prog, base, ("INLINE_LET", "INLINE_LET"),
                       market)
    rec4 = crunch_micro_champ(pair, base, held, bank, 4)
    check("t2_crunch_single_type_refused",
          rec4["name"] is None and "single move type" in rec4["reason"]
          and len(bank) == 1,
          f"(INLINE_LET, INLINE_LET) fires on both probes but is "
          f"one move type: {rec4['reason']}")


# ---------------------------------------------------------------- (c) macro uses stock + banked


def t3_macro_uses_stock_and_banked():
    base, _ = generate_challenge("C1", "mixed", 11)
    bank = CodeLoopBank(cap=8, prefix="CRUNCH")
    name, _ = bank.add(("CONSTANT_FOLD", "INLINE_LET"), 1.0, 0.5, 1)
    assert name == "CRUNCH1"
    variants = code_macro_variants(base, bank)
    names = [n for _p, _s, n in variants]
    check("t3_macro_has_stock_moves",
          "CONSTANT_FOLD" in names and "INLINE_LET" in names,
          f"variant names={names}")
    check("t3_macro_has_banked_combo",
          "CRUNCH1" in names,
          f"variant names={names} (banked combo present)")
    crunched = [p for p, s, n in variants if n == "CRUNCH1"][0]
    check("t3_banked_variant_is_the_chain_result",
          render(crunched) == render(
              apply_move_sequence(base, ("CONSTANT_FOLD", "INLINE_LET")))
          and [s for _p, s, n in variants if n == "CRUNCH1"][0]
          == ("CRUNCH1",),
          f"CRUNCH1 variant={render(crunched)} seq=('CRUNCH1',)")
    _evals, champ, _acc = macro_phase(base, bank, CodeMarketplace())
    check("t3_macro_champ_is_single_item",
          champ is not None and len(champ["seq"]) == 1,
          f"macro champ seq={champ['seq'] if champ else None} "
          f"profit={champ['profit'] if champ else None}")


# ---------------------------------------------------------------- (d) eviction at cap 8


def t4_eviction_at_cap_8():
    bank = CodeLoopBank(cap=8, prefix="CRUNCH")
    combos = [("REMOVE_UNUSED", "CONSTANT_FOLD"),
              ("REMOVE_UNUSED", "INLINE_LET"),
              ("DEDUP_LET", "CONSTANT_FOLD"),
              ("DEDUP_LET", "INLINE_LET"),
              ("CONSTANT_FOLD", "INLINE_LET"),
              ("CONSTANT_FOLD", "BRANCH_FOLD"),
              ("IDENTITY_REDUCE", "INLINE_LET"),
              ("IDENTITY_REDUCE", "BRANCH_FOLD")]
    for i, combo in enumerate(combos):
        name, evicted = bank.add(combo, float(i + 1), 0.5, 1)
        assert name is not None, f"add {combo} failed"
    check("t4_bank_fills_to_8",
          len(bank) == 8,
          f"bank size={len(bank)} after 8 adds")
    ninth = ("BRANCH_FOLD", "REMOVE_UNUSED")
    name9, evicted9 = bank.add(ninth, 9.0, 1.0, 2)
    combos_left = {tuple(e["combo"]) for e in bank.entries.values()}
    check("t4_ninth_evicts_worst_punch",
          name9 is not None and len(bank) == 8
          and evicted9 is not None
          and ("REMOVE_UNUSED", "CONSTANT_FOLD") not in combos_left
          and ninth in combos_left,
          f"9th (punch 9.0) banked as {name9}, evicted {evicted9}; "
          f"worst-punch combo (punch 1.0) gone; size still 8")
    check("t4_eviction_recorded",
          len(bank.evictions) == 1 and bank.evictions[0][0] == evicted9,
          f"evictions={bank.evictions}")
    name10, _ = bank.add(("BRANCH_FOLD", "DEDUP_LET"), 0.5, 0.5, 3)
    check("t4_weaker_tenth_rejected",
          name10 is None and len(bank) == 8,
          f"10th (punch 0.5, below worst) rejected; size still 8")
    name11, _ = bank.add(ninth, 9.0, 1.0, 4)
    check("t4_duplicate_rejected",
          name11 is None and len(bank) == 8,
          "re-adding an already-banked combo is rejected")


# ---------------------------------------------------------------- (e) crossover


def t5_crossover_produces_gate_passer():
    base, _ = generate_challenge("C1", "mixed", 11)
    donor = bloat(base, random.Random(99), "mixed")
    check("t5_both_parents_gate_pass",
          code_gate(base, base)[0] and code_gate(base, donor)[0]
          and render(donor) != render(base),
          f"donor={render(donor)[:60]} gate-passes vs base")
    # (i) The dead-binding splice primitive, deterministic.
    recip = Let("u9", Add((Var("x"), Const(5))), base)
    assert code_gate(base, recip)[0]
    kids = dead_binding_splices(recip, donor)
    check("t5_dead_binding_splice_children_exist",
          len(kids) >= 1,
          f"{len(kids)} dead-binding splice children")
    check("t5_dead_binding_splice_children_gate_pass",
          all(code_gate(base, k)[0] for k in kids),
          f"all {len(kids)} children gate-pass vs base (binding "
          f"unused, so behavior cannot change through it)")
    # (ii) The crossover() search, fixed seeds.
    got = None
    for s in (0, 1, 2):
        got = crossover(base, donor, base, random.Random(s))
        if got is not None:
            break
    check("t5_crossover_returns_gate_passer",
          got is not None and code_gate(base, got[0])[0]
          and got[1] == (CROSSOVER,),
          f"child={render(got[0])[:70] if got else None} "
          f"seq={got[1] if got else None} gate-passes vs base")


# ---------------------------------------------------------------- market discipline


def t6_feature_reads_never_move_market():
    base, _ = generate_challenge("C1", "mixed", 11)
    cand = move_results(base, "INLINE_LET")[0]
    market = CodeMarketplace()
    market.record(("INLINE_LET",))
    market.record(("CONSTANT_FOLD",))
    before = dict(market.usage)
    sb = SimplifyBank()
    f1 = features_for_candidate(base, cand, market, bank=sb)
    f2 = features_for_candidate(base, cand, market, bank=sb)
    check("t6_feature_reads_never_record",
          market.usage == before and f1 == f2,
          f"usage before={before} after={market.usage}; "
          f"features stable: {f1}")
    ev = evaluate_mp(cand, base, ("INLINE_LET",), market)
    check("t6_evaluation_does_move_market",
          market.usage.get("INLINE_LET", 0) == before["INLINE_LET"] + 1,
          f"evaluating a candidate records it: usage now "
          f"{market.usage} (profit={ev['profit']:.2f})")


# ---------------------------------------------------------------- loop smoke


def t7_loop_smoke_and_determinism():
    recs, summary = run_seed(11, rounds=2, clean="C1", family="mixed",
                             verbose=False)
    check("t7_two_rounds_run",
          len(recs) == 2,
          f"records={len(recs)}")
    check("t7_summary_fields_present",
          summary["mean_accuracy"] is not None
          and summary["final_vs_original_gate"] is True
          and isinstance(summary["loop_bank_size"], int),
          f"mean_accuracy={summary['mean_accuracy']} "
          f"final_gate={summary['final_vs_original_gate']} "
          f"loop_bank={summary['loop_bank_size']}/8 "
          f"lean_gate={summary['lean_gate_pass']}")
    recs2, summary2 = run_seed(11, rounds=2, clean="C1", family="mixed",
                               verbose=False)
    check("t7_deterministic",
          summary2["final_base"] == summary["final_base"]
          and [r["micro"]["champ_seq"] for r in recs2]
          == [r["micro"]["champ_seq"] for r in recs],
          f"same seed twice -> same final base "
          f"'{summary['final_base'][:40]}'")
    check("t7_micro_phase_runs",
          all(r["micro"]["variants"] >= 1 for r in recs),
          f"micro variants per round="
          f"{[r['micro']['variants'] for r in recs]}")


def main():
    t1_micro_ranks_by_profit()
    t2_crunch_banks_winner()
    t3_macro_uses_stock_and_banked()
    t4_eviction_at_cap_8()
    t5_crossover_produces_gate_passer()
    t6_feature_reads_never_move_market()
    t7_loop_smoke_and_determinism()
    total = 4 + 6 + 4 + 5 + 4 + 2 + 4  # t1..t7 checks = 29
    print(f"TEST_CODE_LOOP {total - len(FAILURES)}/{total} passed")
    if FAILURES:
        print(f"FAILURES: {FAILURES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
