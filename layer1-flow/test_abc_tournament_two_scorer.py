#!/usr/bin/env python3
"""test_abc_tournament_two_scorer: independent correctness tests for
the two-scorer ABC tournament variant (layer 1, one net, micro=fat +
macro=lean, two independent scorer instances).

Covers:
  1  the two scorers are independent instances (mutating one does
     not affect the other: separate caches, separate eval counts,
     separate yardsticks)
  2  micro scorer picks the biggest (constructed case, known sizes)
  3  macro scorer picks the leanest gate-passer from the fattest
     champion
  4  the net's prediction (not measurement, not chance) determines
     the winner in each tournament (misaligned stub, micro and macro)
  5  a full fat-then-lean cycle runs (4 rounds, seed 11, real net),
     the lean champion passes the gate every round, and the cycle
     reproduces the single-scorer results on the same seed
  6  the real net's predictions drive the winner (wiring, after
     training the head so predictions differentiate)
  7  MARKETPLACE: the macro scorer ranks by PROFIT, not size (same
     inversion as the single-scorer test: smaller candidate with
     spammed moves loses to a larger candidate with cheap moves;
     the micro scorer has no market)
  8  MARKETPLACE: the two-scorer cycle's macro candidates include a
     single banked macro, and the lean champion's post-round eval
     does not re-record in the macro market (record=False), so the
     two-scorer run stays identical to the single-scorer run

Run: PYTHONHASHSEED=0 python3 test_abc_tournament_two_scorer.py
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from abc_tournament import (StubPredictor, TournamentPredictor,
                            actual_distribution, evaluate_candidate,
                            macro_candidates, size_of)
from abc_tournament_two_scorer import (MacroScorer, MicroScorer,
                                       TwoScorerABCTournament,
                                       compare_to_single_scorer,
                                       run_two_scorer_cycle)
from macro_bank import MacroBank
from marketplace import Marketplace
from mutation import DONOR_D0, SEED_M0
from net_policy import EditPolicy
from net_tokens import TokenBook
from run_crunch import STOCK_MACROS
from run_design_b import build_probes

N_TESTS = 0
N_PASS = 0
FAILURES = []


def check(name, cond, detail=""):
    global N_TESTS, N_PASS
    N_TESTS += 1
    if cond:
        N_PASS += 1
        print(f"PASS {name}" + (f": {detail}" if detail else ""))
    else:
        FAILURES.append(name)
        print(f"FAIL {name}" + (f": {detail}" if detail else ""))


# Constructed candidates with known, measured sizes (same as the
# single-scorer tests: all three pass the gate; sizes distinct).
MICRO_CANDS = [
    ("EXPAND_POW", "DISTRIBUTE", "COLLECT"),                    # M0, size 168
    ("EXPAND_POW", "DISTRIBUTE", "COLLECT", "COLLECT"),          # size 169
    ("EXPAND_POW", "DISTRIBUTE", "COLLECT", "DISTRIBUTE"),       # size 174
]
MICRO_SIZES = [168, 169, 174]
FAT_CHAMP = ("EXPAND_POW", "DISTRIBUTE", "COLLECT", "DISTRIBUTE")  # size 174


def main():
    probes = build_probes()
    base = SEED_M0

    # --- 1. the two scorers are independent instances.
    micro = MicroScorer(probes=probes)
    macro = MacroScorer(probes=probes)
    check("t1_distinct_objects", micro is not macro and micro.cache is not macro.cache)
    check("t1_yardsticks", micro.yardstick == "fat" and macro.yardstick == "lean",
          f"micro={micro.yardstick} macro={macro.yardstick}")
    check("t1_labels", micro.label == "micro" and macro.label == "macro")
    # Evaluating through micro does not touch macro's state.
    r_micro = micro.evaluate(MICRO_CANDS[0], label="t1")
    check("t1_micro_evaluated", micro.eval_count == 1 and len(micro.cache) == 1)
    check("t1_macro_untouched", macro.eval_count == 0 and len(macro.cache) == 0,
          f"macro eval_count={macro.eval_count} cache={len(macro.cache)}")
    # Macro evaluating the SAME candidate is a fresh evaluation, not
    # a reuse of the micro scorer's result.
    r_macro = macro.evaluate(MICRO_CANDS[0], label="t1")
    check("t1_macro_own_evaluation", macro.eval_count == 1,
          f"macro eval_count={macro.eval_count} (must be 1, not a shared hit)")
    check("t1_same_values", r_micro["size"] == r_macro["size"] == 168 and
          r_micro["gate_pass"] == r_macro["gate_pass"] is True)
    check("t1_micro_count_unchanged", micro.eval_count == 1,
          f"micro eval_count={micro.eval_count} (macro's work must not touch it)")
    # Clearing one cache leaves the other intact.
    micro.clear_cache()
    check("t1_clear_isolated", len(micro.cache) == 0 and len(macro.cache) == 1,
          f"micro cache={len(micro.cache)} macro cache={len(macro.cache)}")
    # A cached re-evaluation does not re-count.
    macro.evaluate(MICRO_CANDS[0], label="t1")
    check("t1_cache_hit_no_recount", macro.eval_count == 1,
          f"macro eval_count={macro.eval_count} after a cache hit")

    # --- 2. micro scorer picks the biggest (stub predicts in size order).
    evals = [evaluate_candidate(c, probes) for c in MICRO_CANDS]
    check("t2_sizes_known", [e["size"] for e in evals] == MICRO_SIZES,
          f"sizes={[e['size'] for e in evals]}")
    check("t2_all_pass_gate", all(e["gate_pass"] for e in evals))
    stub = StubPredictor(pred_fat=[1.0, 2.0, 3.0])  # highest = biggest
    t2 = TwoScorerABCTournament(stub, MicroScorer(probes=probes))
    res = t2.run(base, MICRO_CANDS, "fat", label="t2")
    check("t2_micro_picks_biggest", res["winner_seq"] == MICRO_CANDS[2],
          f"winner={res['winner_seq']}")
    check("t2_scorer_label", res["scorer"] == "micro")
    check("t2_accuracy", res["accuracy"] == 1.0, f"accuracy={res['accuracy']}")

    # --- 3. macro scorer picks the leanest gate-passer.
    macs = macro_candidates(FAT_CHAMP, k=3)
    check("t3_macro_cands", len(macs) == 3, f"cands={macs}")
    mevals = [evaluate_candidate(c, probes) for c in macs]
    order = sorted(range(3), key=lambda i: mevals[i]["size"])
    pred_lean = [0.0] * 3
    for rank, i in enumerate(order):
        pred_lean[i] = float(3 - rank)
    stub3 = StubPredictor(pred_fat=[1.0, 1.0, 1.0], pred_lean=pred_lean)
    t3 = TwoScorerABCTournament(stub3, MacroScorer(probes=probes))
    res3 = t3.run(FAT_CHAMP, macs, "lean", label="t3")
    leanest = min((i for i, e in enumerate(mevals) if e["gate_pass"]),
                  key=lambda i: mevals[i]["size"])
    check("t3_macro_picks_leanest", res3["winner_idx"] == leanest,
          f"winner={res3['winner_seq']} size={mevals[res3['winner_idx']]['size']}")
    check("t3_scorer_label", res3["scorer"] == "macro")
    check("t3_macro_leaner_than_fat",
          mevals[res3["winner_idx"]]["size"] < size_of(FAT_CHAMP, probes))

    # --- 4. prediction (not measurement) determines the winner, in
    # BOTH tournaments. Stub deliberately misaligned: predicts the
    # SMALLEST measured candidate highest in the micro tournament,
    # and the LARGEST measured highest in the macro tournament.
    stub4 = StubPredictor(pred_fat=[3.0, 2.0, 1.0])
    res4 = TwoScorerABCTournament(stub4, MicroScorer(probes=probes)).run(
        base, MICRO_CANDS, "fat", label="t4-micro")
    check("t4_micro_prediction_decides", res4["winner_seq"] == MICRO_CANDS[0],
          f"winner={res4['winner_seq']} (smallest measured, highest predicted)")
    check("t4_micro_accuracy_zero", res4["accuracy"] == 0.0,
          f"accuracy={res4['accuracy']}")
    # Macro: predict the largest macro candidate highest on lean.
    order4 = sorted(range(3), key=lambda i: mevals[i]["size"], reverse=True)
    pred_lean4 = [0.0] * 3
    for rank, i in enumerate(order4):
        pred_lean4[i] = float(3 - rank)
    stub4b = StubPredictor(pred_fat=[1.0, 1.0, 1.0], pred_lean=pred_lean4)
    res4b = TwoScorerABCTournament(stub4b, MacroScorer(probes=probes)).run(
        FAT_CHAMP, macs, "lean", label="t4-macro")
    largest = max((i for i, e in enumerate(mevals) if e["gate_pass"]),
                  key=lambda i: mevals[i]["size"])
    check("t4_macro_prediction_decides", res4b["winner_idx"] == largest,
          f"winner={res4b['winner_seq']} (largest measured, highest predicted lean)")
    check("t4_macro_accuracy_zero", res4b["accuracy"] == 0.0,
          f"accuracy={res4b['accuracy']}")

    # --- 5. full fat-then-lean cycle, real net, 4 rounds, seed 11;
    # lean passes the gate every round; reproduces the single-scorer
    # results on the same seed.
    rng = random.Random(11)
    policy = EditPolicy(seed=11)
    predictor = TournamentPredictor(policy, probes, book=TokenBook(),
                                    bank=MacroBank(cap=8))
    micro_s = MicroScorer(probes=probes)
    macro_s = MacroScorer(probes=probes)
    records = run_two_scorer_cycle(base, predictor, micro_s, macro_s,
                                   DONOR_D0, rng, rounds=4, label="t5")
    check("t5_cycle_4_rounds", len(records) == 4)
    check("t5_lean_passes_gate_every_round",
          all(rec["lean_eval"]["gate_pass"] for rec in records),
          f"gates={[rec['lean_eval']['gate_pass'] for rec in records]}")
    check("t5_fat_passes_gate_every_round",
          all(rec["fat_eval"]["gate_pass"] for rec in records))
    accs = [t["accuracy"] for rec in records for t in (rec["micro"], rec["macro"])
            if t is not None and t["accuracy"] is not None]
    # Accuracy count is variable, not fixed at 8: with the
    # marketplace hook-up the lean champion can collapse to a single
    # macro, and the micro phase from a single-macro base can produce
    # zero gate-passing candidates, so that tournament records no
    # accuracy. Count must equal the number of tournaments that had
    # at least one eligible candidate. (Same change as s5 in the
    # single-scorer tests.)
    expected_n_acc = sum(
        (1 if rec["micro"]["eligible"] else 0) +
        (1 if rec["macro"] is not None and rec["macro"]["eligible"] else 0)
        for rec in records)
    check("t5_accuracy_recorded",
          len(accs) == expected_n_acc and all(a in (0.0, 1.0) for a in accs),
          f"accuracies={accs} expected_n={expected_n_acc}")
    print("  cycle sizes per round:",
          [(rec["fat_eval"]["size"], rec["lean_eval"]["size"]) for rec in records])
    print("  cycle mean accuracy:", sum(accs) / len(accs) if accs else None)
    print(f"  scorer eval counts: micro={micro_s.eval_count} macro={macro_s.eval_count}")
    # Comparison against the single-scorer run (same seed, same rounds).
    runs_for_cmp = [{
        "seed": 11,
        "records": [{
            "round": rec["round"],
            "fat_champ": list(rec["fat_champ"]),
            "fat_size": rec["fat_eval"]["size"],
            "lean_champ": list(rec["lean_champ"]),
            "lean_size": rec["lean_eval"]["size"],
        } for rec in records],
    }]
    cmp_res = compare_to_single_scorer(
        runs_for_cmp, os.path.join(HERE, "abc_tournament_results.json"))
    check("t5_comparison_ran", cmp_res.get("compared") is True,
          f"comparison={cmp_res.get('summary')}")
    if cmp_res.get("compared"):
        summ = cmp_res["summary"]
        check("t5_matches_single_scorer", summ.get("identical") is True,
              f"rounds_identical={summ.get('rounds_identical')}/{summ.get('rounds_compared')}")
        for r in cmp_res["rounds"]:
            print(f"    round {r['round']}: fat two={r['fat_size_two']} one={r['fat_size_one']} "
                  f"match={r['fat_champ_match']} | lean two={r['lean_size_two']} "
                  f"one={r['lean_size_one']} match={r['lean_champ_match']}")

    # --- 6. real net wiring: after training, the winner follows the
    # net's own (differentiated) predictions, through the micro scorer.
    policy6 = EditPolicy(seed=11)
    pred6 = TournamentPredictor(policy6, probes, book=TokenBook(),
                                bank=MacroBank(cap=8))
    base_size = size_of(base, probes)
    ctx = pred6.base_context(base)
    for _ in range(3):
        groups = []
        for c in MICRO_CANDS:
            p = pred6.predict(c, base, ctx)
            e = evaluate_candidate(c, probes)
            groups.append((p["pstate"], actual_distribution(e, base_size)))
        pred6.train(groups)
    res6 = TwoScorerABCTournament(pred6, MicroScorer(probes=probes)).run(
        base, MICRO_CANDS, "fat", label="t6")
    pf = res6["pred_fat"]
    check("t6_predictions_differentiated", len(set(round(v, 3) for v in pf)) > 1,
          f"pred_fat={[round(v, 3) for v in pf]}")
    eligible6 = res6["eligible"]
    argmax_pred = max(eligible6, key=lambda i: (pf[i], -i))
    check("t6_winner_follows_prediction", res6["winner_idx"] == argmax_pred,
          f"winner_idx={res6['winner_idx']} argmax_pred={argmax_pred}")

    # --- 7. MARKETPLACE: the macro scorer ranks by PROFIT, not size.
    # Same inversion as the single-scorer test (s8): MACRO2 spammed
    # to price 5.0, so the smaller MACRO2 has the lower profit and
    # the larger MACRO3 the higher. Stub predicts lean in profit
    # order; winner must be MACRO3, measured-best MACRO3, accuracy 1.
    profit_cands = [("MACRO2",), ("MACRO3",), ("MACRO4",)]
    pevals = [evaluate_candidate(c, probes) for c in profit_cands]
    check("t7_all_pass_gate", all(e["gate_pass"] for e in pevals))
    check("t7_sizes_ordered", [e["size"] for e in pevals] == [176, 224, 183],
          f"sizes={[e['size'] for e in pevals]}")
    market7 = Marketplace()
    for _ in range(20):
        market7.record(("MACRO2",))
    macro7 = MacroScorer(probes=probes, market=market7)
    stub7 = StubPredictor(pred_fat=[1.0, 1.0, 1.0], pred_lean=[1.0, 3.0, 2.0])
    res7 = TwoScorerABCTournament(stub7, macro7).run(
        base, profit_cands, "lean", label="t7")
    check("t7_profits_inverted",
          [round(p, 2) for p in res7["profits"]] == [-3.20, 2.80, 1.55],
          f"profits={[round(p, 2) for p in res7['profits']]}")
    check("t7_winner_is_profit_best", res7["winner_seq"] == ("MACRO3",),
          f"winner={res7['winner_seq']} (larger, higher profit)")
    check("t7_measured_best_is_profit_best", res7["measured_best_idx"] == 1,
          f"measured_best_idx={res7['measured_best_idx']}")
    check("t7_accuracy_one", res7["accuracy"] == 1.0,
          f"accuracy={res7['accuracy']}")
    check("t7_scorer_label", res7["scorer"] == "macro")
    # The micro scorer has NO market (no profit pricing on fat).
    check("t7_micro_has_no_market", MicroScorer(probes=probes).market is None)

    # --- 8. MARKETPLACE: the two-scorer cycle's macro candidates
    # include a single banked macro, and the lean champion's
    # post-round eval does not re-record in the macro market.
    bank8 = MacroBank(cap=8)
    macs8 = macro_candidates(FAT_CHAMP, k=3, bank=bank8,
                             stock_macros=STOCK_MACROS)
    check("t8_three_candidates", len(macs8) == 3, f"cands={macs8}")
    check("t8_two_drops_one_banked",
          macs8[:2] == macro_candidates(FAT_CHAMP, k=3)[:2] and
          len(macs8[2]) == 1 and macs8[2][0] in STOCK_MACROS,
          f"cands={macs8}")
    check("t8_banked_is_single_macro", macs8[2] == ("MACRO2",),
          f"banked={macs8[2]}")
    # record=False: evaluating an already-recorded sequence does not
    # move the market (prices unchanged), but the eval still carries
    # current pricing.
    m8 = Marketplace()
    for _ in range(20):
        m8.record(("MACRO2",))
    sc8 = MacroScorer(probes=probes, market=m8)
    e_before = sc8.evaluate(("MACRO2",), label="t8")
    price_before = m8.price("MACRO2")
    e_after = sc8.evaluate(("MACRO2",), label="t8", record=False)
    check("t8_record_false_no_price_move",
          m8.price("MACRO2") == price_before,
          f"price={m8.price('MACRO2')} (must stay {price_before})")
    check("t8_record_false_still_priced",
          e_after.get("avg_cost") is not None and e_after.get("profit") is not None,
          f"avg_cost={e_after.get('avg_cost')} profit={e_after.get('profit')}")

    print(f"TEST_ABC_TOURNAMENT_TWO_SCORER {N_PASS}/{N_TESTS} passed")
    if FAILURES:
        print("FAILURES:", FAILURES)
        sys.exit(1)


if __name__ == "__main__":
    main()
