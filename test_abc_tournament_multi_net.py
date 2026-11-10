#!/usr/bin/env python3
"""test_abc_tournament_multi_net: independent correctness tests for
the ABC tournament multi-net system (one net per marketplace, nets
synergize via averaged predictions + agreement bonus).

Covers:
  1  two nets are separate instances (training one does not change
     the other's weights; the trained net's weights DO change)
  2  two marketplaces are independent (recording in the micro
     market does not affect macro prices; separate eval counts
     and caches)
  3  combined prediction is the average of the two nets' predictions
     (constructed case, disagreeing stubs, no bonus)
  4  synergy bonus fires exactly when both nets agree on the top
     eligible candidate (and only then)
  5  micro still picks the biggest (constructed case, known sizes);
     the micro market records the candidates
  6  macro still ranks by PROFIT, not size (spammed MACRO2 loses
     to larger MACRO3; same inversion as the single-net s8)
  7  a full fat-then-lean cycle runs (4 rounds, seed 11, real nets)
     and the lean champion passes the gate every round
  8  the winner follows the COMBINED prediction (misaligned stubs:
     smallest measured predicted highest by both nets -> winner is
     the smallest, accuracy 0.0)

Run: PYTHONHASHSEED=0 python3 test_abc_tournament_multi_net.py
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

from abc_tournament import StubPredictor, TournamentPredictor
from abc_tournament_multi_net import (MultiNetTournament,
                                      run_multi_net_cycle)
from abc_tournament_two_scorer import MacroScorer, Scorer
from macro_bank import MacroBank
from marketplace import Marketplace
from mutation import DONOR_D0, SEED_M0
from net_policy import EditPolicy
from net_tokens import TokenBook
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


def _snap_params(policy):
    """Deep copy of a policy's weights, for before/after compares.
    NOTE: the shape head lives in policy.shape_params (Wm, bm, Wsp,
    bsp), NOT in policy.params (Ws, Wa, b, v) — update_shape trains
    the head, so both dicts must be snapshotted."""
    out = {("params", k): v.copy() for k, v in policy.params.items()}
    out.update({("shape", k): v.copy()
                for k, v in policy.shape_params.items()})
    return out


def _params_equal(a, b):
    return all(np.array_equal(a[k], b[k]) for k in a)


def _total_change(a, b):
    return float(sum(np.abs(a[k] - b[k]).sum() for k in a))


def main():
    probes = build_probes()
    base = tuple(SEED_M0)  # M0 = (EXPAND_POW, DISTRIBUTE, COLLECT)

    # --- 1. Two nets are separate instances.
    pol_micro = EditPolicy(seed=11)
    pol_macro = EditPolicy(seed=1011)
    check("t1_policies_start_different",
          not _params_equal(pol_micro.params, pol_macro.params),
          "different seeds -> different weights")
    book1 = TokenBook()
    bank1 = MacroBank(cap=8)
    pred_micro = TournamentPredictor(pol_micro, probes, book=book1, bank=bank1)
    pred_macro = TournamentPredictor(pol_macro, probes, book=book1, bank=bank1)
    micro_scorer1 = Scorer(probes=probes, yardstick="fat", label="micro",
                           market=Marketplace())
    macro_scorer1 = MacroScorer(probes=probes, label="macro")
    tourney1 = MultiNetTournament(pred_micro, pred_macro,
                                  micro_scorer1, macro_scorer1)
    cands1 = [tuple(c) for c in
              __import__("abc_tournament").micro_candidates(
                  base, DONOR_D0, random.Random(11), k=3)]
    res1 = tourney1.run(base, cands1, "fat", label="t1")
    check("t1_train_records_exist", len(res1["train_records_micro"]) == 3,
          f"records={len(res1['train_records_micro'])}")
    before_macro = _snap_params(pol_macro)
    before_micro = _snap_params(pol_micro)
    pred_micro.train(res1["train_records_micro"])
    check("t1_train_micro_leaves_macro_unchanged",
          _params_equal(before_macro, _snap_params(pol_macro)),
          "macro weights bit-identical after micro training")
    check("t1_train_micro_changes_micro",
          _total_change(before_micro, _snap_params(pol_micro)) > 0.0,
          f"total change={_total_change(before_micro, _snap_params(pol_micro)):.6g}")

    # --- 2. Two marketplaces are independent.
    micro_market = Marketplace()
    macro_market = Marketplace()
    for _ in range(20):
        micro_market.record(("MACRO2",))
    check("t2_micro_price_moved", micro_market.avg_cost(("MACRO2",)) == 5.0,
          f"micro avg_cost={micro_market.avg_cost(('MACRO2',))}")
    check("t2_macro_price_untouched", macro_market.avg_cost(("MACRO2",)) == 1.0,
          f"macro avg_cost={macro_market.avg_cost(('MACRO2',))}")
    micro_scorer2 = Scorer(probes=probes, yardstick="fat", label="micro",
                           market=micro_market)
    macro_scorer2 = MacroScorer(probes=probes, market=macro_market)
    seq2 = tuple(SEED_M0)
    micro_scorer2.evaluate(seq2)
    check("t2_eval_counts_independent",
          micro_scorer2.eval_count == 1 and macro_scorer2.eval_count == 0,
          f"micro={micro_scorer2.eval_count} macro={macro_scorer2.eval_count}")
    macro_scorer2.evaluate(seq2)
    check("t2_macro_eval_is_fresh",
          macro_scorer2.eval_count == 1,
          f"macro eval_count={macro_scorer2.eval_count} (no shared cache)")
    micro_scorer2.clear_cache()
    macro_scorer2.evaluate(seq2)
    check("t2_clear_micro_leaves_macro_cache",
          macro_scorer2.eval_count == 1,
          f"macro eval_count still {macro_scorer2.eval_count} after micro clear")

    # --- 3. Combined prediction is the average (stubs disagree: no bonus).
    stub_micro3 = StubPredictor(pred_fat=[1.0, 2.0, 3.0])
    stub_macro3 = StubPredictor(pred_fat=[3.0, 2.0, 1.0])
    t3 = MultiNetTournament(
        stub_micro3, stub_macro3,
        Scorer(probes=probes, yardstick="fat", label="micro", market=Marketplace()),
        MacroScorer(probes=probes, label="macro")).run(
        base, [base, base + ("COLLECT",), base + ("DISTRIBUTE",)], "fat", label="t3")
    check("t3_combined_is_average",
          [round(v, 6) for v in t3["combined"]] == [2.0, 2.0, 2.0],
          f"combined={t3['combined']}")
    check("t3_no_agreement", t3["agreement"] is False,
          f"top_micro={t3['top_micro']} top_macro={t3['top_macro']}")
    check("t3_no_bonus",
          t3["synergy_bonus_applied"] is False
          and [round(v, 6) for v in t3["combined_scored"]] == [2.0, 2.0, 2.0],
          f"combined_scored={t3['combined_scored']}")
    check("t3_winner_lowest_index_on_tie", t3["winner_idx"] == 0,
          f"winner_idx={t3['winner_idx']}")

    # --- 4. Synergy bonus fires exactly on agreement.
    stub_micro4 = StubPredictor(pred_fat=[1.0, 2.0, 3.0])
    stub_macro4 = StubPredictor(pred_fat=[1.0, 2.0, 3.0])
    t4 = MultiNetTournament(
        stub_micro4, stub_macro4,
        Scorer(probes=probes, yardstick="fat", label="micro", market=Marketplace()),
        MacroScorer(probes=probes, label="macro")).run(
        base, [base, base + ("COLLECT",), base + ("DISTRIBUTE",)], "fat", label="t4")
    check("t4_agreement_true", t4["agreement"] is True,
          f"top_micro={t4['top_micro']} top_macro={t4['top_macro']}")
    check("t4_bonus_applied", t4["synergy_bonus_applied"] is True)
    check("t4_bonus_value",
          [round(v, 6) for v in t4["combined_scored"]] == [1.0, 2.0, 3.10],
          f"combined_scored={t4['combined_scored']}")
    check("t4_winner_is_agreed", t4["winner_idx"] == 2,
          f"winner_idx={t4['winner_idx']}")

    # --- 5. Micro still picks the biggest; micro market records.
    stub_micro5 = StubPredictor(pred_fat=[1.0, 2.0, 3.0])
    stub_macro5 = StubPredictor(pred_fat=[1.0, 2.0, 3.0])
    micro_market5 = Marketplace()
    micro_scorer5 = Scorer(probes=probes, yardstick="fat", label="micro",
                           market=micro_market5)
    t5 = MultiNetTournament(
        stub_micro5, stub_macro5, micro_scorer5,
        MacroScorer(probes=probes, label="macro")).run(
        base, [base, base + ("COLLECT",), base + ("DISTRIBUTE",)], "fat", label="t5")
    check("t5_sizes_ordered",
          [e["size"] for e in t5["evals"]] == [168, 169, 174],
          f"sizes={[e['size'] for e in t5['evals']]}")
    check("t5_winner_is_biggest", t5["winner_seq"] == base + ("DISTRIBUTE",),
          f"winner={t5['winner_seq']}")
    check("t5_micro_market_recorded",
          micro_market5.avg_cost(base + ("DISTRIBUTE",)) > 1.0,
          f"avg_cost={micro_market5.avg_cost(base + ('DISTRIBUTE',)):.2f}")

    # --- 6. Macro still ranks by PROFIT, not size (s8 inversion).
    profit_cands = [("MACRO2",), ("MACRO3",), ("MACRO4",)]
    market6 = Marketplace()
    for _ in range(20):
        market6.record(("MACRO2",))
    stub_micro6 = StubPredictor(pred_fat=[1.0, 1.0, 1.0], pred_lean=[1.0, 3.0, 2.0])
    stub_macro6 = StubPredictor(pred_fat=[1.0, 1.0, 1.0], pred_lean=[1.0, 3.0, 2.0])
    t6 = MultiNetTournament(
        stub_micro6, stub_macro6,
        Scorer(probes=probes, yardstick="fat", label="micro", market=Marketplace()),
        MacroScorer(probes=probes, label="macro", market=market6)).run(
        base, profit_cands, "lean", label="t6")
    check("t6_profits_inverted",
          [round(p, 2) for p in t6["profits"]] == [-3.20, 2.80, 1.55],
          f"profits={[round(p, 2) for p in t6['profits']]}")
    check("t6_winner_is_profit_best", t6["winner_seq"] == ("MACRO3",),
          f"winner={t6['winner_seq']} (larger, higher profit)")
    check("t6_measured_best_is_profit_best", t6["measured_best_idx"] == 1,
          f"measured_best_idx={t6['measured_best_idx']}")
    check("t6_accuracy_one", t6["accuracy"] == 1.0,
          f"accuracy={t6['accuracy']}")

    # --- 7. Full fat-then-lean cycle runs, lean passes the gate.
    book7 = TokenBook()
    bank7 = MacroBank(cap=8)
    pred_micro7 = TournamentPredictor(EditPolicy(seed=11), probes,
                                     book=book7, bank=bank7)
    pred_macro7 = TournamentPredictor(EditPolicy(seed=1011), probes,
                                     book=book7, bank=bank7)
    micro_scorer7 = Scorer(probes=probes, yardstick="fat", label="micro",
                           market=Marketplace())
    macro_scorer7 = MacroScorer(probes=probes, label="macro")
    recs7 = run_multi_net_cycle(base, pred_micro7, pred_macro7,
                                micro_scorer7, macro_scorer7, DONOR_D0,
                                random.Random(11), rounds=4, label="t7")
    check("t7_four_rounds", len(recs7) == 4, f"rounds={len(recs7)}")
    check("t7_lean_gate_all",
          all(r["lean_eval"]["gate_pass"] for r in recs7),
          f"gates={[r['lean_eval']['gate_pass'] for r in recs7]}")
    check("t7_fat_sizes", [r["fat_eval"]["size"] for r in recs7],
          f"fat={[r['fat_eval']['size'] for r in recs7]} "
          f"lean={[r['lean_eval']['size'] for r in recs7]}")
    n_agree = sum(1 for r in recs7
                  for t in (r["micro"], r["macro"])
                  if t is not None and t["agreement"])
    n_tourn = sum(1 for r in recs7
                  for t in (r["micro"], r["macro"]) if t is not None)
    print(f"INFO t7 synergy: agreements {n_agree}/{n_tourn}")

    # --- 8. Winner follows the COMBINED prediction (misaligned stubs).
    stub_micro8 = StubPredictor(pred_fat=[3.0, 2.0, 1.0])
    stub_macro8 = StubPredictor(pred_fat=[3.0, 2.0, 1.0])
    t8 = MultiNetTournament(
        stub_micro8, stub_macro8,
        Scorer(probes=probes, yardstick="fat", label="micro", market=Marketplace()),
        MacroScorer(probes=probes, label="macro")).run(
        base, [base, base + ("COLLECT",), base + ("DISTRIBUTE",)], "fat", label="t8")
    check("t8_winner_is_smallest_measured", t8["winner_seq"] == base,
          f"winner={t8['winner_seq']} (smallest, highest predicted)")
    check("t8_accuracy_zero", t8["accuracy"] == 0.0,
          f"accuracy={t8['accuracy']} (measured-best is the biggest)")

    print(f"TEST_ABC_TOURNAMENT_MULTI_NET {N_PASS}/{N_TESTS} passed")
    if FAILURES:
        print("FAILURES:", FAILURES)
        sys.exit(1)


if __name__ == "__main__":
    main()
