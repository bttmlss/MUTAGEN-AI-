#!/usr/bin/env python3
"""test_abc_tournament: independent correctness tests for the ABC
tournament system (layer 1, one net, micro=fat + macro=lean).

Covers:
  1  micro picks the biggest (constructed case, known sizes)
  2  micro excludes a bigger gate-failing candidate (eligibility)
  3  macro picks the leanest gate-passer from the fattest champion
  4  the net's prediction (not measurement, not chance) determines
     the winner (deliberately misaligned stub predictions)
  5  a full fat-then-lean cycle runs (4 rounds, seed 11, real net)
     and the lean champion passes the gate every round
  6  the real net's predictions drive the winner (wiring, after
     training the head so predictions differentiate)
  7  the real net's predictions differentiate after training, in
     the right direction (fatter candidate predicted fatter)
  8  MARKETPLACE: the macro tournament ranks by PROFIT, not size
     (a smaller candidate with spammed/expensive moves loses to a
     larger candidate with cheap moves; a size-order prediction
     still picks the smaller one but scores accuracy 0.0, proving
     size no longer decides the measured-best)
  9  MARKETPLACE: macro candidates include a single banked macro
     (stock + banked) alongside the drop-one variants

Run: PYTHONHASHSEED=0 python3 test_abc_tournament.py
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from abc_tournament import (ABCTournament, StubPredictor,
                            TournamentPredictor, actual_distribution,
                            evaluate_candidate, macro_candidates,
                            micro_candidates, micro_candidates_guarded,
                            run_fat_lean_cycle,
                            size_of)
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


# Constructed candidates with known, measured sizes (verified in
# scratch: all three pass the gate; sizes distinct and ordered).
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

    # --- 1. micro picks the biggest (stub predicts in measured-size order).
    evals = [evaluate_candidate(c, probes) for c in MICRO_CANDS]
    check("s1_sizes_known", [e["size"] for e in evals] == MICRO_SIZES,
          f"sizes={[e['size'] for e in evals]}")
    check("s1_all_pass_gate", all(e["gate_pass"] for e in evals))
    stub = StubPredictor(pred_fat=[1.0, 2.0, 3.0])  # highest = biggest
    t = ABCTournament(stub, probes)
    res = t.run(base, MICRO_CANDS, "fat", label="s1")
    check("s1_micro_picks_biggest", res["winner_seq"] == MICRO_CANDS[2],
          f"winner={res['winner_seq']}")
    check("s1_micro_winner_passes", res["evals"][res["winner_idx"]]["gate_pass"])
    check("s1_micro_accuracy", res["accuracy"] == 1.0,
          f"accuracy={res['accuracy']}")

    # --- 2. micro excludes a bigger gate-failing candidate.
    big_fail = ("EXPAND_POW", "EXPAND_POW", "DISTRIBUTE", "COLLECT")  # size 175, gate fails
    ef = evaluate_candidate(big_fail, probes)
    check("s2_big_fail_gate", (not ef["gate_pass"]) and ef["size"] == 175,
          f"gate={ef['gate_pass']} size={ef['size']}")
    cands2 = [MICRO_CANDS[0], MICRO_CANDS[2], big_fail]
    stub2 = StubPredictor(pred_fat=[1.0, 2.0, 9.0])  # failing one predicted highest
    res2 = ABCTournament(stub2, probes).run(base, cands2, "fat", label="s2")
    check("s2_excludes_gate_fail", res2["winner_seq"] == MICRO_CANDS[2],
          f"winner={res2['winner_seq']}")
    check("s2_winner_passes", res2["evals"][res2["winner_idx"]]["gate_pass"])

    # --- 3. macro picks the leanest gate-passer from the fattest champion.
    macs = macro_candidates(FAT_CHAMP, k=3)
    check("s3_macro_cands", len(macs) == 3, f"cands={macs}")
    check("s3_macro_includes_m0", SEED_M0 in macs)
    mevals = [evaluate_candidate(c, probes) for c in macs]
    # Predict lean in measured-size order: lowest size -> highest pred_lean.
    order = sorted(range(3), key=lambda i: mevals[i]["size"])
    pred_lean = [0.0] * 3
    for rank, i in enumerate(order):
        pred_lean[i] = float(3 - rank)
    stub3 = StubPredictor(pred_fat=[1.0, 1.0, 1.0], pred_lean=pred_lean)
    res3 = ABCTournament(stub3, probes).run(FAT_CHAMP, macs, "lean", label="s3")
    leanest = min((i for i, e in enumerate(mevals) if e["gate_pass"]),
                  key=lambda i: mevals[i]["size"])
    check("s3_macro_picks_leanest", res3["winner_idx"] == leanest,
          f"winner={res3['winner_seq']} size={mevals[res3['winner_idx']]['size']}")
    check("s3_macro_winner_passes", res3["evals"][res3["winner_idx"]]["gate_pass"])
    check("s3_macro_leaner_than_fat",
          mevals[res3["winner_idx"]]["size"] < size_of(FAT_CHAMP, probes),
          f"lean={mevals[res3['winner_idx']]['size']} fat={size_of(FAT_CHAMP, probes)}")

    # --- 4. prediction (not measurement) determines the winner.
    # Stub deliberately misaligned: predicts the SMALLEST measured
    # candidate highest. The winner must be the highest-PREDICTED,
    # not the biggest measured.
    stub4 = StubPredictor(pred_fat=[3.0, 2.0, 1.0])
    res4 = ABCTournament(stub4, probes).run(base, MICRO_CANDS, "fat", label="s4")
    check("s4_prediction_decides", res4["winner_seq"] == MICRO_CANDS[0],
          f"winner={res4['winner_seq']} (smallest measured, highest predicted)")
    check("s4_accuracy_zero", res4["accuracy"] == 0.0,
          f"accuracy={res4['accuracy']} (prediction disagreed with measurement)")

    # --- 5. full fat-then-lean cycle, real net, 4 rounds, seed 11.
    rng = random.Random(11)
    policy = EditPolicy(seed=11)
    predictor = TournamentPredictor(policy, probes, book=TokenBook(),
                                    bank=MacroBank(cap=8))
    records = run_fat_lean_cycle(base, predictor, probes, DONOR_D0, rng,
                                 rounds=4, label="s5")
    check("s5_cycle_4_rounds", len(records) == 4)
    check("s5_lean_passes_gate_every_round",
          all(rec["lean_eval"]["gate_pass"] for rec in records),
          f"gates={[rec['lean_eval']['gate_pass'] for rec in records]}")
    check("s5_fat_passes_gate_every_round",
          all(rec["fat_eval"]["gate_pass"] for rec in records))
    accs = [t["accuracy"] for rec in records for t in (rec["micro"], rec["macro"])
            if t is not None and t["accuracy"] is not None]
    # Accuracy count is now variable, not fixed at 8: with the
    # marketplace hook-up the lean champion can collapse to a single
    # macro (e.g. ("MACRO2",)), and the micro phase from a
    # single-macro base can produce zero gate-passing candidates, so
    # that tournament records no accuracy (winner None). The count
    # must equal exactly the number of tournaments that had at least
    # one eligible candidate.
    expected_n_acc = sum(
        (1 if rec["micro"]["eligible"] else 0) +
        (1 if rec["macro"] is not None and rec["macro"]["eligible"] else 0)
        for rec in records)
    check("s5_accuracy_recorded",
          len(accs) == expected_n_acc and all(a in (0.0, 1.0) for a in accs),
          f"accuracies={accs} expected_n={expected_n_acc} "
          f"(a tournament with no gate-passer records no accuracy)")
    print("  cycle sizes per round:",
          [(rec["fat_eval"]["size"], rec["lean_eval"]["size"]) for rec in records])
    print("  cycle mean accuracy:", sum(accs) / len(accs) if accs else None)

    # --- 6. real net wiring: after training, the winner follows the
    # net's own (differentiated) predictions.
    policy6 = EditPolicy(seed=11)
    pred6 = TournamentPredictor(policy6, probes, book=TokenBook(),
                                bank=MacroBank(cap=8))
    # Train the head on the three constructed candidates' actuals.
    base_size = size_of(base, probes)
    ctx = pred6.base_context(base)
    for _ in range(3):
        groups = []
        for c in MICRO_CANDS:
            p = pred6.predict(c, base, ctx)
            e = evaluate_candidate(c, probes)
            groups.append((p["pstate"], actual_distribution(e, base_size)))
        pred6.train(groups)
    res6 = ABCTournament(pred6, probes).run(base, MICRO_CANDS, "fat", label="s6")
    pf = res6["pred_fat"]
    check("s6_predictions_differentiated", len(set(round(v, 3) for v in pf)) > 1,
          f"pred_fat={[round(v, 3) for v in pf]}")
    eligible6 = res6["eligible"]
    argmax_pred = max(eligible6, key=lambda i: (pf[i], -i))
    check("s6_winner_follows_prediction", res6["winner_idx"] == argmax_pred,
          f"winner_idx={res6['winner_idx']} argmax_pred={argmax_pred}")

    # --- 7. real net differentiates in the right direction after training.
    policy7 = EditPolicy(seed=11)
    pred7 = TournamentPredictor(policy7, probes, book=TokenBook(),
                                bank=MacroBank(cap=8))
    fat_cand = ("EXPAND_POW", "DISTRIBUTE", "COLLECT", "DISTRIBUTE")  # size 174
    lean_cand = SEED_M0  # size 168
    ctx7 = pred7.base_context(base)
    for _ in range(3):
        groups = []
        for c in (fat_cand, lean_cand):
            p = pred7.predict(c, base, ctx7)
            e = evaluate_candidate(c, probes)
            groups.append((p["pstate"], actual_distribution(e, base_size)))
        pred7.train(groups)
    pf_fat = pred7.predict(fat_cand, base, ctx7)["pred_fat"]
    pf_lean = pred7.predict(lean_cand, base, ctx7)["pred_fat"]
    check("s7_fatter_predicted_fatter", pf_fat > pf_lean,
          f"pred_fat fat={pf_fat:.3f} lean={pf_lean:.3f}")

    # --- 8. MARKETPLACE: macro ranks by PROFIT, not size.
    # MACRO2 (size 176, bounty 2.0) vs MACRO3 (size 224, bounty 4.0)
    # vs MACRO4 (size 183, bounty 2.75), all gate-pass. Spam MACRO2
    # in the market (20 records -> price 5.0) so the SMALLER
    # candidate has the LOWER profit and the LARGER has the HIGHER.
    profit_cands = [("MACRO2",), ("MACRO3",), ("MACRO4",)]
    pevals = [evaluate_candidate(c, probes) for c in profit_cands]
    check("s8_all_pass_gate", all(e["gate_pass"] for e in pevals))
    check("s8_sizes_ordered", [e["size"] for e in pevals] == [176, 224, 183],
          f"sizes={[e['size'] for e in pevals]}")
    market8 = Marketplace()
    for _ in range(20):
        market8.record(("MACRO2",))
    # Stub predicts lean in PROFIT order: MACRO3 highest, MACRO4
    # mid, MACRO2 lowest. Winner must be MACRO3 (larger, higher
    # profit), NOT MACRO2 (smaller, lower profit).
    stub8 = StubPredictor(pred_fat=[1.0, 1.0, 1.0], pred_lean=[1.0, 3.0, 2.0])
    res8 = ABCTournament(stub8, probes, market=market8).run(
        base, profit_cands, "lean", label="s8")
    check("s8_profits_inverted",
          [round(p, 2) for p in res8["profits"]] == [-3.20, 2.80, 1.55],
          f"profits={[round(p, 2) for p in res8['profits']]}")
    check("s8_winner_is_profit_best", res8["winner_seq"] == ("MACRO3",),
          f"winner={res8['winner_seq']} (larger, higher profit)")
    check("s8_measured_best_is_profit_best", res8["measured_best_idx"] == 1,
          f"measured_best_idx={res8['measured_best_idx']}")
    check("s8_accuracy_one", res8["accuracy"] == 1.0,
          f"accuracy={res8['accuracy']}")
    # Contrast: stub predicts lean in SIZE order (smallest first).
    # Winner is MACRO2 (smallest) but accuracy is 0.0, because the
    # measured-best (by profit) is still MACRO3. Proves size no
    # longer decides the ranking.
    market8b = Marketplace()
    for _ in range(20):
        market8b.record(("MACRO2",))
    stub8b = StubPredictor(pred_fat=[1.0, 1.0, 1.0], pred_lean=[3.0, 1.0, 2.0])
    res8b = ABCTournament(stub8b, probes, market=market8b).run(
        base, profit_cands, "lean", label="s8b")
    check("s8b_size_order_picks_smaller", res8b["winner_seq"] == ("MACRO2",),
          f"winner={res8b['winner_seq']}")
    check("s8b_measured_best_still_profit", res8b["measured_best_idx"] == 1,
          f"measured_best_idx={res8b['measured_best_idx']}")
    check("s8b_accuracy_zero", res8b["accuracy"] == 0.0,
          f"accuracy={res8b['accuracy']}")

    # --- 9. MARKETPLACE: macro candidates include a banked macro.
    bank9 = MacroBank(cap=8)
    macs9 = macro_candidates(FAT_CHAMP, k=3, bank=bank9,
                             stock_macros=STOCK_MACROS)
    check("s9_three_candidates", len(macs9) == 3, f"cands={macs9}")
    check("s9_two_drops_one_banked",
          macs9[:2] == macro_candidates(FAT_CHAMP, k=3)[:2] and
          len(macs9[2]) == 1 and macs9[2][0] in STOCK_MACROS,
          f"cands={macs9}")
    check("s9_banked_is_single_macro", macs9[2] == ("MACRO2",),
          f"banked={macs9[2]}")
    check("s9_no_bank_unchanged",
          macro_candidates(FAT_CHAMP, k=3) ==
          [("EXPAND_POW", "DISTRIBUTE", "COLLECT"),
           ("DISTRIBUTE", "COLLECT", "DISTRIBUTE"),
           ("EXPAND_POW", "DISTRIBUTE", "DISTRIBUTE")],
          "no-bank call returns exactly the 3 drop-one variants")

    # --- 10. MICRO STALL GUARD (single-macro base, 2026-11-10).
    import abc_tournament as _AT
    def _gp(c):
        return evaluate_candidate(c, probes)["gate_pass"]
    # 10a. Reproduce the stall: seed 11, rng state entering round 4.
    rng10 = random.Random(11)
    pred10 = TournamentPredictor(EditPolicy(seed=11), probes,
                                 book=TokenBook(), bank=MacroBank(cap=8))
    recs10 = run_fat_lean_cycle(SEED_M0, pred10, probes, DONOR_D0, rng10,
                                rounds=3, label="s10")
    base4 = recs10[-1]["lean_champ"]
    check("s10a_round4_base_is_single_macro", base4 == ("MACRO2",),
          f"base={base4}")
    st = rng10.getstate()
    plain = micro_candidates(base4, DONOR_D0, rng10, k=3)
    check("s10a_stall_reproduced_unguarded",
          len(plain) == 3 and not any(_gp(c) for c in plain),
          f"cands={plain}")
    # 10b. Guarded, same rng state: at least one gate-passer, explicit mode.
    rng10.setstate(st)
    g, info = micro_candidates_guarded(base4, DONOR_D0, rng10, k=3, probes=probes)
    check("s10b_guard_finds_passer", len(g) == 3 and any(_gp(c) for c in g),
          f"mode={info['mode']} cands={g}")
    check("s10b_mode_explicit", info["mode"] in ("extension", "enumeration"),
          f"info={info}")
    # 10c. Guard is inert when the batch already has a passer / no probes.
    rng_a, rng_b = random.Random(5), random.Random(5)
    check("s10c_no_probes_identical",
          micro_candidates_guarded(base4, DONOR_D0, rng_a, 3)[0] ==
          micro_candidates(base4, DONOR_D0, rng_b, 3))
    rng_a, rng_b = random.Random(5), random.Random(5)
    gl, il = micro_candidates_guarded(SEED_M0, DONOR_D0, rng_a, 3, probes=probes)
    check("s10c_unstalled_base_identical",
          gl == micro_candidates(SEED_M0, DONOR_D0, rng_b, 3) and il["mode"] == "standard",
          f"mode={il['mode']}")
    # 10d. Stage 2 (deterministic enumeration) when stage 1 is off.
    old = _AT.STALL_EXTRA_DRAWS
    _AT.STALL_EXTRA_DRAWS = 0
    try:
        rng10.setstate(st)
        g2, i2 = micro_candidates_guarded(base4, DONOR_D0, rng10, 3, probes=probes)
    finally:
        _AT.STALL_EXTRA_DRAWS = old
    check("s10d_enumeration_stage", i2["mode"] == "enumeration" and any(_gp(c) for c in g2),
          f"info={i2}")
    # 10e. Explicit fallback: nothing can pass -> 'no_passer', base stays champion.
    real_eval = _AT.evaluate_candidate
    def _never(seq, probes, label="cand"):
        e = real_eval(seq, probes, label)
        e["gate_pass"] = False
        return e
    _AT.evaluate_candidate = _never
    try:
        rng10.setstate(st)
        g3, i3 = micro_candidates_guarded(base4, DONOR_D0, rng10, 3, probes=probes)
        res3 = ABCTournament(StubPredictor([1, 2, 3]), probes).run(base4, g3, "fat", label="s10e")
    finally:
        _AT.evaluate_candidate = real_eval
    check("s10e_fallback_explicit", i3["mode"] == "no_passer" and len(g3) == 3,
          f"info={i3}")
    check("s10e_base_stays_champion", res3["winner_seq"] is None and res3["accuracy"] is None,
          f"winner={res3['winner_seq']} acc={res3['accuracy']}")
    # 10f. Full cycles, seeds 11 and 22: micro has an eligible winner every
    # round, lean champion passes the gate, net prediction picks winners.
    for sd in (11, 22):
        pr = TournamentPredictor(EditPolicy(seed=sd), probes,
                                 book=TokenBook(), bank=MacroBank(cap=8))
        rc = run_fat_lean_cycle(SEED_M0, pr, probes, DONOR_D0, random.Random(sd),
                                rounds=4, label=f"s10f{sd}")
        check(f"s10f_seed{sd}_micro_winner_every_round",
              all(r["micro"]["winner_idx"] is not None for r in rc),
              f"modes={[r['micro']['generation']['mode'] for r in rc]}")
        check(f"s10f_seed{sd}_lean_gate_every_round",
              all(r["lean_eval"]["gate_pass"] for r in rc))
        check(f"s10f_seed{sd}_winner_is_net_pick",
              all(r["micro"]["winner_idx"] == max(
                  r["micro"]["eligible"],
                  key=lambda i, r=r: (r["micro"]["pred_fat"][i], -i)) for r in rc))

    print(f"TEST_ABC_TOURNAMENT {N_PASS}/{N_TESTS} passed")
    if FAILURES:
        print("FAILURES:", FAILURES)
        sys.exit(1)


if __name__ == "__main__":
    main()
