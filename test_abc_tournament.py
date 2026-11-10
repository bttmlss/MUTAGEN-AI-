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
                            micro_candidates, run_fat_lean_cycle,
                            size_of)
from macro_bank import MacroBank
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
    check("s5_accuracy_recorded", len(accs) == 8 and all(a in (0.0, 1.0) for a in accs),
          f"accuracies={accs}")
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

    print(f"TEST_ABC_TOURNAMENT {N_PASS}/{N_TESTS} passed")
    if FAILURES:
        print("FAILURES:", FAILURES)
        sys.exit(1)


if __name__ == "__main__":
    main()
