#!/usr/bin/env python3
"""test_cross_domain_unified: tests for the unified rank-signal
variant (cross_domain_unified.py).

Run: python3 test_cross_domain_unified.py
"""
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np

from cross_domain_net import (CrossDomainPolicy, shared_features)
from cross_domain_unified import (RankCrossDomainPolicy,
                                  RankCrossDomainTournament,
                                  predicted_ranks, rank_accuracy,
                                  run_cross_domain_unified_cycle,
                                  true_ranks)
from code_complexity import complexity_vector
from expr import Add, Call, Const, Mul, Pow, Var

PASS = []
FAIL = []


def check(name, cond, info=""):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name + (f": {info}" if info else ""))


# --- constructed evals (no evaluation needed; the ranks are computed
#     from the yardstick values we set by hand) ---
# Math: 3 candidates with distinct sizes and profits.
MATH_EVALS = [
    {"size": 5, "profit": 1.5, "seq": ("A", "B", "C", "D", "E"),
     "gate_pass": True},
    {"size": 3, "profit": 2.8, "seq": ("A", "B", "C"),
     "gate_pass": True},
    {"size": 4, "profit": 0.6, "seq": ("A", "B", "C", "D"),
     "gate_pass": True},
]
# Code: 3 programs with distinct vectors (N, L, B, D).
#   p0 = (x+2)*3              -> (5, 0, 0, 3)
#   p1 = let u0 = 2+x in u0*3 -> (7, 1, 0, 4)  (bigger, has a Let)
#   p2 = (x+2)*3 + (x+2)*3    -> (11, 0, 0, 4) (biggest, no Lets)
# For lean: p0 dominates p2? p0 (5,0,0,3) vs p2 (11,0,0,4): p0 is
# <= on every term and < on N and D, so p0 dominates p2. p0 vs p1
# (7,1,0,4): p0 <= on N, L, D but B is 0 vs 0 (equal) — p0 dominates
# p1 too (<= everywhere, < on N, L, D). So p0 is the Pareto-dominator
# and rank 1 for lean; p1 vs p2: p1 (7,1,0,4) vs p2 (11,0,0,4): p1
# is smaller on N but larger on L, so neither dominates; lowest N
# (p1, 7) is rank 2, p2 (11) is rank 3.
P0 = Mul((Add((Var("x"), Const(2))), Const(3)))
P1 = None  # built below (needs a Let)
P2 = Add((Mul((Add((Var("x"), Const(2))), Const(3))),
          Mul((Add((Var("x"), Const(2))), Const(3)))))


def _let_prog():
    from expr import Let
    return Let("u0", Add((Const(2), Var("x"))),
               Mul((Var("u0"), Const(3))))


P1 = _let_prog()

CODE_EVALS = []
for p in (P0, P1, P2):
    CODE_EVALS.append({"size": complexity_vector(p)[0],
                       "vector": complexity_vector(p),
                       "gate_pass": True})


def t1_rank_math_fat():
    r = true_ranks(MATH_EVALS, [0, 1, 2], "fat", "math")
    check("t1_rank_math_fat", r == [1, 3, 2],
          f"ranks={r} (sizes 5,3,4 -> 1,3,2)")


def t2_rank_math_lean():
    r = true_ranks(MATH_EVALS, [0, 1, 2], "lean", "math")
    check("t2_rank_math_lean", r == [2, 1, 3],
          f"ranks={r} (profits 1.5,2.8,0.6 -> 2,1,3)")


def t3_rank_code_fat():
    r = true_ranks(CODE_EVALS, [0, 1, 2], "fat", "code")
    check("t3_rank_code_fat", r == [3, 2, 1],
          f"ranks={r} (N 5,7,11 -> 3,2,1)")


def t4_rank_code_lean():
    r = true_ranks(CODE_EVALS, [0, 1, 2], "lean", "code")
    check("t4_rank_code_lean", r == [1, 2, 3],
          f"ranks={r} (p0 dominates, p1 lowest N of the rest)")


def t5_rank_ties_and_ineligible():
    # Ties on fat: two candidates with the same size -> lowest index first.
    ev = [{"size": 4, "profit": 1.0, "seq": ("A",), "gate_pass": True},
          {"size": 4, "profit": 2.0, "seq": ("B",), "gate_pass": True},
          {"size": 2, "profit": 0.5, "seq": ("C",), "gate_pass": True}]
    r = true_ranks(ev, [0, 1, 2], "fat", "math")
    check("t5_rank_ties", r == [1, 2, 3],
          f"ranks={r} (tied size 4,4 -> index order)")
    # Ineligible candidate gets None.
    r2 = true_ranks(MATH_EVALS, [0, 2], "fat", "math")
    check("t5_rank_ineligible", r2 == [1, None, 2],
          f"ranks={r2} (only 0 and 2 eligible)")


def t6_predicted_ranks_are_permutation():
    scores = [0.5, 2.0, -1.0]
    pr = predicted_ranks(scores, [0, 1, 2])
    check("t6_predicted_ranks_permutation",
          sorted(pr) == [1, 2, 3] and pr == [2, 1, 3],
          f"predicted={pr} (scores 0.5,2.0,-1.0 -> 2,1,3)")
    # Ties in scores -> lowest index first.
    pr2 = predicted_ranks([1.0, 1.0, 0.0], [0, 1, 2])
    check("t6_predicted_ranks_ties", pr2 == [1, 2, 3],
          f"predicted={pr2} (tied scores -> index order)")


def t7_rank_accuracy_values():
    # Full match -> 1.0; only top right but order wrong -> 1/3; all wrong -> 0.
    check("t7_rank_accuracy_full",
          rank_accuracy([1, 2, 3], [1, 2, 3], [0, 1, 2]) == 1.0)
    check("t7_rank_accuracy_top_only",
          abs(rank_accuracy([1, 3, 2], [1, 2, 3], [0, 1, 2]) - 1.0 / 3.0) < 1e-9,
          "top right, 2/3 swapped -> 1/3")
    check("t7_rank_accuracy_none",
          rank_accuracy([2, 3, 1], [1, 2, 3], [0, 1, 2]) == 0.0,
          "cyclic shift -> 0")
    check("t7_rank_accuracy_empty",
          rank_accuracy([1, 2, 3], [1, 2, 3], []) is None)


def t8_rank_policy_trains_on_rank():
    # A rank policy trained on a record where the true ranking is
    # [1,2,3] and its scores currently rank [3,2,1] (reversed) should
    # move its scores toward the true order (mean reward < 1 before,
    # and the top pick's score should rise relative to the others
    # after several updates — we check the reward signal, not the
    # exact weights, which are implementation detail).
    pol = RankCrossDomainPolicy(seed=0)
    feats = [[float(i)] * 10 for i in range(3)]
    rec = {"features": feats,
           "measured_best_fat": 0, "measured_best_lean": 2,
           "measured_best": 0, "yardstick": 0, "domain": "math",
           "true_rank_fat": [1, 2, 3], "true_rank_lean": [3, 2, 1],
           "eligible": [0, 1, 2]}
    out = pol.train([rec])
    check("t8_rank_policy_trains",
          out["n"] == 1 and out["mean_reward"] is not None,
          f"train -> {out}")
    # The reward is the mean rank accuracy over both yardstick updates.
    # With random weights the scores are arbitrary; the point is the
    # call works and returns a rank-accuracy-based reward in [0, 1].
    check("t8_rank_reward_in_range",
          0.0 <= out["mean_reward"] <= 1.0,
          f"mean_reward={out['mean_reward']}")


def t9_rank_policy_is_separate_from_parent():
    # Training a rank policy does not change a plain CrossDomainPolicy.
    pol_rank = RankCrossDomainPolicy(seed=5)
    pol_plain = CrossDomainPolicy(seed=5)
    before = pol_plain.snapshot()
    feats = [[float(i)] * 10 for i in range(3)]
    rec = {"features": feats,
           "measured_best_fat": 0, "measured_best_lean": 1,
           "measured_best": 0, "yardstick": 0, "domain": "math",
           "true_rank_fat": [1, 2, 3], "true_rank_lean": [2, 1, 3],
           "eligible": [0, 1, 2]}
    pol_rank.train([rec])
    after = pol_plain.snapshot()
    same = all(np.array_equal(a, b) for a, b in zip(before, after))
    check("t9_rank_policy_separate", same,
          "plain policy untouched by rank-policy training")


def t10_tournament_attaches_true_ranks():
    # A RankCrossDomainTournament attaches true_rank_fat/lean and
    # eligible to the train record. Use stub predictors so the
    # prediction is deterministic, and a fake evaluate fn that returns
    # the constructed MATH_EVALS (candidates are 1-move sequences
    # mapped to the evals by their move).
    from cross_domain_net import CrossDomainStubPredictor
    from cross_domain_unified import RankCrossDomainTournament
    from cross_domain_net import math_measured_best
    by_move = {("A",): MATH_EVALS[0], ("B",): MATH_EVALS[1],
               ("C",): MATH_EVALS[2]}

    def fake_eval(cand, base, yardstick, label=""):
        return dict(by_move[tuple(cand)])

    pred_micro = CrossDomainStubPredictor([1.0, 2.0, 0.5], domain="math")
    pred_macro = CrossDomainStubPredictor([0.5, 1.0, 2.0], domain="math")
    tourney = RankCrossDomainTournament(pred_micro, pred_macro, fake_eval,
                                        math_measured_best, "math")
    res = tourney.run(("A", "B"), [("A",), ("B",), ("C",)], "fat",
                      label="t10")
    tr = res["train_record"]
    ok = (tr is not None
          and tr.get("true_rank_fat") == [1, 3, 2]
          and tr.get("true_rank_lean") == [2, 1, 3]
          and tr.get("eligible") == [0, 1, 2])
    check("t10_tournament_attaches_ranks", ok,
          f"train_record ranks={tr.get('true_rank_fat') if tr else None}/"
          f"{tr.get('true_rank_lean') if tr else None}")


def t11_full_cycle_runs_and_gate_passes():
    from run_design_b import build_probes
    probes = build_probes()
    pol_micro = RankCrossDomainPolicy(seed=11)
    pol_macro = RankCrossDomainPolicy(seed=22)
    for seed in (11, 22):
        recs = run_cross_domain_unified_cycle(
            pol_micro, pol_macro, probes,
            random.Random(seed), random.Random(seed),
            rounds=4, label="test", clean="C1", family="mixed",
            seed=seed, train=True)
        math_recs = [r for r in recs if r["domain"] == "math"]
        code_recs = [r for r in recs if r["domain"] == "code"]
        math_gate = all(r["lean_eval"]["gate_pass"] for r in math_recs)
        code_gate = all(r["lean_eval"]["gate_pass"] for r in code_recs)
        check(f"t11_cycle_seed{seed}_gate",
              math_gate and code_gate and len(math_recs) == 4
              and len(code_recs) == 4,
              f"math gate {sum(r['lean_eval']['gate_pass'] for r in math_recs)}/4, "
              f"code gate {sum(r['lean_eval']['gate_pass'] for r in code_recs)}/4")


def t12_rank_signal_differs_from_binary():
    # The rank reward is graded: a record where the argmax is right
    # but the order is wrong gives mean reward < 1 (unlike the binary
    # parent, which gives 1.0 whenever the argmax is right). Construct
    # a policy whose scores rank [1,3,2] (argmax right, order wrong)
    # for fat, and check the rank policy's reward on that record is
    # 1/3 for the fat update (not 1.0). We force the scores by
    # zeroing the weights and setting the fat head to read feature 0.
    pol = RankCrossDomainPolicy(seed=0)
    # Zero everything, then set W2_fat so the score is feature 0
    # (log_size) — but the features are per-candidate, so set W1 to
    # pass feature 0 through to hidden unit 0 and W2_fat to read it.
    pol.W1[:] = 0.0
    pol.b1[:] = 0.0
    pol.W1[0, 0] = 0.5  # feature 0 (log_size) -> hidden 0 (no saturation:
    # tanh(0.5*3)=0.905, tanh(0.5*1)=0.462, tanh(0.5*2)=0.762, so the
    # fat scores rank [1,3,2])
    pol.W2_fat[:] = 0.0
    pol.W2_fat[0] = 1.0
    pol.b2_fat[:] = 0.0
    pol.W2_lean[:] = 0.0
    pol.b2_lean[:] = 0.0
    # Features with log_size 3, 1, 2 -> scores rank [1,3,2] for fat.
    feats = []
    for ls in (3.0, 1.0, 2.0):
        f = [0.0] * 10
        f[0] = ls
        feats.append(f)
    rec = {"features": feats,
           "measured_best_fat": 0, "measured_best_lean": 0,
           "measured_best": 0, "yardstick": 0, "domain": "math",
           "true_rank_fat": [1, 3, 2], "true_rank_lean": [1, 2, 3],
           "eligible": [0, 1, 2]}
    # Fat update: predicted ranking [1,3,2] matches true [1,3,2] ->
    # rank accuracy 1.0. Lean update: scores are all ~0 (W2_lean=0),
    # argmax is index 0 (tie -> lowest), predicted ranking [1,2,3]
    # matches true [1,2,3] -> rank accuracy 1.0. Mean = 1.0. That is
    # not the discriminating case; instead check the reward on a
    # record where the fat order is wrong: swap the true fat ranks.
    rec2 = dict(rec)
    rec2["true_rank_fat"] = [1, 2, 3]  # true order differs from predicted [1,3,2]
    out = pol.train([rec2])
    # Fat: predicted [1,3,2] vs true [1,2,3] -> 1/3. Lean: 1.0.
    # Mean = (1/3 + 1.0)/2 = 2/3. The binary parent would give 1.0
    # (argmax right on both). So the rank reward is strictly lower.
    check("t12_rank_reward_graded",
          out["mean_reward"] is not None
          and abs(out["mean_reward"] - 2.0 / 3.0) < 1e-6,
          f"mean_reward={out['mean_reward']} (binary would be 1.0)")


def main():
    t1_rank_math_fat()
    t2_rank_math_lean()
    t3_rank_code_fat()
    t4_rank_code_lean()
    t5_rank_ties_and_ineligible()
    t6_predicted_ranks_are_permutation()
    t7_rank_accuracy_values()
    t8_rank_policy_trains_on_rank()
    t9_rank_policy_is_separate_from_parent()
    t10_tournament_attaches_true_ranks()
    t11_full_cycle_runs_and_gate_passes()
    t12_rank_signal_differs_from_binary()
    print(f"TEST_CROSS_DOMAIN_UNIFIED {len(PASS)}/{len(PASS) + len(FAIL)} passed")
    if FAIL:
        print("FAILURES:", FAIL)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
