#!/usr/bin/env python3
"""test_cross_domain_normimp: tests for the normalized-improvement
unified signal variant (cross_domain_normimp.py).

Run: python3 test_cross_domain_normimp.py
"""
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np

from cross_domain_net import (CrossDomainPolicy, CrossDomainStubPredictor,
                              math_measured_best)
from cross_domain_normimp import (NormImpCrossDomainPolicy,
                                  NormImpCrossDomainTournament,
                                  ni_best, ni_values,
                                  normalized_improvement,
                                  run_cross_domain_normimp_cycle)
from code_complexity import complexity_vector
from expr import Add, Call, Const, Mul, Pow, Var

PASS = []
FAIL = []


def check(name, cond, info=""):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name + (f": {info}" if info else ""))


# --- constructed evals (same as test_cross_domain_unified.py) ---
MATH_EVALS = [
    {"size": 5, "profit": 1.5, "seq": ("A", "B", "C", "D", "E"),
     "gate_pass": True},
    {"size": 3, "profit": 2.8, "seq": ("A", "B", "C"),
     "gate_pass": True},
    {"size": 4, "profit": 0.6, "seq": ("A", "B", "C", "D"),
     "gate_pass": True},
]
P0 = Mul((Add((Var("x"), Const(2))), Const(3)))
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


def t1_ni_math_fat():
    # NI = (cand - base) / base. 0 when equal, positive when bigger,
    # negative when smaller.
    check("t1_ni_math_fat_zero",
          normalized_improvement(4, 4) == 0.0, "equal -> 0")
    check("t1_ni_math_fat_pos",
          abs(normalized_improvement(5, 4) - 0.25) < 1e-9, "(5-4)/4 = 0.25")
    check("t1_ni_math_fat_neg",
          abs(normalized_improvement(3, 4) - (-0.25)) < 1e-9,
          "(3-4)/4 = -0.25")
    ni = ni_values(MATH_EVALS, {"fat": 4.0, "lean": 1.0}, "math", "fat")
    check("t1_ni_math_fat_list",
          all(abs(a - b) < 1e-9 for a, b in zip(ni, [0.25, -0.25, 0.0])),
          f"NI fat={ni} (sizes 5,3,4 vs base 4)")


def t2_ni_math_lean_and_fallback():
    check("t2_ni_math_lean_pos",
          abs(normalized_improvement(2.8, 1.0) - 1.8) < 1e-9,
          "(2.8-1)/1 = 1.8")
    check("t2_ni_math_lean_neg",
          abs(normalized_improvement(0.6, 1.0) - (-0.4)) < 1e-9,
          "(0.6-1)/1 = -0.4")
    # Base profit 0 -> raw difference (no division by zero).
    check("t2_ni_base_zero",
          normalized_improvement(2.0, 0.0) == 2.0
          and normalized_improvement(0.5, 0.0) == 0.5,
          "base 0 -> raw difference")
    # Negative base profit -> raw difference (division by a negative
    # would invert the ordering: a better candidate would score
    # worse). (1.0 - (-1.0)) = 2.0 positive; (-2.0 - (-1.0)) = -1.0.
    check("t2_ni_negative_base",
          normalized_improvement(1.0, -1.0) == 2.0
          and normalized_improvement(-2.0, -1.0) == -1.0,
          "negative base -> raw difference, ordering preserved")
    # None base -> treated as 0 -> raw difference.
    check("t2_ni_none_base",
          normalized_improvement(1.5, None) == 1.5, "None base -> raw diff")
    ni = ni_values(MATH_EVALS, {"fat": 4.0, "lean": 1.0}, "math", "lean")
    check("t2_ni_math_lean_list",
          all(abs(a - b) < 1e-9 for a, b in zip(ni, [0.5, 1.8, -0.4])),
          f"NI lean={ni} (profits 1.5,2.8,0.6 vs base 1.0)")


def t3_ni_code_fat():
    check("t3_ni_code_fat",
          abs(normalized_improvement(11, 6) - 5.0 / 6.0) < 1e-9
          and abs(normalized_improvement(5, 6) - (-1.0 / 6.0)) < 1e-9,
          "(11-6)/6 and (5-6)/6")
    ni = ni_values(CODE_EVALS, {"fat": 6, "lean": 6}, "code", "fat")
    check("t3_ni_code_fat_list",
          all(abs(a - b) < 1e-9
              for a, b in zip(ni, [-1.0 / 6.0, 1.0 / 6.0, 5.0 / 6.0])),
          f"NI fat={ni} (N 5,7,11 vs base 6)")


def t4_ni_code_lean_flipped():
    # Lower is better: NI = (base - cand) / base. Positive when the
    # candidate is SMALLER than the base.
    check("t4_ni_code_lean_sign",
          abs(normalized_improvement(5, 6, False) - 1.0 / 6.0) < 1e-9
          and abs(normalized_improvement(11, 6, False) - (-5.0 / 6.0)) < 1e-9,
          "smaller -> positive, bigger -> negative")
    ni = ni_values(CODE_EVALS, {"fat": 6, "lean": 6}, "code", "lean")
    check("t4_ni_code_lean_list",
          all(abs(a - b) < 1e-9
              for a, b in zip(ni, [1.0 / 6.0, -1.0 / 6.0, -5.0 / 6.0])),
          f"NI lean={ni} (N 5,7,11 vs base 6, flipped)")


def t5_ni_clip():
    # A base profit of 0.1 against a candidate profit of 5 would give
    # NI = 49 without the clip; it saturates at 3.0.
    check("t5_ni_clip_pos", normalized_improvement(5.0, 0.1) == 3.0,
          "(5-0.1)/0.1 = 49 -> clipped to 3.0")
    check("t5_ni_clip_neg", normalized_improvement(-5.0, 0.1) == -3.0,
          "(-5-0.1)/0.1 = -51 -> clipped to -3.0")
    check("t5_ni_clip_raw", normalized_improvement(10.0, 0.0) == 3.0,
          "raw difference 10 -> clipped to 3.0")


def t6_ni_best_matches_measured_best():
    # Argmax NI is argmax yardstick up to tie-breaking (NI is
    # monotonic in the yardstick within a tournament).
    nf = ni_values(MATH_EVALS, {"fat": 4.0, "lean": 1.0}, "math", "fat")
    nl = ni_values(MATH_EVALS, {"fat": 4.0, "lean": 1.0}, "math", "lean")
    check("t6_ni_best_math_fat",
          ni_best(nf, [0, 1, 2]) == 0
          and math_measured_best(MATH_EVALS, [0, 1, 2], "fat") == 0,
          "NI-best fat 0 = measured-best fat 0")
    check("t6_ni_best_math_lean",
          ni_best(nl, [0, 1, 2]) == 1
          and math_measured_best(MATH_EVALS, [0, 1, 2], "lean") == 1,
          "NI-best lean 1 = measured-best lean 1")
    cf = ni_values(CODE_EVALS, {"fat": 6, "lean": 6}, "code", "fat")
    cl = ni_values(CODE_EVALS, {"fat": 6, "lean": 6}, "code", "lean")
    from cross_domain_net import code_measured_best
    check("t6_ni_best_code_fat",
          ni_best(cf, [0, 1, 2]) == 2
          and code_measured_best(CODE_EVALS, [0, 1, 2], "fat") == 2,
          "NI-best fat 2 = measured-best fat 2")
    check("t6_ni_best_code_lean",
          ni_best(cl, [0, 1, 2]) == 0
          and code_measured_best(CODE_EVALS, [0, 1, 2], "lean") == 0,
          "NI-best lean 0 = measured-best lean 0 (p0 dominates)")
    check("t6_ni_best_empty", ni_best(nf, []) is None, "no eligible -> None")


def _forced_policy():
    """A NormImpCrossDomainPolicy whose fat scores read feature 0
    (log_size) and whose lean scores are all 0. Features with
    feature-0 values (3, 1, 2) give fat scores ranking [1,3,2]
    (argmax index 0); lean argmax is index 0 (tie -> lowest)."""
    pol = NormImpCrossDomainPolicy(seed=0)
    pol.W1[:] = 0.0
    pol.b1[:] = 0.0
    pol.W1[0, 0] = 0.5
    pol.W2_fat[:] = 0.0
    pol.W2_fat[0] = 1.0
    pol.b2_fat[:] = 0.0
    pol.W2_lean[:] = 0.0
    pol.b2_lean[:] = 0.0
    return pol


def _forced_feats():
    feats = []
    for ls in (3.0, 1.0, 2.0):
        f = [0.0] * 10
        f[0] = ls
        feats.append(f)
    return feats


def t7_ni_policy_trains_on_graded_ni():
    # Fat pick is index 0 (forced scores), NI fat [2.0, 0.0, 1.0]:
    # reward 2.0, baseline mean 1.0, advantage +1.0 (clipped).
    # Lean pick is index 0, NI lean [0.5, 0.5, 0.5]: reward 0.5,
    # baseline 0.5, advantage 0. Mean reward = (2.0 + 0.5) / 2 = 1.25.
    pol = _forced_policy()
    rec = {"features": _forced_feats(),
           "measured_best_fat": 0, "measured_best_lean": 0,
           "measured_best": 0, "yardstick": 0, "domain": "math",
           "ni_fat": [2.0, 0.0, 1.0], "ni_lean": [0.5, 0.5, 0.5],
           "ni_best_fat": 0, "ni_best_lean": 0,
           "eligible": [0, 1, 2]}
    out = pol.train([rec])
    check("t7_ni_policy_reward",
          out["n"] == 1 and out["mean_reward"] is not None
          and abs(out["mean_reward"] - 1.25) < 1e-9,
          f"mean_reward={out['mean_reward']} (expected 1.25)")
    check("t7_ni_policy_pick_is_best",
          out["mean_pick_is_best"] == 1.0,
          f"mean_pick_is_best={out['mean_pick_is_best']} (both picks NI-best)")
    # An ineligible pick gets the worst eligible NI, not its own NI.
    # Force the argmax to an ineligible candidate: fat scores rank
    # [1,3,2] (argmax 0) but make 0 ineligible, eligible [1, 2].
    # Reward = min NI over eligible = min(0.0, 1.0) = 0.0.
    pol2 = _forced_policy()
    rec2 = dict(rec)
    rec2["eligible"] = [1, 2]
    rec2["ni_best_fat"] = 2  # max NI among eligible is index 2 (1.0)
    rec2["ni_best_lean"] = 1
    out2 = pol2.train([rec2])
    # Fat: pick 0 (ineligible) -> reward min(0.0, 1.0) = 0.0, baseline
    # mean(0.0, 1.0) = 0.5, advantage -0.5. Lean: pick 0 (ineligible)
    # -> reward min(0.5, 0.5) = 0.5, baseline 0.5, advantage 0.
    # Mean reward = (0.0 + 0.5) / 2 = 0.25.
    check("t7_ni_ineligible_pick_worst",
          out2["mean_reward"] is not None
          and abs(out2["mean_reward"] - 0.25) < 1e-9,
          f"mean_reward={out2['mean_reward']} (expected 0.25)")


def t8_ni_policy_is_separate_from_parent():
    pol_ni = NormImpCrossDomainPolicy(seed=5)
    pol_plain = CrossDomainPolicy(seed=5)
    before = pol_plain.snapshot()
    rec = {"features": [[float(i)] * 10 for i in range(3)],
           "measured_best_fat": 0, "measured_best_lean": 1,
           "measured_best": 0, "yardstick": 0, "domain": "math",
           "ni_fat": [1.0, 0.0, 0.5], "ni_lean": [0.0, 1.0, 0.5],
           "ni_best_fat": 0, "ni_best_lean": 1,
           "eligible": [0, 1, 2]}
    pol_ni.train([rec])
    after = pol_plain.snapshot()
    same = all(np.array_equal(a, b) for a, b in zip(before, after))
    check("t8_ni_policy_separate", same,
          "plain policy untouched by NI-policy training")


def _ni_tournament():
    by_move = {("A",): MATH_EVALS[0], ("B",): MATH_EVALS[1],
               ("C",): MATH_EVALS[2]}

    def fake_eval(cand, base, yardstick, label=""):
        return dict(by_move[tuple(cand)])

    pred_micro = CrossDomainStubPredictor([1.0, 2.0, 0.5], domain="math")
    pred_macro = CrossDomainStubPredictor([0.5, 1.0, 2.0], domain="math")
    return NormImpCrossDomainTournament(
        pred_micro, pred_macro, fake_eval, math_measured_best, "math")


def t9_tournament_attaches_ni():
    tourney = _ni_tournament()
    res = tourney.run(("A", "B"), [("A",), ("B",), ("C",)], "fat",
                      label="t9",
                      base_yardstick={"fat": 4.0, "lean": 1.0})
    tr = res["train_record"]
    def _close(a, b):
        return (a is not None and b is not None and len(a) == len(b)
                and all(abs(x - y) < 1e-9 for x, y in zip(a, b)))
    ok = (tr is not None
          and _close(tr.get("ni_fat"), [0.25, -0.25, 0.0])
          and _close(tr.get("ni_lean"), [0.5, 1.8, -0.4])
          and tr.get("ni_best_fat") == 0
          and tr.get("ni_best_lean") == 1
          and tr.get("eligible") == [0, 1, 2]
          and res.get("ni_best_is_measured_best") is True)
    check("t9_tournament_attaches_ni", ok,
          f"ni_fat={tr.get('ni_fat') if tr else None}, "
          f"ni_lean={tr.get('ni_lean') if tr else None}, "
          f"ni_best={tr.get('ni_best_fat') if tr else None}/"
          f"{tr.get('ni_best_lean') if tr else None}")


def t10_tournament_accuracy_is_ni_based():
    # Profit tie: candidates 0 and 1 both profit 2.0, sizes 5 and 3.
    # Measured-best lean breaks the tie by smaller size -> index 1.
    # NI-best breaks the NI tie (equal NI) by lowest index -> 0.
    # Stub predictors pick index 0 as top, so the winner is 0:
    # accuracy vs NI-best is 1.0, vs yardstick measured-best is 0.0.
    ev = [{"size": 5, "profit": 2.0, "seq": ("A", "B", "C", "D", "E"),
           "gate_pass": True},
          {"size": 3, "profit": 2.0, "seq": ("A", "B", "C"),
           "gate_pass": True},
          {"size": 4, "profit": 1.0, "seq": ("A", "B", "C", "D"),
           "gate_pass": True}]
    by_move = {("A",): ev[0], ("B",): ev[1], ("C",): ev[2]}

    def fake_eval(cand, base, yardstick, label=""):
        return dict(by_move[tuple(cand)])

    pred_micro = CrossDomainStubPredictor([2.0, 1.0, 0.5], domain="math")
    pred_macro = CrossDomainStubPredictor([2.0, 1.0, 0.5], domain="math")
    tourney = NormImpCrossDomainTournament(
        pred_micro, pred_macro, fake_eval, math_measured_best, "math")
    res = tourney.run(("A", "B"), [("A",), ("B",), ("C",)], "lean",
                      label="t10",
                      base_yardstick={"fat": 4.0, "lean": 1.0})
    ok = (res["ni_best_idx"] == 0
          and res["measured_best_idx"] == 1
          and res["accuracy"] == 1.0
          and res["accuracy_yardstick"] == 0.0
          and res["ni_best_is_measured_best"] is False)
    check("t10_accuracy_is_ni_based", ok,
          f"ni_best={res['ni_best_idx']}, measured_best="
          f"{res['measured_best_idx']}, accuracy={res['accuracy']}, "
          f"accuracy_yardstick={res['accuracy_yardstick']}")


def t11_full_cycle_runs_and_gate_passes():
    from run_design_b import build_probes
    probes = build_probes()
    pol_micro = NormImpCrossDomainPolicy(seed=11)
    pol_macro = NormImpCrossDomainPolicy(seed=22)
    for seed in (11, 22):
        recs = run_cross_domain_normimp_cycle(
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
        # Every tournament record carries NI fields.
        ni_ok = all(
            "ni_fat" in (r["micro"].get("train_record") or {})
            for r in recs if r["micro"].get("train_record") is not None)
        check(f"t11_cycle_seed{seed}_ni_records", ni_ok,
              "micro train records carry NI fields")


def t12_ni_signal_differs_from_binary():
    # The NI reward is graded: two records with the same argmax
    # right but different NI magnitudes give different mean rewards.
    # The binary parent gives 1.0 for both (argmax right on both
    # updates). Use fresh forced policies so the weights are identical
    # for each record.
    rec_a = {"features": _forced_feats(),
             "measured_best_fat": 0, "measured_best_lean": 0,
             "measured_best": 0, "yardstick": 0, "domain": "math",
             "ni_fat": [2.0, 0.0, 1.0], "ni_lean": [0.5, 0.5, 0.5],
             "ni_best_fat": 0, "ni_best_lean": 0,
             "eligible": [0, 1, 2]}
    rec_b = {"features": _forced_feats(),
             "measured_best_fat": 0, "measured_best_lean": 0,
             "measured_best": 0, "yardstick": 0, "domain": "math",
             "ni_fat": [0.2, 0.0, 0.1], "ni_lean": [0.5, 0.5, 0.5],
             "ni_best_fat": 0, "ni_best_lean": 0,
             "eligible": [0, 1, 2]}
    out_a = _forced_policy().train([rec_a])
    out_b = _forced_policy().train([rec_b])
    # A: fat reward 2.0, lean 0.5 -> mean 1.25.
    # B: fat reward 0.2, lean 0.5 -> mean 0.35.
    ok = (out_a["mean_reward"] is not None
          and out_b["mean_reward"] is not None
          and abs(out_a["mean_reward"] - 1.25) < 1e-9
          and abs(out_b["mean_reward"] - 0.35) < 1e-9
          and out_a["mean_reward"] != out_b["mean_reward"])
    check("t12_ni_reward_graded", ok,
          f"mean_reward A={out_a['mean_reward']} (big NI), "
          f"B={out_b['mean_reward']} (small NI) — binary would give 1.0 for both")


def main():
    t1_ni_math_fat()
    t2_ni_math_lean_and_fallback()
    t3_ni_code_fat()
    t4_ni_code_lean_flipped()
    t5_ni_clip()
    t6_ni_best_matches_measured_best()
    t7_ni_policy_trains_on_graded_ni()
    t8_ni_policy_is_separate_from_parent()
    t9_tournament_attaches_ni()
    t10_tournament_accuracy_is_ni_based()
    t11_full_cycle_runs_and_gate_passes()
    t12_ni_signal_differs_from_binary()
    print(f"TEST_CROSS_DOMAIN_NORMIMP {len(PASS)}/{len(PASS) + len(FAIL)} passed")
    if FAIL:
        print("FAILURES:", FAIL)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
