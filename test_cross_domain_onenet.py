#!/usr/bin/env python3
"""test_cross_domain_onenet: the one-net hypothesis test's own
tests. Proves, before the five-seed run:
  1. the single net trains on BOTH tournament types (a micro
     record and a macro record both update it — both heads);
  2. it predicts both types (no "never trains on this type" gap);
  3. there is no averaging/synergy step in the pure tournament
     (combined == the single net's prediction by construction);
  4. the shared-policy path through the shipped v2 cycle yields
     IDENTICAL winners/accuracies/train records to the pure
     tournament (the +0.10 synergy bonus in the reused code is
     winner-neutral — proved brute-force as well);
  5. the feature vector is still 16-dim with live price features
     on all four domains in a real cycle.
Run: PYTHONHASHSEED=0 python3 test_cross_domain_onenet.py
"""
import random
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np

from cross_domain_4d_loop_v2 import _run_tournament
from cross_domain_4d_market import MarketFourDomainPredictor
from cross_domain_net import math_measured_best
from cross_domain_onenet import (OneNetPolicy, run_cycle_onenet,
                                 run_tournament_onenet,
                                 verify_single_net_records)
from cross_domain_pricefeat import PriceFeatCrossDomainPolicy
from run_cross_domain_4d import _feature_diagnostics, _serialize_record
from run_design_b import build_probes
from run_engine_e import build_calc7
from run_engine_p import build_phys7

CANDS = [("DISTRIBUTE",), ("DISTRIBUTE", "COLLECT"),
         ("EXPAND_POW", "DISTRIBUTE", "COLLECT")]
# Distinct lengths on purpose: three 1-move sequences have
# IDENTICAL shared features (same size/complexity/depth/bind), so
# the REINFORCE gradient cancels exactly and no head moves — a
# property of the stub, not the net. These three differ in size,
# complexity, and depth, so each scores differently.
BASE = ("DISTRIBUTE", "COLLECT")


def _stub_eval(sizes, profits):
    """evaluate_fn returning fixed gate/size/profit per candidate."""
    def evaluate_fn(cand, base, yardstick, label=""):
        i = list(CANDS).index(tuple(cand))
        return {"gate_pass": True, "size": sizes[i],
                "profit": profits[i], "seq": tuple(cand)}
    return evaluate_fn


def _preds_for(policy, domain="math"):
    return MarketFourDomainPredictor(policy, domain)


def test_policy_is_shipped_policy():
    assert OneNetPolicy is PriceFeatCrossDomainPolicy
    pol = OneNetPolicy(seed=11)
    assert pol.W1.shape == (17, 16), f"W1 shape {pol.W1.shape}"
    assert pol.baseline == {0: 1.0 / 3.0, 1: 1.0 / 3.0}
    assert pol.n_updates == 0
    print("PASS test_policy_is_shipped_policy")


def test_single_net_trains_on_both_types():
    pol = OneNetPolicy(seed=11)
    ev = _stub_eval([3, 5, 4], [1.0, -2.0, 0.5])
    pred = _preds_for(pol)
    micro = _run_tournament(pred, pred, ev, math_measured_best, "math",
                            BASE, CANDS, "fat", label="t-micro")
    assert micro["train_record"] is not None
    before = pol.snapshot()
    pol.train([micro["train_record"]])
    assert pol.n_train == {0: 1, 1: 1}, f"micro record: {pol.n_train}"
    assert pol.n_updates == 2
    assert max(float(np.max(np.abs(a - b)))
               for a, b in zip(before, pol.snapshot())) > 1e-9, \
        "micro record did not move the weights (above float dust)"
    assert pol.baseline == {0: 1.0 / 3.0, 1: 1.0 / 3.0}, \
        "baseline must stay FIXED at chance (shipped rule)"
    macro = _run_tournament(pred, pred, ev, math_measured_best, "math",
                            BASE, CANDS, "lean", label="t-macro")
    assert macro["train_record"] is not None
    before = pol.snapshot()
    pol.train([macro["train_record"]])
    assert pol.n_train == {0: 2, 1: 2}, f"macro record: {pol.n_train}"
    assert pol.n_updates == 4
    assert max(float(np.max(np.abs(a - b)))
               for a, b in zip(before, pol.snapshot())) > 1e-9, \
        "macro record did not move the weights (above float dust)"
    print("PASS test_single_net_trains_on_both_types")


def test_single_net_predicts_both_types_no_gap():
    # One micro record updates BOTH heads (fat and lean) of the
    # SAME net — so there is no head the net "never trains on".
    pol = OneNetPolicy(seed=11)
    ev = _stub_eval([3, 5, 4], [1.0, -2.0, 0.5])
    pred = _preds_for(pol)
    micro = _run_tournament(pred, pred, ev, math_measured_best, "math",
                            BASE, CANDS, "fat", label="t-gap")
    fat_before = pol.W2_fat.copy()
    lean_before = pol.W2_lean.copy()
    pol.train([micro["train_record"]])
    assert not np.array_equal(fat_before, pol.W2_fat), \
        "micro record must update the fat head"
    assert not np.array_equal(lean_before, pol.W2_lean), \
        "micro record must ALSO update the lean head"
    # And the same net scores both yardsticks before AND after.
    assert isinstance(pol.score([0.0] * 16, 0), float)
    assert isinstance(pol.score([0.0] * 16, 1), float)
    print("PASS test_single_net_predicts_both_types_no_gap")


def test_pure_tournament_no_averaging_no_synergy():
    pol = OneNetPolicy(seed=11)
    ev = _stub_eval([3, 5, 4], [1.0, -2.0, 0.5])
    pred = _preds_for(pol)
    out = run_tournament_onenet(pred, ev, math_measured_best, "math",
                                BASE, CANDS, "fat", label="t-pure")
    scores = [pred.predict(c, BASE, pred.base_context(BASE))["pred_fat"]
              for c in CANDS]
    assert out["combined"] == scores, "combined must BE the net's scores"
    assert out["combined_scored"] == out["combined"]
    assert out["synergy_bonus_applied"] is False
    assert out["agreement"] is None
    assert out["single_net"] is True
    assert out["winner_idx"] == max(range(3), key=lambda i: (scores[i], -i))
    assert out["accuracy_micro"] == out["accuracy"] == out["accuracy_macro"]
    print("PASS test_pure_tournament_no_averaging_no_synergy")


def test_shared_policy_path_equals_pure_tournament():
    # Same policy, same candidates, same stub evals: the reused
    # two-net tournament with the policy in BOTH slots must give
    # the identical winner, accuracy, and train record as the pure
    # one-net tournament. The ONLY permitted difference is
    # combined_scored carrying +0.10 on the top candidate.
    for yardstick in ("fat", "lean"):
        pol = OneNetPolicy(seed=11)
        ev = _stub_eval([3, 5, 4], [1.0, -2.0, 0.5])
        pred = _preds_for(pol)
        two = _run_tournament(pred, pred, ev, math_measured_best, "math",
                              BASE, CANDS, yardstick, label="t-two")
        one = run_tournament_onenet(pred, ev, math_measured_best, "math",
                                    BASE, CANDS, yardstick, label="t-one")
        assert two["combined"] == one["combined"], yardstick
        assert two["winner_idx"] == one["winner_idx"], yardstick
        assert two["accuracy"] == one["accuracy"], yardstick
        assert two["train_record"] == one["train_record"], yardstick
        assert two["pred_fat_micro"] == two["pred_fat_macro"] == \
            one["pred_fat_micro"], yardstick
        diffs = [b - a for a, b in zip(two["combined"],
                                       two["combined_scored"])]
        top = two["winner_idx"]
        assert all(abs(d - (0.10 if i == top else 0.0)) < 1e-9
                   for i, d in enumerate(diffs)), (yardstick, diffs)
    print("PASS test_shared_policy_path_equals_pure_tournament")


def test_synergy_winner_neutral_bruteforce():
    # Adding +0.10 to the argmax candidate can never change the
    # argmax — over 2000 random score triples and eligible subsets.
    rng = random.Random(0)
    for _ in range(2000):
        scores = [rng.uniform(-5, 5) for _ in range(3)]
        elig = [i for i in range(3) if rng.random() < 0.8] or [0]
        top = max(elig, key=lambda i: (scores[i], -i))
        scored = list(scores)
        scored[top] += 0.10
        assert max(elig, key=lambda i: (scored[i], -i)) == top
    print("PASS test_synergy_winner_neutral_bruteforce")


def test_feature_vector_16dim_live_all_domains():
    # A real 4-round, 1-seed one-net cycle: every train record's
    # features are 16-dim, and the champions' price features are
    # LIVE (nonzero) on all four domains — not just math.
    pol = OneNetPolicy(seed=11)
    recs = run_cycle_onenet(
        pol, build_probes(), build_calc7(), *build_phys7(),
        random.Random(11), random.Random(11),
        random.Random(11), random.Random(11),
        rounds=4, label="test", seed=11, train=True)
    n_train_records = 0
    for rec in recs:
        for which in ("micro", "macro"):
            t = rec.get(which)
            if t and t.get("train_record"):
                n_train_records += 1
                for f in t["train_record"]["features"]:
                    assert len(f) == 16, f"{rec['domain']} {which}: {len(f)}"
    assert n_train_records > 0
    ser = [_serialize_record(r) for r in recs]
    diag = _feature_diagnostics(ser)
    for domain in ("math", "code", "calculus", "physics"):
        for champ in ("fat_price_features", "lean_price_features"):
            vals = diag[f"{domain}_{champ}"]
            assert vals["avg_cost"] > 0, \
                f"{domain} {champ} avg_cost is 0 — price features dead"
            assert vals["log_mean_usage"] > 0, \
                f"{domain} {champ} log_mean_usage is 0"
    print("PASS test_feature_vector_16dim_live_all_domains "
          f"(train records {n_train_records}, "
          f"math avg_cost {diag['math_fat_price_features']['avg_cost']}, "
          f"code {diag['code_fat_price_features']['avg_cost']}, "
          f"calc {diag['calculus_fat_price_features']['avg_cost']}, "
          f"phys {diag['physics_fat_price_features']['avg_cost']})")


def test_cycle_records_verify_as_one_net():
    pol = OneNetPolicy(seed=11)
    recs = run_cycle_onenet(
        pol, build_probes(), build_calc7(), *build_phys7(),
        random.Random(11), random.Random(11),
        random.Random(11), random.Random(11),
        rounds=4, label="test", seed=11, train=True)
    v = verify_single_net_records(recs)
    assert v["failures"] == [], v["failures"]
    assert v["n_tournaments"] == 32, v["n_tournaments"]
    assert v["n_checked"] == 32
    for rec in recs:
        for which in ("micro", "macro"):
            t = rec.get(which)
            if t is None:
                continue
            assert t["accuracy_micro"] == t["accuracy"]
            assert t["accuracy_macro"] == t["accuracy"]
    # The single net trained on both types: updates from micro AND
    # macro records (each record = 2 head-updates).
    assert pol.n_updates > 0 and pol.n_updates % 2 == 0
    print(f"PASS test_cycle_records_verify_as_one_net "
          f"(tournaments {v['n_tournaments']}, n_updates {pol.n_updates})")


TESTS = [
    test_policy_is_shipped_policy,
    test_single_net_trains_on_both_types,
    test_single_net_predicts_both_types_no_gap,
    test_pure_tournament_no_averaging_no_synergy,
    test_shared_policy_path_equals_pure_tournament,
    test_synergy_winner_neutral_bruteforce,
    test_feature_vector_16dim_live_all_domains,
    test_cycle_records_verify_as_one_net,
]


def main():
    passed = 0
    for t in TESTS:
        t()
        passed += 1
    print(f"{passed}/{len(TESTS)} one-net tests passed")
    return passed


if __name__ == "__main__":
    main()
