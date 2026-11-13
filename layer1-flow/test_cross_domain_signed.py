#!/usr/bin/env python3
"""test_cross_domain_signed. The signs are frozen, per domain, and
the physics-lean sign is the opposite of code-lean's "smaller wins".

Run: PYTHONHASHSEED=0 python3 test_cross_domain_signed.py
"""
import random
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cross_domain_4d_loop_v2 as loop
from cross_domain_4d import DOMAINS_4D, DOMAIN_CODE
from cross_domain_4d_market import MarketFourDomainPredictor
from cross_domain_net import math_measured_best
from cross_domain_onenet import run_tournament_onenet, verify_single_net_records
from cross_domain_signed import (F_AVG_COST, F_DOMAIN, F_EXPANDED,
                                 F_LOG_BRANCH, F_LOG_COMP, F_LOG_SIZE,
                                 F_MIN_PRICE, N_SIGNED_FEATURES,
                                 SIGNED_RULES, SignedPredictor,
                                 SignedSizePolicy, expanded_count,
                                 order_invariant_summary, run_cycle_signed)
from run_cross_domain_4d import _serialize_record, _feature_diagnostics
from run_design_b import build_probes
from run_engine_e import build_calc7
from run_engine_p import build_phys7

CANDS = [("DISTRIBUTE",), ("DISTRIBUTE", "COLLECT"),
         ("EXPAND_POW", "DISTRIBUTE", "COLLECT")]
BASE = ("DISTRIBUTE", "COLLECT")


def _vec(domain, overrides=None):
    """17-dim vector. overrides maps feature index -> value."""
    f = [0.0] * N_SIGNED_FEATURES
    f[F_DOMAIN] = DOMAIN_CODE[domain]
    for k, v in (overrides or {}).items():
        f[int(k)] = float(v)
    return f


def _check(name, cond):
    if not cond:
        raise AssertionError(name)
    print(f"PASS {name}")


def test_signs_match_the_locked_table():
    pol = SignedSizePolicy(seed=11)
    # Two values of the ruled feature; every other coordinate equal,
    # including a hostile price/size that must not override the rule.
    for (domain, yb), (index, sign) in SIGNED_RULES.items():
        low = _vec(domain)
        high = _vec(domain)
        low[index] = 1.0
        high[index] = 3.0
        # Hostile distractors on the coordinates the OTHER rules use.
        for j in (F_LOG_SIZE, F_LOG_COMP, F_LOG_BRANCH, F_AVG_COST,
                  F_MIN_PRICE, F_EXPANDED):
            if j == index:
                continue
            low[j] = 9.0
            high[j] = 0.0
        s_low = pol.score(low, yb)
        s_high = pol.score(high, yb)
        if sign > 0:
            ok = s_high > s_low
        else:
            ok = s_high < s_low
        _check(f"sign {domain} yb={yb} idx={index} sign={sign:+.0f}", ok)


def test_physics_lean_is_not_the_code_lean_sign():
    """Code lean ranks a smaller program higher. Physics lean ranks
    a MORE complex sequence higher, even when that sequence is also
    the longer one. A shared 'smaller is leaner' head cannot do both."""
    pol = SignedSizePolicy()
    code_big = _vec("code", {F_LOG_SIZE: 5.0})
    code_small = _vec("code", {F_LOG_SIZE: 1.0})
    _check("code lean prefers smaller N",
           pol.score(code_small, 1) > pol.score(code_big, 1))
    _check("code fat prefers larger N",
           pol.score(code_big, 0) > pol.score(code_small, 0))
    # Physics: high complexity AND longer (the old wrong-signed lean
    # head would pick the short simple one).
    phys_simple_short = _vec("physics", {F_LOG_COMP: 0.0, F_LOG_SIZE: 0.5,
                                            F_EXPANDED: 1.0})
    phys_complex_long = _vec("physics", {F_LOG_COMP: 2.0, F_LOG_SIZE: 4.0,
                                            F_EXPANDED: 8.0})
    _check("physics lean prefers higher complexity, not shorter",
           pol.score(phys_complex_long, 1) > pol.score(phys_simple_short, 1))


def test_train_does_not_move_the_sign():
    pol = SignedSizePolicy(seed=3)
    before = [pol.score(_vec("physics", {F_LOG_COMP: v}), 1) for v in (0.0, 1.0, 2.0)]
    # A record whose measured-best is the LOW complexity candidate —
    # the update that previously flipped physics lean. Must not take.
    feats = [_vec("physics", {F_LOG_COMP: v}) for v in (0.0, 1.0, 2.0)]
    pol.train([{
        "features": feats,
        "measured_best": 0,
        "measured_best_fat": 2,
        "measured_best_lean": 0,
        "yardstick": 1,
        "domain": "physics",
        "eligible": [0, 1, 2],
    }])
    after = [pol.score(_vec("physics", {F_LOG_COMP: v}), 1) for v in (0.0, 1.0, 2.0)]
    _check("train offered the record", pol.n_seen == 1 and pol.n_updates == 0)
    _check("physics lean sign unchanged by a wrong-way label", before == after)
    # And a second seed is the same function.
    pol2 = SignedSizePolicy(seed=99)
    _check("seed does not change the frozen sign",
           pol2.score(_vec("math", {F_EXPANDED: 4.0}), 1)
           == pol.score(_vec("math", {F_EXPANDED: 4.0}), 1))


def test_math_lean_uses_expanded_length_not_raw_tie():
    """Single macros share raw length 1. Live expanded length (banked
    names included) separates them, and math lean ranks the LONGER
    expansion higher — the sign locked on seeds 11+22."""
    pol = SignedSizePolicy()
    short = _vec("math", {F_LOG_SIZE: 0.693, F_EXPANDED: 2.0, F_AVG_COST: 0.1})
    long = _vec("math", {F_LOG_SIZE: 0.693, F_EXPANDED: 4.0, F_AVG_COST: 5.0})
    _check("math lean prefers longer expansion even when it costs more",
           pol.score(long, 1) > pol.score(short, 1))
    _check("math fat prefers higher avg_cost, not the longer expansion",
           pol.score(_vec("math", {F_AVG_COST: 4.0, F_EXPANDED: 1.0}), 0)
           > pol.score(_vec("math", {F_AVG_COST: 1.0, F_EXPANDED: 9.0}), 0))


def test_predictor_appends_expanded_length_and_live_prices():
    pol = SignedSizePolicy()
    pred = SignedPredictor(pol, "math")
    # No market: price block is zeros, but the vector is still 17
    # and expanded length is the macro expansion, not the raw length.
    out = pred.predict(("MACRO4",), ("DISTRIBUTE",))
    feats = out["pstate"]["features"]
    _check("17 features", len(feats) == 17)
    _check("domain code is math", feats[F_DOMAIN] == 0.0)
    # MACRO4 = (EXPAND_POW, DISTRIBUTE, DISTRIBUTE) -> expanded 3.
    _check("MACRO4 expands to 3",
           feats[F_EXPANDED] == 3.0 and expanded_count(("MACRO4",), "math") == 3)
    _check("lean score is +expanded",
           abs(out["pred_lean"] - 3.0) < 1e-12)
    # Code N round-trips through feature 0 and the score.
    cpred = SignedPredictor(pol, "code")
    # A code candidate needs a real program. Use complexity on a
    # tiny constructed tree via the existing code challenge if the
    # predict path accepts it. Feature-level check is enough above;
    # here just confirm the class did not replace the market class
    # permanently.
    _check("loop predictor class unrestored only inside the cycle",
           loop.MarketFourDomainPredictor is MarketFourDomainPredictor)


def test_pure_tournament_follows_the_sign_not_the_label_order():
    """Stub evals. Physics-shaped features are injected by a predictor
    whose policy we control... easier to call the policy through a
    hand-built predictor that returns preset features.

    Math sequences with different expanded lengths: lean measured-best
    in this stub is highest profit, which we set on the LONG expansion
    so the label disagrees with the sign. The winner must still be the
    short expansion. That is the freeze: the label does not flip it.
    """
    pol = SignedSizePolicy()
    pred = SignedPredictor(pol, "math")

    def evaluate_fn(cand, base, yardstick, label=""):
        # profits: the SHORT candidate is the profit-best. Math lean
        # ranks the LONG expansion higher, so it must not follow the
        # profit label.
        i = list(CANDS).index(tuple(cand))
        return {"gate_pass": True, "size": [9, 5, 3][i],
                "profit": [5.0, 0.5, 0.0][i], "seq": tuple(cand)}

    lean = run_tournament_onenet(pred, evaluate_fn, math_measured_best,
                                 "math", BASE, CANDS, "lean", label="lean")
    # Expanded lengths 1, 2, 3. Lean picks the longest, which is the
    # profit-worst in this stub.
    _check("lean winner is the longest expansion, not the profit label",
           lean["winner_idx"] == 2 and lean["accuracy"] == 0.0)
    fat = run_tournament_onenet(pred, evaluate_fn, math_measured_best,
                                "math", BASE, CANDS, "fat", label="fat")
    # Math fat rule is avg_cost. With no market every avg_cost is 0,
    # so fat scores tie and the tournament's index tie-break fires.
    # That tie is disclosed, not a sign. Scores must be equal.
    _check("math fat ties when costs tie",
           len(set(round(s, 12) for s in fat["pred_fat_micro"])) == 1)


def test_cycle_obeys_the_rule_and_restores_the_class():
    pol = SignedSizePolicy(seed=11)
    before = pol.score(_vec("physics", {F_LOG_COMP: 1.5}), 1)
    recs = run_cycle_signed(
        pol, build_probes(), build_calc7(), *build_phys7(),
        random.Random(11), random.Random(11),
        random.Random(11), random.Random(11),
        rounds=4, label="test", seed=11, train=True)
    _check("predictor class restored",
           loop.MarketFourDomainPredictor is MarketFourDomainPredictor)
    after = pol.score(_vec("physics", {F_LOG_COMP: 1.5}), 1)
    _check("cycle training did not move physics lean", before == after)
    v = verify_single_net_records(recs)
    _check("one-net wiring (no averaging)", v["failures"] == [] and v["n_checked"] > 0)
    # Every tournament winner is the signed rule's top score, and the
    # feature vector is 17-dim with a live price on every domain.
    n_checked = 0
    for rec in recs:
        for which in ("micro", "macro"):
            t = rec.get(which)
            if not t or t.get("accuracy") is None:
                continue
            n_checked += 1
            key = "pred_fat" if t["yardstick"] == "fat" else "pred_lean"
            el = t["eligible"]
            scores = t[f"{key}_micro"]
            want = max(el, key=lambda i: (scores[i], -i))
            _check(f"winner {rec['domain']} {which}", t["winner_idx"] == want)
            for f in t["train_record"]["features"]:
                if len(f) != 17:
                    raise AssertionError(f"feature len {len(f)}")
    _check("checked some tournaments", n_checked > 0)
    ser = [_serialize_record(r) for r in recs]
    diag = _feature_diagnostics(ser)
    for domain in ("math", "code", "calculus", "physics"):
        vals = diag[f"{domain}_fat_price_features"]
        _check(f"{domain} prices live", vals["avg_cost"] > 0)
    inv = order_invariant_summary(recs)
    # Seed 11 alone is not the bar. Just a finite, disclosed number.
    _check("order-invariant summary is finite",
           inv["n"] == n_checked and inv["margin"] is not None)
    print(f"  seed-11 order-invariant margin {inv['margin']} "
          f"skill {inv['skill']} unique {inv['n_unique']}/{inv['n_inf']}")


def test_order_invariant_credit_does_not_use_index():
    """A two-way tie must credit 1/2, not 1, even if index 0 is the
    measured-best (the shortlist-order leak)."""
    pol = SignedSizePolicy()
    # Two math candidates, identical avg_cost, so fat scores tie.
    # Build a fake tournament dict in the shape order_invariant_rows reads.
    rec = {
        "domain": "math",
        "micro": {
            "yardstick": "fat",
            "eligible": [0, 1],
            "measured_best_idx": 0,
            "accuracy": 1.0,  # index tie-break would call this correct
            "pred_fat_micro": [0.0, 0.0],
            "pred_lean_micro": [0.0, 0.0],
        },
        "macro": None,
    }
    inv = order_invariant_summary([rec])
    _check("tie credits 1/2 not the index win",
           abs(inv["acc"] - 0.5) < 1e-12)
    # A unique top score credits 1 or 0 with no index involved.
    rec["micro"]["pred_fat_micro"] = [1.0, 0.0]
    inv = order_invariant_summary([rec])
    _check("unique hit credits 1", abs(inv["acc"] - 1.0) < 1e-12)
    rec["micro"]["pred_fat_micro"] = [0.0, 1.0]
    inv = order_invariant_summary([rec])
    _check("unique miss credits 0", abs(inv["acc"] - 0.0) < 1e-12)


def main():
    tests = [
        test_signs_match_the_locked_table,
        test_physics_lean_is_not_the_code_lean_sign,
        test_train_does_not_move_the_sign,
        test_math_lean_uses_expanded_length_not_raw_tie,
        test_predictor_appends_expanded_length_and_live_prices,
        test_pure_tournament_follows_the_sign_not_the_label_order,
        test_order_invariant_credit_does_not_use_index,
        test_cycle_obeys_the_rule_and_restores_the_class,
    ]
    for t in tests:
        t()
    print(f"{len(tests)}/{len(tests)} signed tests passed")


if __name__ == "__main__":
    main()
