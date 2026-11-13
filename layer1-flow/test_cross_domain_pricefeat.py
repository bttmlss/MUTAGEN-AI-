#!/usr/bin/env python3
"""test_cross_domain_pricefeat: tests for the price/usage-features
cross-domain net test (cross_domain_pricefeat.py).

Run: python3 test_cross_domain_pricefeat.py
"""
import os
import random
import sys
from types import SimpleNamespace
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np

from cross_domain_net import CrossDomainTournament, math_measured_best
from cross_domain_pricefeat import (
    N_FEATURES, N_PRICE_FEATURES, PRICEFEAT_POLICY_INPUT_DIM,
    PriceFeatCrossDomainPolicy, PriceFeatPredictor,
    PriceFeatStubPredictor, extended_features, price_usage_features,
    run_cross_domain_pricefeat_cycle)
from abc_tournament import STOCK_MACROS
from code_complexity import complexity_vector
from expr import Add, Call, Const, Let, Mul, Pow, Var
from marketplace import Marketplace
from run_design_b import build_probes

PASS = []
FAIL = []


def check(name, cond, info=""):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name + (f": {info}" if info else ""))


# --- constructed evals / programs (same as test_cross_domain_normimp.py) ---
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
P1 = Let("u0", Add((Const(2), Var("x"))),
         Mul((Var("u0"), Const(3))))

BASE_MATH = ("EXPAND_POW", "DISTRIBUTE", "COLLECT")
BASE_CODE = P0


def _market_with_usage():
    """A marketplace where EXPAND_POW and DISTRIBUTE have each been
    used 5 times (price 2.0) and COLLECT once (price 1.2); MACRO2
    used 10 times (price 3.0). Fresh moves (FACTOR) stay at 1.0."""
    m = Marketplace()
    for _ in range(5):
        m.record(("EXPAND_POW", "DISTRIBUTE"))
    m.record(("COLLECT",))
    for _ in range(10):
        m.record(("MACRO2",))
    return m


def t1_avg_cost_matches_market():
    m = _market_with_usage()
    seq = ("EXPAND_POW", "DISTRIBUTE")
    pf = price_usage_features(seq, BASE_MATH, "math", market=m,
                              stock_macros=STOCK_MACROS)
    check("t1_avg_cost_matches",
          abs(pf[0] - m.avg_cost(seq)) < 1e-9,
          f"avg_cost feature {pf[0]} == market {m.avg_cost(seq)} (2.0)")
    check("t1_max_min_price",
          abs(pf[1] - 2.0) < 1e-9 and abs(pf[2] - 2.0) < 1e-9,
          f"max {pf[1]}, min {pf[2]} (both moves price 2.0)")
    check("t1_usage_logs",
          abs(pf[3] - np.log1p(5.0)) < 1e-9
          and abs(pf[4] - np.log1p(5)) < 1e-9,
          f"log_mean_usage {pf[3]:.4f}, log_max_usage {pf[4]:.4f}")
    check("t1_n_banked_zero_for_singles",
          pf[5] == 0.0, f"singles are not banked macros: n_banked {pf[5]}")


def t2_reads_do_not_move_market():
    m = _market_with_usage()
    before_usage = dict(m.usage)
    before_avg = m.avg_cost(("EXPAND_POW", "DISTRIBUTE", "COLLECT"))
    seqs = [("EXPAND_POW", "DISTRIBUTE"), ("MACRO2",),
            ("FACTOR",), ("EXPAND_POW", "DISTRIBUTE", "COLLECT")]
    for seq in seqs:
        price_usage_features(seq, BASE_MATH, "math", market=m,
                             stock_macros=STOCK_MACROS)
        extended_features(seq, BASE_MATH, "math", market=m,
                          stock_macros=STOCK_MACROS)
    after_usage = dict(m.usage)
    after_avg = m.avg_cost(("EXPAND_POW", "DISTRIBUTE", "COLLECT"))
    check("t2_market_unmoved",
          before_usage == after_usage and abs(before_avg - after_avg) < 1e-9,
          f"usage {before_usage} unchanged after {len(seqs) * 2} feature reads")


def t3_features_change_with_prices():
    m = Marketplace()  # fresh: everything at base price 1.0
    seq = ("MACRO2",)
    pf_fresh = price_usage_features(seq, BASE_MATH, "math", market=m,
                                    stock_macros=STOCK_MACROS)
    check("t3_fresh_price",
          abs(pf_fresh[0] - 1.0) < 1e-9 and abs(pf_fresh[1] - 1.0) < 1e-9,
          f"fresh MACRO2 avg_cost {pf_fresh[0]} (base 1.0)")
    for _ in range(10):
        m.record(("MACRO2",))
    pf_used = price_usage_features(seq, BASE_MATH, "math", market=m,
                                   stock_macros=STOCK_MACROS)
    check("t3_used_price_higher",
          abs(pf_used[0] - 3.0) < 1e-9 and pf_used[0] > pf_fresh[0],
          f"much-used MACRO2 avg_cost {pf_used[0]} (1.0 + 10*0.2 = 3.0)")
    check("t3_usage_log_grows",
          pf_used[3] > pf_fresh[3] and pf_used[4] > pf_fresh[4],
          f"log_mean_usage {pf_fresh[3]:.3f} -> {pf_used[3]:.3f}")
    check("t3_n_banked_macro",
          pf_used[5] == 1.0,
          f"single stock macro has n_banked {pf_used[5]}")


def t4_n_banked():
    m = Marketplace()
    # Stock macros count; plain singles do not.
    pf_stock = price_usage_features(("MACRO2",), BASE_MATH, "math",
                                    market=m, stock_macros=STOCK_MACROS)
    pf_single = price_usage_features(("EXPAND_POW",), BASE_MATH, "math",
                                     market=m, stock_macros=STOCK_MACROS)
    pf_mixed = price_usage_features(("MACRO2", "EXPAND_POW", "MACRO3"),
                                    BASE_MATH, "math", market=m,
                                    stock_macros=STOCK_MACROS)
    check("t4_n_banked_stock",
          pf_stock[5] == 1.0 and pf_single[5] == 0.0
          and pf_mixed[5] == 2.0,
          f"MACRO2 -> 1, single -> 0, mixed -> 2 (got {pf_stock[5]}, "
          f"{pf_single[5]}, {pf_mixed[5]})")
    # A live bank's entries count too (namespace stub with an
    # entries dict — price_usage_features only reads .entries).
    fake_bank = SimpleNamespace(entries={"BANK1": {"punch": 1.0}})
    pf_bank = price_usage_features(("BANK1", "EXPAND_POW"), BASE_MATH,
                                   "math", market=m, bank=fake_bank,
                                   stock_macros=())
    check("t4_n_banked_bank_entries",
          pf_bank[5] == 1.0,
          f"bank entry BANK1 counts: n_banked {pf_bank[5]}")
    # Empty candidate -> all zeros, no division by zero.
    pf_empty = price_usage_features((), BASE_MATH, "math", market=m,
                                    stock_macros=STOCK_MACROS)
    check("t4_empty_candidate_zeros",
          pf_empty == [0.0] * N_PRICE_FEATURES, f"empty -> {pf_empty}")


def t5_same_length_math_and_code():
    m = _market_with_usage()
    fm = extended_features(("EXPAND_POW", "DISTRIBUTE"), BASE_MATH,
                           "math", market=m, stock_macros=STOCK_MACROS)
    fc = extended_features(P1, BASE_CODE, "code")
    check("t5_length_16_both",
          len(fm) == N_FEATURES == 16 and len(fc) == N_FEATURES == 16,
          f"math {len(fm)}, code {len(fc)} (N_FEATURES {N_FEATURES})")
    check("t5_code_price_features_zero",
          fc[10:] == [0.0] * N_PRICE_FEATURES,
          f"code price features {fc[10:]} (no code marketplace)")
    check("t5_domain_bit_flags_code",
          fm[8] == 0.0 and fc[8] == 1.0,
          f"domain bit math {fm[8]}, code {fc[8]}")
    check("t5_math_price_features_nonzero",
          fm[10] > 0.0,
          f"math avg_cost feature {fm[10]} (live market)")


def t6_policy_input_dim():
    pol = PriceFeatCrossDomainPolicy(seed=0)
    check("t6_w1_shape",
          pol.W1.shape == (PRICEFEAT_POLICY_INPUT_DIM, 16),
          f"W1 {pol.W1.shape} (input dim {PRICEFEAT_POLICY_INPUT_DIM})")
    m = _market_with_usage()
    feats = extended_features(("EXPAND_POW", "DISTRIBUTE"), BASE_MATH,
                              "math", market=m, stock_macros=STOCK_MACROS)
    check("t6_input_dim_matches_vector",
          pol.W1.shape[0] == len(feats) + 1,
          f"W1 rows {pol.W1.shape[0]} == len(feats)+1 = {len(feats) + 1}")
    # score() works on the 16-dim vector (no shape error) and the
    # policy trains on a 16-dim record (weights move).
    s = pol.score(feats, 0)
    before = pol.snapshot()
    rec = {"features": [feats, feats, feats],
           "measured_best_fat": 0, "measured_best_lean": 1,
           "yardstick": 0, "domain": "math"}
    out = pol.train([rec])
    after = pol.snapshot()
    moved = any(not np.array_equal(a, b) for a, b in zip(before, after))
    check("t6_score_and_train",
          isinstance(s, float) and out["n"] == 1 and moved,
          f"score {s:.4f}, train n={out['n']}, weights moved={moved}")


def t7_predictor_carries_extended_features():
    m = _market_with_usage()
    pol = PriceFeatCrossDomainPolicy(seed=0)
    pred = PriceFeatPredictor(pol, "math", market=m,
                              stock_macros=STOCK_MACROS)
    out = pred.predict(("EXPAND_POW", "DISTRIBUTE"), BASE_MATH)
    check("t7_pstate_16_dim",
          len(out["pstate"]["features"]) == 16,
          f"pstate features {len(out['pstate']['features'])}")
    check("t7_pstate_price_live",
          out["pstate"]["features"][10] > 0.0,
          f"pstate avg_cost {out['pstate']['features'][10]}")
    # base_context carries the market to both predictors' predict.
    ctx = pred.base_context(BASE_MATH)
    check("t7_base_context_market",
          ctx.get("market") is m and ctx.get("stock_macros") is STOCK_MACROS,
          "base_context carries market + stock_macros")


def t8_stub_tournament_binary_target():
    # Two stub predictors, same predictions: fat [3,2,1] picks
    # candidate 0 (the biggest, size 5 — the fat measured-best);
    # lean [1,3,2] picks candidate 1 (profit 2.8 — the lean
    # measured-best). The tournament accuracy is the BINARY win
    # against the yardstick measured-best, and the train record
    # carries 16-dim features.
    def ev_fn(cand, base, yardstick, label=""):
        return MATH_EVALS[int(label.rsplit("-", 1)[-1])]

    def make_stub():
        return PriceFeatStubPredictor([3.0, 2.0, 1.0], [1.0, 3.0, 2.0],
                                      domain="math")

    tourney = CrossDomainTournament(make_stub(), make_stub(), ev_fn,
                                    math_measured_best, "math")
    cands = [("A", "B", "C", "D", "E"), ("A", "B", "C"),
             ("A", "B", "C", "D")]
    res = tourney.run(BASE_MATH, cands, "fat", label="t8")
    check("t8_fat_accuracy_binary",
          res["accuracy"] == 1.0 and res["measured_best_idx"] == 0,
          f"winner {res['winner_idx']} == measured-best 0")
    check("t8_train_record_16_dim",
          res["train_record"] is not None
          and all(len(f) == 16 for f in res["train_record"]["features"]),
          "train record features are 16-dim")
    check("t8_train_record_price_live",
          res["train_record"]["features"][0][10] == 0.0,
          "stub has no market, so price features are 0.0 (documented)")


def t9_cycle_runs_and_features_live():
    probes = build_probes()
    pol_micro = PriceFeatCrossDomainPolicy(seed=11)
    pol_macro = PriceFeatCrossDomainPolicy(seed=22)
    recs = run_cross_domain_pricefeat_cycle(
        pol_micro, pol_macro, probes,
        random.Random(11), random.Random(11),
        rounds=2, label="t9", clean="C1", family="mixed", seed=11,
        train=True)
    check("t9_cycle_4_records",
          len(recs) == 4,
          f"{len(recs)} records (2 rounds x 2 domains)")
    math_recs = [r for r in recs if r["domain"] == "math"]
    check("t9_math_price_features_live",
          all(r["fat_price_features"][0] > 0.0 for r in math_recs)
          and all(r["lean_price_features"][0] > 0.0 for r in math_recs),
          "math champions' avg_cost features are nonzero (live market)")
    code_recs = [r for r in recs if r["domain"] == "code"]
    check("t9_code_price_features_zero",
          all(r["fat_price_features"] == [0.0] * N_PRICE_FEATURES
              for r in code_recs),
          "code champions' price features are all zero (no code market)")
    # The train records the cycle produced carry 16-dim features.
    n16 = 0
    n_total = 0
    for r in recs:
        for key in ("micro", "macro"):
            t = r[key]
            if t is not None and t.get("train_record") is not None:
                n_total += 1
                if all(len(f) == 16
                       for f in t["train_record"]["features"]):
                    n16 += 1
    check("t9_train_records_16_dim",
          n_total > 0 and n16 == n_total,
          f"{n16}/{n_total} train records have 16-dim features")
    check("t9_policies_trained",
          pol_micro.n_updates > 0 and pol_macro.n_updates > 0,
          f"micro updates {pol_micro.n_updates}, "
          f"macro updates {pol_macro.n_updates}")


def t10_transfer_wiring():
    # Train on math only (1 round), then a train=False zero-shot
    # pass — the transfer wiring runs without error and the
    # zero-shot records exist for the code domain.
    probes = build_probes()
    pol_micro = PriceFeatCrossDomainPolicy(seed=11)
    pol_macro = PriceFeatCrossDomainPolicy(seed=22)
    recs = run_cross_domain_pricefeat_cycle(
        pol_micro, pol_macro, probes,
        random.Random(11), random.Random(11),
        rounds=1, label="t10", clean="C1", family="mixed", seed=11,
        train=True, train_domains={"math"})
    check("t10_math_only_trains",
          len(recs) == 2 and pol_micro.n_updates > 0,
          f"{len(recs)} records, micro updates {pol_micro.n_updates}")
    recs_z = run_cross_domain_pricefeat_cycle(
        pol_micro, pol_macro, probes,
        random.Random(11), random.Random(11),
        rounds=1, label="t10z", clean="C1", family="mixed", seed=11,
        train=False)
    code_z = [r for r in recs_z if r["domain"] == "code"]
    check("t10_zeroshot_code_records",
          len(code_z) == 1 and code_z[0]["micro"] is not None,
          "zero-shot code round ran with no training")


def main():
    t1_avg_cost_matches_market()
    t2_reads_do_not_move_market()
    t3_features_change_with_prices()
    t4_n_banked()
    t5_same_length_math_and_code()
    t6_policy_input_dim()
    t7_predictor_carries_extended_features()
    t8_stub_tournament_binary_target()
    t9_cycle_runs_and_features_live()
    t10_transfer_wiring()
    print(f"\nTEST_CROSS_DOMAIN_PRICEFEAT {len(PASS)}/{len(PASS) + len(FAIL)} passed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
