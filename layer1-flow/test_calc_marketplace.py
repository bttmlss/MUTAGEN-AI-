#!/usr/bin/env python3
"""test_calc_marketplace: independent tests for the calculus
marketplace (calc_marketplace.py) and its ABC-tournament rewiring
(calc_abc_marketplace.py). Run: python3 test_calc_marketplace.py.
Prints PASS/FAIL per test and a summary. Exit code 0 iff all pass.

Proves:
  1. profit = bounty - avg_cost; prices rise 0.2 per use from 1.0.
  2. the lean tournament's measured-best is the HIGHEST-PROFIT
     eligible candidate (constructed case, verified against an
     independent shadow-market simulation), and accuracy is 1.0
     exactly when the net's winner agrees with it.
  3. the lean tie-break: equal profit -> smaller size, then fewer moves.
  4. reading prices for features NEVER moves the market (pure reads),
     while lean tournament evaluation DOES move it — and micro (fat)
     evaluation does not.
  5. the gate is NOT weakened: a deriv-unresolved candidate
     (Engine E's old base, 7/7-able but calc_score 0.367) is
     ineligible in the marketplace tournament.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from calc_abc_tournament import (CHAMP22, CalcPredictor, CalcStubPredictor,
                                 calc_bounty, calc_gate,
                                 evaluate_calc_candidate,
                                 run_calc_fat_lean_cycle)
from calc_abc_marketplace import (CalcMarketplaceABCTournament,
                                  calc_lean_rank_key,
                                  run_calc_marketplace_cycle)
from calc_marketplace import (CALC_MACROS, CALC_MOVES, CalcMarketplace,
                              calc_price_features)
from marketplace import BASE_PRICE, PRICE_STEP
from run_engine_e import build_calc7

FAILURES = []
PASSES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}" + (f": {detail}" if detail else ""))
        PASSES.append(name)
    else:
        print(f"FAIL {name}" + (f": {detail}" if detail else ""))
        FAILURES.append(name)


# Verified gate-passing sequences with DISTINCT sizes/bounties
# (measured 2026-11-11, deterministic — evaluate_calc uses fixed
# per-probe seeds; S57/S103 as in test_calc_abc_tournament.py):
#   S57     vec (57, 0, 5)   Pareto-dominates CHAMP22 -> lean bounty 1.5
#   CHAMP22 vec (58, 0, 5)   base itself                 -> lean bounty 1.0
#   S103    vec (103, 0, 3)  bigger, does not dominate    -> lean bounty 1.0
S57 = ("DERIV_EXPAND", "MACRO3", "SPLIT_COEFF", "MACRO10", "MACRO6",
       "MACRO2", "MACRO9", "EXPAND_POW", "MACRO14", "MACRO8",
       "MACRO6", "COLLECT")
S103 = tuple(CHAMP22) + ("MACRO3",)
# Engine E's old base: passes some probes but leaves Derivs
# unresolved on CALC4/CALC5/CALC7 — the gaming catch. Must FAIL.
E_BASE = ("DERIV_EXPAND", "EXPAND_POW", "COLLECT")


def _probes():
    return build_calc7()


def _lean_bounties(cands, base, probes):
    """Calculus lean bounty per candidate (1.0 gate pass, +0.5
    Pareto-improving on the base), from the reused evaluator."""
    out = []
    for c in cands:
        ev = evaluate_calc_candidate(c, base, probes)
        out.append(calc_bounty(ev["gate_pass"],
                               ev["pareto_improves_on_base"]))
    return out


def _shadow_profits(cands, bounties):
    """Independent simulation of the tournament's record-then-price
    order on a fresh shadow market: record candidate i, then price
    it. Returns (profits, avg_costs)."""
    shadow = CalcMarketplace()
    profits, costs = [], []
    for c, b in zip(cands, bounties):
        shadow.record(c)
        costs.append(shadow.avg_cost(c))
        profits.append(shadow.profit(b, c))
    return profits, costs


# ---------------------------------------------------------------- t1: constants


def t1_market_constants():
    """Same base price / step as math; calculus-native vocabulary
    present; every calculus move starts at 1.0."""
    m = CalcMarketplace()
    check("t1_market_constants",
          m.base == BASE_PRICE == 1.0 and m.step == PRICE_STEP == 0.2
          and all(x in CALC_MOVES
                  for x in ("DERIV_EXPAND", "DERIV_MERGE", "DERIV_LIFT"))
          and set(CALC_MACROS) == {"MACRO13", "MACRO14"}
          and all(m.price(x) == 1.0 for x in CALC_MOVES),
          f"base={m.base} step={m.step} CALC_MOVES={CALC_MOVES}")


# ---------------------------------------------------------------- t2: price rises


def t2_prices_rise_0_2_per_use():
    """Each use adds exactly 0.2; untouched moves stay at 1.0."""
    m = CalcMarketplace()
    for _ in range(5):
        m.record(("MACRO14",))
    m.record(("MACRO3",))
    check("t2_prices_rise_0_2_per_use",
          m.price("MACRO14") == 2.0 and m.price("MACRO3") == 1.2
          and m.price("DERIV_EXPAND") == 1.0
          and m.usage == {"MACRO14": 5, "MACRO3": 1},
          f"MACRO14={m.price('MACRO14')} MACRO3={m.price('MACRO3')} "
          f"DERIV_EXPAND={m.price('DERIV_EXPAND')}")


# ---------------------------------------------------------------- t3: profit formula


def t3_profit_is_bounty_minus_avg_cost():
    """profit = bounty - avg_cost, by hand: MACRO14 used 3x (1.6),
    MACRO3 used 1x (1.2) -> avg_cost 1.4, profit(1.5) = 0.1,
    total (reporting only) = 2.9. Empty sequence costs 0.0."""
    m = CalcMarketplace()
    for _ in range(3):
        m.record(("MACRO14",))
    m.record(("MACRO3",))
    seq = ("MACRO14", "MACRO3")
    check("t3_profit_is_bounty_minus_avg_cost",
          abs(m.avg_cost(seq) - 1.4) < 1e-9
          and abs(m.profit(1.5, seq) - 0.1) < 1e-9
          and abs(m.total(1.5, seq) - 2.9) < 1e-9
          and m.avg_cost(()) == 0.0 and m.profit(1.0, ()) == 1.0,
          f"avg_cost={m.avg_cost(seq)} profit={m.profit(1.5, seq)} "
          f"total={m.total(1.5, seq)}")


# ---------------------------------------------------------------- t4/t5: lean picks highest profit


def t4_lean_picks_highest_profit():
    """Constructed case: [S57, CHAMP22, S103] as lean candidates
    against base CHAMP22, fresh market. The tournament's reported
    profits/avg_costs must match an independent shadow-market
    simulation exactly, the measured-best must be the argmax by
    the lean rank key, and with stub predictions aligned to the
    profit order the winner is the profit-best (accuracy 1.0)."""
    probes = _probes()
    cands = [S57, CHAMP22, S103]
    bounties = _lean_bounties(cands, CHAMP22, probes)
    assert bounties == [1.5, 1.0, 1.0], f"t4: bounties {bounties}"
    exp_profits, exp_costs = _shadow_profits(cands, bounties)
    exp_best = max(range(3),
                   key=lambda i: calc_lean_rank_key(
                       exp_profits[i],
                       evaluate_calc_candidate(cands[i], CHAMP22,
                                               probes)["size"],
                       len(cands[i]), i))
    # Stub predictions aligned to the profit order (highest first).
    order = sorted(range(3), key=lambda i: -exp_profits[i])
    pred_lean = [0.0, 0.0, 0.0]
    for rank, i in enumerate(order):
        pred_lean[i] = float(3 - rank)
    t = CalcMarketplaceABCTournament(
        CalcStubPredictor([0.0, 0.0, 0.0], pred_lean),
        market=CalcMarketplace())
    res = t.run(CHAMP22, cands, "lean", probes, label="t4")
    check("t4_lean_picks_highest_profit",
          res["profits"] == exp_profits
          and res["avg_costs"] == exp_costs
          and res["measured_best_idx"] == exp_best
          and res["winner_idx"] == exp_best
          and res["accuracy"] == 1.0
          and res["eligible"] == [0, 1, 2],
          f"profits={res['profits']} expected={exp_profits} "
          f"measured_best={res['measured_best_idx']} "
          f"winner={res['winner_idx']} acc={res['accuracy']}")


def t5_measured_best_ignores_net_pick():
    """Same constructed case, stub predictions deliberately
    MISALIGNED with the profit order: the winner follows the net
    (accuracy 0.0) but the measured-best is STILL the highest-profit
    candidate — profit decides measured-best, not the net's pick."""
    probes = _probes()
    cands = [S57, CHAMP22, S103]
    bounties = _lean_bounties(cands, CHAMP22, probes)
    exp_profits, _ = _shadow_profits(cands, bounties)
    exp_best = max(range(3),
                   key=lambda i: calc_lean_rank_key(
                       exp_profits[i],
                       evaluate_calc_candidate(cands[i], CHAMP22,
                                               probes)["size"],
                       len(cands[i]), i))
    # Rank candidate 1 (CHAMP22) highest by prediction, although
    # it is not the profit-best.
    t = CalcMarketplaceABCTournament(
        CalcStubPredictor([0.0, 0.0, 0.0], [1.0, 3.0, 2.0]),
        market=CalcMarketplace())
    res = t.run(CHAMP22, cands, "lean", probes, label="t5")
    check("t5_measured_best_ignores_net_pick",
          res["measured_best_idx"] == exp_best
          and res["winner_idx"] == 1 and res["winner_idx"] != exp_best
          and res["accuracy"] == 0.0,
          f"measured_best={res['measured_best_idx']} expected={exp_best} "
          f"winner={res['winner_idx']} acc={res['accuracy']}")


# ---------------------------------------------------------------- t6: tie-break


def t6_lean_tiebreak():
    """The rank key itself: equal profit -> smaller size wins;
    equal profit and size -> fewer moves wins; a higher profit
    beats a smaller size."""
    k_small = calc_lean_rank_key(0.5, 57, 12, 0)
    k_big = calc_lean_rank_key(0.5, 58, 12, 1)
    k_many = calc_lean_rank_key(0.5, 57, 13, 2)
    k_rich = calc_lean_rank_key(0.6, 103, 13, 3)
    check("t6_lean_tiebreak",
          k_small > k_big and k_small > k_many and k_rich > k_small,
          "smaller-size and fewer-moves tie-breaks hold; "
          "higher profit beats smaller size")


# ---------------------------------------------------------------- t7/t8: what moves the market


def t7_feature_reads_never_move_market():
    """Reading prices for features is pure reads: usage counts are
    identical before and after calc_price_features / price /
    avg_cost / snapshot, even after heavy pre-seeding."""
    m = CalcMarketplace()
    for _ in range(4):
        m.record(("MACRO14", "DERIV_EXPAND"))
    m.record(("MACRO3",))
    before = dict(m.usage)
    feats = [calc_price_features(s, m) for s in
             (CHAMP22, S57, ("MACRO14",), ("DERIV_LIFT", "MACRO13"))]
    _ = [m.price(x) for x in CALC_MOVES]
    _ = [m.avg_cost(s) for s in (CHAMP22, S57)]
    _ = m.snapshot()
    check("t7_feature_reads_never_move_market",
          m.usage == before and feats[0][0] == m.avg_cost(CHAMP22)
          and feats[2][0] == m.avg_cost(("MACRO14",)),
          f"usage before={before} after={dict(m.usage)} "
          f"avg_cost_feat={feats[0][0]}")


def t7b_feature_values():
    """The six feature values themselves: avg_cost / max / min from
    the live prices, log1p usages, n_banked from the bank."""
    m = CalcMarketplace()
    for _ in range(4):
        m.record(("MACRO14",))
    m.record(("MACRO3",))
    feats = calc_price_features(("MACRO14", "MACRO3"), m)
    import math as _math
    check("t7b_feature_values",
          feats[0] == 1.5 and feats[1] == 1.8 and feats[2] == 1.2
          and abs(feats[3] - _math.log1p(2.5)) < 1e-12
          and abs(feats[4] - _math.log1p(4)) < 1e-12
          and feats[5] == 0.0
          and calc_price_features((), m) == [0.0] * 6,
          f"features={feats}")


def t8_tournament_evaluation_moves_market():
    """Lean evaluation DOES move the market (each candidate's items
    recorded once, in order); micro (fat) evaluation does NOT —
    usage is identical before and after a fat run on the same
    shared market."""
    probes = _probes()
    cands = [S57, CHAMP22, S103]
    market = CalcMarketplace()
    t = CalcMarketplaceABCTournament(
        CalcStubPredictor([3.0, 2.0, 1.0], [3.0, 2.0, 1.0]),
        market=market)
    res = t.run(CHAMP22, cands, "lean", probes, label="t8-lean")
    expected = {}
    for c in cands:
        for item in c:
            expected[item] = expected.get(item, 0) + 1
    lean_ok = dict(market.usage) == expected
    before_micro = dict(market.usage)
    t.run(CHAMP22, cands, "fat", probes, label="t8-fat")
    check("t8_tournament_evaluation_moves_market",
          lean_ok and dict(market.usage) == before_micro
          and res["eligible"] == [0, 1, 2],
          f"usage after lean={dict(market.usage)} "
          f"expected={expected} unchanged by fat="
          f"{dict(market.usage) == before_micro}")


# ---------------------------------------------------------------- t9: gate


def t9_gate_not_weakened():
    """Engine E's old base leaves Derivs unresolved (CALC4/5/7):
    it is ineligible in the marketplace lean tournament, and the
    reused gate says so directly. The winner comes from the
    genuine gate-passers only."""
    probes = _probes()
    ok, why = calc_gate(E_BASE, probes)
    t = CalcMarketplaceABCTournament(
        CalcStubPredictor([0.0, 0.0, 0.0], [3.0, 2.0, 1.0]),
        market=CalcMarketplace())
    res = t.run(CHAMP22, [E_BASE, CHAMP22, S57], "lean", probes,
                label="t9")
    check("t9_gate_not_weakened",
          ok is False and why.startswith("deriv_unresolved")
          and res["eligible"] == [1, 2] and res["winner_idx"] in (1, 2),
          f"gate={ok} why={why} eligible={res['eligible']} "
          f"winner={res['winner_idx']}")


# ---------------------------------------------------------------- t10: cycle smoke


def t10_marketplace_cycle_smoke():
    """One marketplace cycle round runs end to end: lean champion
    gate-passes, carries a profit/avg_cost, and the market moved."""
    probes = _probes()
    market = CalcMarketplace()
    records = run_calc_marketplace_cycle(
        CHAMP22, CalcPredictor(), random.Random(11), rounds=1,
        label="t10", probes=probes, market=market)
    rec = records[0]
    check("t10_marketplace_cycle_smoke",
          len(records) == 1 and rec["lean_eval"]["gate_pass"]
          and rec["lean_profit"] is not None
          and rec["lean_avg_cost"] is not None
          and len(market.usage) > 0
          and rec["macro"]["accuracy"] in (0.0, 1.0),
          f"lean_gate={rec['lean_eval']['gate_pass']} "
          f"lean_profit={rec['lean_profit']} "
          f"lean_avg_cost={rec['lean_avg_cost']} "
          f"market_items={len(market.usage)}")


def main():
    t1_market_constants()
    t2_prices_rise_0_2_per_use()
    t3_profit_is_bounty_minus_avg_cost()
    t4_lean_picks_highest_profit()
    t5_measured_best_ignores_net_pick()
    t6_lean_tiebreak()
    t7_feature_reads_never_move_market()
    t7b_feature_values()
    t8_tournament_evaluation_moves_market()
    t9_gate_not_weakened()
    t10_marketplace_cycle_smoke()
    print(f"\n{len(PASSES)} passed, {len(FAILURES)} failed: {FAILURES}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
