#!/usr/bin/env python3
"""test_phys_marketplace: tests for the physics marketplace
(phys_marketplace.py) and its lean-tournament rewiring
(phys_abc_marketplace.py). Run: PYTHONHASHSEED=0
python3 test_phys_marketplace.py. Prints PASS/FAIL per test and a
summary. Exit code 0 iff all pass.

What is proved here:
  - the physics market mirrors math's marketplace (same base price,
    same 0.2 step, same profit/total formulas);
  - profit = bounty - avg_cost; prices rise 0.2 per use;
  - reading prices/features NEVER moves the market (record=False
    path) while lean-tournament evaluation DOES move it (and micro
    evaluation does not);
  - the lean tournament's measured-best is the highest-profit
    eligible candidate (ties: smaller size, then fewer moves), the
    winner still follows the net's prediction, and the strict
    all-7 gate is unchanged (a gate-failer never wins, even when
    the predictor ranks it first).
"""
import os
import random
import sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from marketplace import BASE_PRICE as MATH_BASE, PRICE_STEP as MATH_STEP
from marketplace import Marketplace as MathMarketplace
from moves import MACROS
from phys_abc_marketplace import (PhysMarketplaceABCTournament,
                                  run_phys_marketplace_cycle)
from phys_abc_tournament import (ENGINE_P_SEED_BASE, PhysABCTournament,
                                 PhysStubPredictor, phys_base_for_seed,
                                 phys_gate, phys_macro_candidates)
from phys_marketplace import (BASE_PRICE, PRICE_STEP, PhysMarketplace,
                              phys_price_features)
from run_engine_p import build_phys7

FAILURES = []
N_CHECKS = [0]


def check(name, cond, detail=""):
    N_CHECKS[0] += 1
    if cond:
        print(f"PASS {name}" + (f": {detail}" if detail else ""))
    else:
        print(f"FAIL {name}" + (f": {detail}" if detail else ""))
        FAILURES.append(name)


PROBES, EXPECTED = build_phys7()
# Engine P's gate-passing champion for seed 11, derived once and
# shared by the unit tests (deriving it re-runs Engine P's loop).
CHAMP11 = phys_base_for_seed(11, PROBES, EXPECTED)


# ---------------------------------------------------------------- t1: mirror math


def t1_mirrors_math_marketplace():
    """Same base price, same step, same formulas as math's
    Marketplace on identical usage histories."""
    check("t1_constants_match_math",
          BASE_PRICE == MATH_BASE == 1.0 and PRICE_STEP == MATH_STEP == 0.2,
          f"phys base={BASE_PRICE} step={PRICE_STEP} "
          f"math base={MATH_BASE} step={MATH_STEP}")
    m_math = MathMarketplace()
    m_phys = PhysMarketplace()
    seqs = [("COLLECT", "FACTOR"), ("MACRO6", "COLLECT", "COLLECT"),
            ("DERIV_EXPAND",)]
    for s in seqs:
        m_math.record(s)
        m_phys.record(s)
        m_math.record(s)
        m_phys.record(s)
    agree = all(
        abs(m_math.price(it) - m_phys.price(it)) < 1e-12
        and abs(m_math.avg_cost(s) - m_phys.avg_cost(s)) < 1e-12
        and abs(m_math.profit(b, s) - m_phys.profit(b, s)) < 1e-12
        and abs(m_math.total(b, s) - m_phys.total(b, s)) < 1e-12
        for s in seqs for b in (0.0, 1.0, 1.5) for it in s)
    check("t1_formulas_agree_with_math", agree,
          "price/avg_cost/profit/total identical on shared histories")


# ---------------------------------------------------------------- t2: profit formula


def t2_profit_is_bounty_minus_avg_cost():
    """profit = bounty - avg_cost; total = bounty + avg_cost; an
    untouched move costs the base price."""
    m = PhysMarketplace()
    seq = ("COLLECT", "FACTOR")
    m.record(seq)
    m.record(seq)
    check("t2_price_after_two_uses",
          abs(m.price("COLLECT") - 1.4) < 1e-12
          and abs(m.price("FACTOR") - 1.4) < 1e-12,
          f"COLLECT={m.price('COLLECT')} FACTOR={m.price('FACTOR')}")
    check("t2_untouched_move_is_base",
          abs(m.price("EXPAND_POW") - 1.0) < 1e-12,
          f"EXPAND_POW={m.price('EXPAND_POW')}")
    check("t2_profit_formula",
          abs(m.profit(2.0, seq) - 0.6) < 1e-12
          and abs(m.avg_cost(seq) - 1.4) < 1e-12,
          f"avg_cost={m.avg_cost(seq)} profit(2.0)={m.profit(2.0, seq)}")
    check("t2_total_formula",
          abs(m.total(2.0, seq) - 3.4) < 1e-12,
          f"total(2.0)={m.total(2.0, seq)}")


# ---------------------------------------------------------------- t3: prices rise


def t3_prices_rise_step_per_use():
    """Each use adds exactly PRICE_STEP (0.2): 3 uses -> 1.6."""
    m = PhysMarketplace()
    for _ in range(3):
        m.record(("COLLECT",))
    check("t3_price_rises_0.2_per_use",
          abs(m.price("COLLECT") - 1.6) < 1e-12,
          f"COLLECT after 3 uses={m.price('COLLECT')}")


# ---------------------------------------------------------------- t4: reads never move


def t4_price_feature_reads_never_move_market():
    """phys_price_features (the record=False path) is pure reads:
    usage and the price snapshot are identical before/after, and
    the returned features match the market's own reads."""
    import math as _math
    m = PhysMarketplace()
    m.record(("COLLECT", "FACTOR", "MACRO6"))
    m.record(("COLLECT",))
    usage_before = dict(m.usage)
    snap_before = m.snapshot()
    f1 = phys_price_features(("COLLECT", "FACTOR"), m)
    f2 = phys_price_features(("MACRO6", "COLLECT", "COLLECT"), m, bank=None)
    check("t4_feature_reads_leave_usage_untouched",
          dict(m.usage) == usage_before,
          f"usage before={usage_before} after={dict(m.usage)}")
    check("t4_feature_reads_leave_prices_untouched",
          m.snapshot() == snap_before,
          f"snap before={snap_before} after={m.snapshot()}")
    expect = [m.avg_cost(("COLLECT", "FACTOR")),
              max(m.price("COLLECT"), m.price("FACTOR")),
              min(m.price("COLLECT"), m.price("FACTOR")),
              _math.log1p((m.usage["COLLECT"] + m.usage["FACTOR"]) / 2),
              _math.log1p(max(m.usage["COLLECT"], m.usage["FACTOR"])),
              0.0]
    check("t4_feature_values_match_market_reads",
          all(abs(a - b) < 1e-12 for a, b in zip(f1, expect)),
          f"features={f1} expected={expect}")


# ---------------------------------------------------------------- t5/t6: who moves the market


def _lean_cands():
    """Drop-one macro candidates of the seed-11 champion."""
    return phys_macro_candidates(CHAMP11, k=3)


def t5_micro_never_moves_market():
    """The fat (micro) tournament does not touch the market, even
    when run through the marketplace tournament class."""
    m = PhysMarketplace()
    cands = _lean_cands()
    t = PhysMarketplaceABCTournament(
        PhysStubPredictor([3.0, 2.0, 1.0]), PROBES, EXPECTED, market=m)
    t.run(CHAMP11, cands, "fat", label="t5")
    check("t5_micro_leaves_market_untouched", dict(m.usage) == {},
          f"usage after micro={dict(m.usage)}")


def t6_lean_evaluation_moves_market_once_per_candidate():
    """The lean tournament records each macro candidate exactly
    once (usage == the item counts across the 3 candidates) and
    attaches avg_cost/profit with profit == bounty - avg_cost."""
    m = PhysMarketplace()
    cands = _lean_cands()
    t = PhysMarketplaceABCTournament(
        PhysStubPredictor([1.0, 2.0, 3.0], pred_lean=[1.0, 2.0, 3.0]),
        PROBES, EXPECTED, market=m)
    res = t.run(CHAMP11, cands, "lean", label="t6")
    expect_usage = Counter(it for c in cands for it in c)
    check("t6_lean_records_each_candidate_once",
          dict(m.usage) == dict(expect_usage),
          f"usage={dict(m.usage)} expected={dict(expect_usage)}")
    check("t6_lean_attaches_avg_cost_and_profit",
          all(e.get("avg_cost") is not None and e.get("profit") is not None
              for e in res["evals"]),
          f"avg_costs={res['avg_costs']} profits={res['profits']}")
    check("t6_profit_is_bounty_minus_avg_cost",
          all(abs(e["profit"] - (e["bounty"] - e["avg_cost"])) < 1e-12
              for e in res["evals"]),
          f"profits={res['profits']} bounties="
          f"{[e['bounty'] for e in res['evals']]} "
          f"avg_costs={res['avg_costs']}")


# ---------------------------------------------------------------- t7: profit ranking


def _preloaded_market():
    """COLLECT recorded 10x (price 3.0): the drop-one variant that
    drops COLLECT is cheaper than the variants that keep it, so
    same-bounty candidates get distinct profits via avg_cost."""
    m = PhysMarketplace()
    for _ in range(10):
        m.record(("COLLECT",))
    return m


def t7_lean_measured_best_is_highest_profit():
    """Constructed case: with COLLECT inflated, the eligible
    candidates have distinct profits. The measured-best is the
    highest-profit eligible candidate (ties: smaller size, then
    fewer moves). When the stub predictor ranks that candidate
    first, the winner IS it (accuracy 1.0); when the stub ranks
    another eligible candidate first, the winner follows the
    prediction (accuracy 0.0) while the measured-best stays the
    profit-best — proving profit decides measured-best, prediction
    decides the winner."""
    cands = _lean_cands()
    m = _preloaded_market()
    t = PhysMarketplaceABCTournament(
        PhysStubPredictor([1.0, 1.0, 1.0], pred_lean=[1.0, 1.0, 1.0]),
        PROBES, EXPECTED, market=m)
    # First pass with neutral predictions to read the profits.
    probe = t.run(CHAMP11, cands, "lean", label="t7-probe")
    elig = probe["eligible"]
    profits = {i: probe["evals"][i]["profit"] for i in elig}
    assert len(elig) >= 2, f"t7: too few eligible: {elig}"
    assert len(set(profits.values())) >= 2, \
        f"t7: construction failed, profits not distinct: {profits}"
    best = max(elig, key=lambda i: (probe["evals"][i]["profit"],
                                    -probe["evals"][i]["size"],
                                    -len(probe["evals"][i]["seq"]), -i))
    check("t7_measured_best_is_highest_profit",
          probe["measured_best_idx"] == best,
          f"profits={profits} measured_best={probe['measured_best_idx']} "
          f"expected={best}")
    # Second run, fresh identically-preloaded market, stub ranks the
    # profit-best first: winner is the profit-best, accuracy 1.0.
    m2 = _preloaded_market()
    pred_lean = [1.0, 1.0, 1.0]
    pred_lean[best] = 3.0
    t2 = PhysMarketplaceABCTournament(
        PhysStubPredictor([1.0, 1.0, 1.0], pred_lean=pred_lean),
        PROBES, EXPECTED, market=m2)
    res = t2.run(CHAMP11, cands, "lean", label="t7-agree")
    check("t7_winner_is_profit_best_when_predictor_agrees",
          res["winner_idx"] == best and res["accuracy"] == 1.0
          and res["measured_best_idx"] == best,
          f"winner={res['winner_idx']} best={best} acc={res['accuracy']} "
          f"profits={res['profits']}")
    # Third run, fresh identically-preloaded market, stub ranks a
    # DIFFERENT eligible candidate first: winner follows prediction,
    # accuracy 0.0, measured-best unchanged.
    other = next(i for i in elig if i != best)
    m3 = _preloaded_market()
    pred_lean3 = [1.0, 1.0, 1.0]
    pred_lean3[other] = 3.0
    t3 = PhysMarketplaceABCTournament(
        PhysStubPredictor([1.0, 1.0, 1.0], pred_lean=pred_lean3),
        PROBES, EXPECTED, market=m3)
    res3 = t3.run(CHAMP11, cands, "lean", label="t7-disagree")
    check("t7_winner_follows_prediction_not_profit",
          res3["winner_idx"] == other and res3["accuracy"] == 0.0
          and res3["measured_best_idx"] == best,
          f"winner={res3['winner_idx']} predicted_top={other} "
          f"acc={res3['accuracy']} measured_best={res3['measured_best_idx']}")


# ---------------------------------------------------------------- t8: gate unchanged


def t8_gate_unchanged_by_marketplace():
    """A gate-failing candidate never wins, even when the predictor
    ranks it first and even though the market prices it. The raw
    Engine P seed base fails the gate (deriv unresolved); it is the
    constructed failer."""
    assert not phys_gate(ENGINE_P_SEED_BASE, PROBES, EXPECTED)[0], \
        "t8: seed base unexpectedly passes the gate"
    cands = [ENGINE_P_SEED_BASE, CHAMP11, CHAMP11 + ("COLLECT",)]
    m = PhysMarketplace()
    t = PhysMarketplaceABCTournament(
        PhysStubPredictor([1.0, 1.0, 1.0], pred_lean=[3.0, 1.0, 2.0]),
        PROBES, EXPECTED, market=m)
    res = t.run(CHAMP11, cands, "lean", label="t8")
    check("t8_gate_failer_never_eligible",
          0 not in res["eligible"],
          f"eligible={res['eligible']}")
    check("t8_gate_failer_never_wins_despite_top_prediction",
          res["winner_idx"] is not None and res["winner_idx"] != 0
          and res["evals"][res["winner_idx"]]["gate_pass"],
          f"winner={res['winner_idx']} pred_lean={res['pred_lean']} "
          f"failer_profit={res['evals'][0]['profit']}")


# ---------------------------------------------------------------- t9: full cycle


def t9_marketplace_cycle():
    """4 rounds, seeds 11 and 22, through the marketplace cycle:
    lean champion passes the gate every round; every macro eval
    carries a profit; the market moved; the bank snapshot is
    recorded and no PHYS* names leak into the global MACROS."""
    from phys_abc_tournament import PhysPredictor
    for seed, base in ((11, CHAMP11),
                       (22, phys_base_for_seed(22, PROBES, EXPECTED))):
        rng = random.Random(seed)
        market = PhysMarketplace()
        recs = run_phys_marketplace_cycle(
            base, PhysPredictor(PROBES, EXPECTED), PROBES, EXPECTED,
            rng=rng, rounds=4, label=f"t9-s{seed}", bank=None,
            seed=seed, market=market)
        lean_ok = all(r["lean_eval"]["gate_pass"] for r in recs)
        check(f"t9_cycle_seed{seed}_lean_gate",
              lean_ok and len(recs) == 4,
              f"lean_gate={[r['lean_eval']['gate_pass'] for r in recs]}")
        profits_ok = all(
            e.get("profit") is not None
            for r in recs for e in r["macro"]["evals"])
        check(f"t9_cycle_seed{seed}_profits_recorded",
              profits_ok,
              f"macro profits="
              f"{[r['macro']['profits'] for r in recs]}")
        fats = [r["fat_vector"] for r in recs]
        leans = [r["lean_vector"] for r in recs]
        print(f"  seed {seed}: fat (N,L,D)={fats} lean (N,L,D)={leans} "
              f"lean_profits={[r['lean_profit'] for r in recs]}")
    check("t9_market_moved_during_cycle", len(market.usage) > 0,
          f"market items={len(market.usage)}")
    leaked = [n for n in MACROS if n.startswith("PHYS")]
    check("t9_bank_uninstalled_no_leak", leaked == [],
          f"leaked PHYS names in MACROS: {leaked}")


def main():
    t1_mirrors_math_marketplace()
    t2_profit_is_bounty_minus_avg_cost()
    t3_prices_rise_step_per_use()
    t4_price_feature_reads_never_move_market()
    t5_micro_never_moves_market()
    t6_lean_evaluation_moves_market_once_per_candidate()
    t7_lean_measured_best_is_highest_profit()
    t8_gate_unchanged_by_marketplace()
    t9_marketplace_cycle()
    total = N_CHECKS[0]
    print(f"TEST_PHYS_MARKETPLACE {total - len(FAILURES)}/{total} passed")
    if FAILURES:
        print(f"FAILURES: {FAILURES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
