#!/usr/bin/env python3
"""test_code_marketplace: independent tests for the CODE marketplace
(code_marketplace.py) and its rewiring of the code ABC tournament
(code_abc_marketplace.py). Run: PYTHONHASHSEED=0 python3
test_code_marketplace.py. Prints PASS/FAIL per test and a summary.
Exit code 0 iff all pass.

WHAT MOVES THE MARKET vs WHAT DOES NOT (proved here):
- MOVES IT: lean-tournament evaluation — each evaluated lean
  candidate's producing move is recorded (t4, t7).
- DOES NOT MOVE IT: price/usage feature reads (t5); the fat
  (micro) tournament (t6); price()/avg_cost()/profit() reads (t1).
"""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from code_abc_marketplace import (
    CodeMarketplaceABCTournament, lean_rank_key,
    run_code_fat_lean_marketplace_cycle)
from code_abc_tournament import (
    CodeABCTournament, CodePredictor, CodeStubPredictor,
    code_macro_candidates)
from code_bloat import generate_challenge
from code_complexity import complexity_vector, dominates
from code_marketplace import (
    BANKABLE_MOVE_NAMES, BASE_PRICE, CODE_MOVE_NAMES,
    N_PRICE_FEATURES, PRICE_FEATURE_NAMES, PRICE_STEP,
    CodeMarketplace, move_sequence_for, price_usage_features)
from code_simplify_bank import SimplifyBank
from code_simplify_moves import ALL_MOVE_NAMES
import marketplace as math_marketplace

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}" + (f": {detail}" if detail else ""))
    else:
        print(f"FAIL {name}" + (f": {detail}" if detail else ""))
        FAILURES.append(name)


# ---------------------------------------------------------------- t1: profit formula


def t1_profit_is_bounty_minus_avg_cost():
    """profit = bounty - avg_cost, on a fresh market (price 1.0) and
    after one recording (record-then-price: the candidate pays for
    its own use, price 1.2). Pure reads do not move the market."""
    m = CodeMarketplace()
    seq = ["REMOVE_UNUSED"]
    check("t1_profit_fresh", m.profit(1.5, seq) == 0.5,
          f"profit(1.5, {seq})={m.profit(1.5, seq)} (avg_cost 1.0)")
    check("t1_reads_do_not_move_market", m.usage == {},
          f"usage after reads={m.usage}")
    m.record(seq)
    check("t1_profit_after_record", abs(m.profit(1.5, seq) - 0.3) < 1e-9,
          f"profit(1.5, {seq})={m.profit(1.5, seq)} after 1 use "
          f"(avg_cost {m.avg_cost(seq)})")
    check("t1_total_parity", m.total(1.5, seq) == 1.5 + m.avg_cost(seq),
          f"total={m.total(1.5, seq)}")


# ---------------------------------------------------------------- t2: prices rise 0.2/use


def t2_prices_rise_step_per_use():
    """Each use adds PRICE_STEP 0.2; moves are priced independently."""
    m = CodeMarketplace()
    for _ in range(3):
        m.record(["REMOVE_UNUSED"])
    check("t2_price_after_3_uses", m.price("REMOVE_UNUSED") == 1.6,
          f"price={m.price('REMOVE_UNUSED')} (1.0 + 3*0.2)")
    check("t2_other_move_untouched", m.price("DEDUP_LET") == 1.0,
          f"price DEDUP_LET={m.price('DEDUP_LET')}")
    m.record(["REMOVE_UNUSED", "DEDUP_LET"])
    check("t2_avg_cost_mix",
          abs(m.avg_cost(["REMOVE_UNUSED", "DEDUP_LET"]) - 1.5) < 1e-9,
          f"avg_cost={m.avg_cost(['REMOVE_UNUSED', 'DEDUP_LET'])} "
          f"(prices 1.8, 1.2)")


# ---------------------------------------------------------------- t3: constants + vocabulary mirror math


def t3_mirrors_math_marketplace():
    """Same BASE_PRICE / PRICE_STEP as marketplace.py (math), and the
    code vocabulary is ALL_MOVE_NAMES imported, not redefined:
    8 distinct names — the 5 Coding D moves (BRANCH_FOLD counted
    once: it is both a D move and a G move) + the 4 G moves."""
    check("t3_base_matches_math", BASE_PRICE == math_marketplace.BASE_PRICE,
          f"code base={BASE_PRICE} math base={math_marketplace.BASE_PRICE}")
    check("t3_step_matches_math", PRICE_STEP == math_marketplace.PRICE_STEP,
          f"code step={PRICE_STEP} math step={math_marketplace.PRICE_STEP}")
    check("t3_vocab_is_all_move_names",
          CODE_MOVE_NAMES == tuple(ALL_MOVE_NAMES),
          f"vocab={CODE_MOVE_NAMES}")
    check("t3_vocab_size_8", len(CODE_MOVE_NAMES) == 8
          and len(set(CODE_MOVE_NAMES)) == 8,
          f"n={len(CODE_MOVE_NAMES)}")
    for name in ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                 "IDENTITY_REDUCE", "BRANCH_FOLD",
                 "INLINE_LET", "EXTRACT_CSE", "BRANCH_HOIST"):
        assert name in CODE_MOVE_NAMES, f"missing {name}"
    check("t3_vocab_covers_brief", True,
          "5 D moves + 4 G moves, BRANCH_FOLD once")
    check("t3_bankable_five",
          BANKABLE_MOVE_NAMES == ("REMOVE_UNUSED", "DEDUP_LET",
                                  "CONSTANT_FOLD", "IDENTITY_REDUCE",
                                  "BRANCH_FOLD"),
          f"bankable={BANKABLE_MOVE_NAMES}")


# ---------------------------------------------------------------- t4: lean picks highest profit (constructed)


def t4_lean_picks_highest_profit():
    """Constructed case: bloated C1 (seed 11) macro candidates, stub
    predictor ranking candidate 0 highest on pred_lean, but the
    market pre-seeded so candidate 0's move (INLINE_LET, used by
    candidates 0 AND 1) costs ~3.0 while candidate 2's move
    (CONSTANT_FOLD) is fresh at 1.0. All three dominate the base
    (bounty 1.5 each), so profit decides: candidate 2 must win —
    proving selection follows profit, not prediction. Accuracy is
    then 0.0 (profit winner != Pareto measured-best 0), while
    predictor_accuracy stays 1.0 (the stub's pick IS the measured
    best) — the two selectors are visible side by side."""
    bloated, _ = generate_challenge("C1", "mixed", 11)
    cands = code_macro_candidates(bloated, k=3)
    moves = [move_sequence_for(bloated, c) for c in cands]
    assert len(cands) == 3, f"t4: {len(cands)} candidates"
    assert moves[0] == ["INLINE_LET"] and moves[1] == ["INLINE_LET"] \
        and moves[2] == ["CONSTANT_FOLD"], f"t4: moves={moves}"
    vecs = [complexity_vector(c) for c in cands]
    assert all(dominates(v, complexity_vector(bloated)) for v in vecs), \
        f"t4: not all dominate: {vecs}"
    market = CodeMarketplace()
    for _ in range(10):
        market.record(["INLINE_LET"])  # price 3.0 before the run
    t = CodeMarketplaceABCTournament(
        CodeStubPredictor([1.0, 2.0, 3.0], pred_lean=[3.0, 2.0, 1.0]),
        market=market)
    res = t.run(bloated, cands, "lean", label="t4")
    # Record-then-price in candidate order: INLINE_LET 3.2 then 3.4,
    # CONSTANT_FOLD 1.2. Profits: -1.7, -1.9, +0.3.
    check("t4_profits_as_expected",
          all(abs(a - b) < 1e-9 for a, b in zip(
              res["profits"], [1.5 - 3.2, 1.5 - 3.4, 1.5 - 1.2])),
          f"profits={res['profits']}")
    check("t4_winner_is_highest_profit", res["winner_idx"] == 2,
          f"winner={res['winner_idx']} (CONSTANT_FOLD, profit 0.3) "
          f"pred pick was 0")
    check("t4_accuracy_is_profit_vs_pareto",
          res["accuracy"] == 0.0 and res["measured_best_idx"] == 0,
          f"accuracy={res['accuracy']} measured_best="
          f"{res['measured_best_idx']}")
    check("t4_predictor_accuracy_kept",
          res["predictor_accuracy"] == 1.0
          and res["predictor_winner_idx"] == 0,
          f"predictor_accuracy={res['predictor_accuracy']}")
    check("t4_evaluation_moved_market",
          market.usage == {"INLINE_LET": 12, "CONSTANT_FOLD": 1},
          f"usage={market.usage} (10 pre-seed + 2 + 1)")


# ---------------------------------------------------------------- t5: reads never move the market


def t5_feature_reads_never_move_market():
    """price_usage_features / features_for_candidate are pure reads:
    usage and prices identical before and after. Six features, in
    the cross_domain_pricefeat order, with n_banked from the live
    bank."""
    m = CodeMarketplace()
    m.record(["REMOVE_UNUSED", "REMOVE_UNUSED", "DEDUP_LET"])
    bank = SimplifyBank()
    bank.entries["REMOVE_UNUSED"]["banked"] = True
    before_usage = dict(m.usage)
    before_snapshot = m.snapshot()
    feats = price_usage_features(["REMOVE_UNUSED", "DEDUP_LET"], m,
                                 bank=bank)
    check("t5_six_features", len(feats) == N_PRICE_FEATURES == 6
          and PRICE_FEATURE_NAMES[0] == "avg_cost",
          f"feats={feats}")
    check("t5_avg_cost", abs(feats[0] - 1.3) < 1e-9,
          f"avg_cost={feats[0]} (prices 1.4, 1.2)")
    check("t5_max_min", feats[1] == 1.4 and feats[2] == 1.2,
          f"max={feats[1]} min={feats[2]}")
    check("t5_log_usages",
          abs(feats[3] - math.log1p(1.5)) < 1e-9
          and abs(feats[4] - math.log1p(2)) < 1e-9,
          f"log_mean={feats[3]} log_max={feats[4]}")
    check("t5_n_banked", feats[5] == 1.0,
          f"n_banked={feats[5]} (REMOVE_UNUSED banked, DEDUP_LET not)")
    check("t5_reads_do_not_move_market",
          m.usage == before_usage and m.snapshot() == before_snapshot,
          f"usage before={before_usage} after={m.usage}")
    check("t5_empty_seq_zeros",
          price_usage_features([], m) == [0.0] * 6,
          "empty seq -> all zeros, no division by zero")


# ---------------------------------------------------------------- t6: fat does not move the market; tie-break key


def t6_fat_does_not_move_market_and_tiebreak():
    """The fat (micro) tournament leaves the market untouched, and
    the lean tie-break is smaller size, then fewer moves."""
    bloated, _ = generate_challenge("C1", "mixed", 11)
    from code_abc_tournament import code_micro_candidates_guarded
    rng = random.Random(11)
    micros, _ = code_micro_candidates_guarded(bloated, rng, k=3)
    market = CodeMarketplace()
    t = CodeMarketplaceABCTournament(CodeStubPredictor([1.0, 2.0, 3.0]),
                                     market=market)
    res = t.run(bloated, micros, "fat", label="t6")
    check("t6_fat_leaves_market_untouched", market.usage == {},
          f"usage after fat={market.usage} winner={res['winner_idx']}")
    # Tie-break key: same profit -> smaller size wins; same size ->
    # fewer moves wins; higher profit beats both.
    check("t6_tiebreak_smaller_size",
          lean_rank_key(0.3, 7, 1) < lean_rank_key(0.3, 9, 1),
          "profit tie, N=7 beats N=9")
    check("t6_tiebreak_fewer_moves",
          lean_rank_key(0.3, 7, 1) < lean_rank_key(0.3, 7, 2),
          "profit+size tie, 1 move beats 2")
    check("t6_profit_beats_tiebreak",
          lean_rank_key(0.5, 99, 9) < lean_rank_key(0.3, 1, 0),
          "higher profit wins regardless of size/moves")


# ---------------------------------------------------------------- t7: pad costs 0, full cycle smoke


def t7_pad_costs_zero_and_cycle_smoke():
    """The unchanged pad (empty move sequence) costs 0.0, so its
    profit is its full bounty 1.0 — pinned here, because whenever
    the pad is among the lean candidates it wins on profit (see
    code_marketplace.py). Then a 1-round marketplace cycle runs,
    the lean gate passes, and the market has moved (lean evaluation
    recorded moves)."""
    m = CodeMarketplace()
    check("t7_pad_avg_cost_zero", m.avg_cost([]) == 0.0,
          f"avg_cost([])={m.avg_cost([])}")
    check("t7_pad_profit_is_bounty", m.profit(1.0, []) == 1.0,
          f"profit(1.0, [])={m.profit(1.0, [])} vs real simplification "
          f"max 1.5-1.2=0.3 on first use")
    bloated, _ = generate_challenge("C1", "mixed", 11)
    rng = random.Random(11)
    market = CodeMarketplace()
    recs, _ = run_code_fat_lean_marketplace_cycle(
        bloated, CodePredictor(), rng,
        rounds=1, label="t7", bank=SimplifyBank(), family="mixed",
        program_id="mixed/C1/s11", market=market)
    rec = recs[0]
    check("t7_cycle_lean_gate", rec["lean_eval"]["gate_pass"],
          f"lean {rec['lean_vector']} gate={rec['lean_eval']['gate_pass']}")
    check("t7_cycle_lean_profit_recorded",
          rec["lean_profit"] is not None and rec["lean_move"] is not None,
          f"lean_profit={rec['lean_profit']} lean_move={rec['lean_move']}")
    check("t7_cycle_moved_market", len(market.usage) >= 1,
          f"usage={market.usage} snapshot={market.snapshot()}")
    check("t7_cycle_bank_snapshot_present",
          isinstance(rec["bank_snapshot"], dict)
          and "REMOVE_UNUSED" in rec["bank_snapshot"],
          f"banked={[k for k, v in rec['bank_snapshot'].items() if v['banked']]}")


def main():
    t1_profit_is_bounty_minus_avg_cost()
    t2_prices_rise_step_per_use()
    t3_mirrors_math_marketplace()
    t4_lean_picks_highest_profit()
    t5_feature_reads_never_move_market()
    t6_fat_does_not_move_market_and_tiebreak()
    t7_pad_costs_zero_and_cycle_smoke()
    total = 4 + 3 + 6 + 5 + 7 + 4 + 6  # t1..t7 checks = 35
    print(f"TEST_CODE_MARKETPLACE {total - len(FAILURES)}/{total} passed")
    if FAILURES:
        print(f"FAILURES: {FAILURES}")
        sys.exit(1)


if __name__ == "__main__":
    main()
