#!/usr/bin/env python3
"""test_cross_domain_4d_market: independent tests for the four-domain
cross-domain net with LIVE marketplaces on all four domains
(cross_domain_4d_market.py). Run: python3
test_cross_domain_4d_market.py. Prints PASS/FAIL per test and a
summary. Exit code 0 iff all pass.

The full-run check (t8) reads the artifact the runner produces
(cross_domain_4d_market_results.json) — run
run_cross_domain_4d_market.py first.
"""
import json
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np

from cross_domain_4d import DOMAINS_4D, DOMAIN_CODE
from cross_domain_4d_market import (MarketFourDomainPolicy,
                                    MarketFourDomainPredictor,
                                    extended_features_4d_market,
                                    market_price_features,
                                    run_cross_domain_4d_market_cycle)
from cross_domain_net import CrossDomainTournament, code_measured_best
from cross_domain_pricefeat import N_FEATURES, N_PRICE_FEATURES
from cross_domain_4d import calc_measured_best, phys_measured_best
from abc_tournament import STOCK_MACROS
from calc_abc_tournament import CHAMP22, evaluate_calc_candidate
from calc_marketplace import CalcMarketplace, calc_price_features
from code_abc_tournament import (code_macro_candidates,
                                 evaluate_code_candidate)
from code_bloat import generate_challenge
from code_marketplace import (CodeMarketplace, features_for_candidate,
                              move_sequence_for)
from code_simplify_moves import ALL_MOVE_NAMES, move_results
from expr import Add, Const, Let, Mul, Pow, Var
from marketplace import Marketplace
from phys_abc_tournament import (evaluate_phys_candidate,
                                 phys_base_for_seed,
                                 phys_macro_candidates)
from phys_marketplace import PhysMarketplace, phys_price_features
from run_cross_domain_4d import build_strips_4d
from run_design_b import build_probes
from run_engine_e import build_calc7
from run_engine_p import build_phys7

PASS = []
FAIL = []


def check(name, cond, info=""):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name + (f": {info}" if info else ""))


BASE_MATH = ("EXPAND_POW", "DISTRIBUTE", "COLLECT")
S57 = ("DERIV_EXPAND", "MACRO3", "SPLIT_COEFF", "MACRO10", "MACRO6",
       "MACRO2", "MACRO9", "EXPAND_POW", "MACRO14", "MACRO8",
       "MACRO6", "COLLECT")


def _markets_with_usage():
    """One live market per domain, each with real usage so prices
    have moved off base (avg_cost > 1.0 for a used move)."""
    m_math = Marketplace()
    for _ in range(5):
        m_math.record(("EXPAND_POW", "DISTRIBUTE"))
    m_math.record(("COLLECT",))
    for _ in range(10):
        m_math.record(("MACRO2",))
    m_code = CodeMarketplace()
    for _ in range(3):
        m_code.record(["REMOVE_UNUSED"])
    m_code.record(["DEDUP_LET"])
    m_calc = CalcMarketplace()
    for _ in range(4):
        m_calc.record(("DERIV_EXPAND", "MACRO3"))
    m_calc.record(("COLLECT",))
    m_phys = PhysMarketplace()
    for _ in range(4):
        m_phys.record(("MACRO6", "DERIV_EXPAND"))
    m_phys.record(("COLLECT",))
    return {"math": m_math, "code": m_code,
            "calculus": m_calc, "physics": m_phys}


def _code_pair():
    """A (parent, cand) code pair whose producing move is
    attributable (a real single-move simplification), so its price
    features are live. Searches the 8 moves for one with a result
    on the C1/mixed/s11 challenge."""
    parent, _ = generate_challenge("C1", "mixed", 11)
    for move in ALL_MOVE_NAMES:
        try:
            outs = move_results(parent, move)
        except Exception:
            continue
        if outs:
            return parent, outs[0], move
    raise RuntimeError("no attributable code move on the C1 challenge")


def _code_price_matches_usage(parent, cand, move):
    """The code feature price equals the market price of the found
    move: record it 3 times into a fresh market, avg_cost must be
    1.0 + 3*0.2 = 1.6."""
    m = CodeMarketplace()
    for _ in range(3):
        m.record([move])
    feats = market_price_features(cand, parent, "code", market=m)
    return abs(feats[0] - 1.6) < 1e-9 and abs(feats[1] - 1.6) < 1e-9


def t1_features_16_dim_all_domains_live():
    markets = _markets_with_usage()
    parent, cand, move = _code_pair()
    cands = {
        "math": (("EXPAND_POW", "DISTRIBUTE"), BASE_MATH),
        "code": (cand, parent),
        "calculus": (("DERIV_EXPAND", "MACRO3"), CHAMP22),
        "physics": (("MACRO6", "DERIV_EXPAND", "COLLECT"),
                    ("MACRO6", "DERIV_EXPAND", "COLLECT")),
    }
    lens = {}
    avg_costs = {}
    for domain in DOMAINS_4D:
        c, b = cands[domain]
        feats = extended_features_4d_market(c, b, domain,
                                            market=markets[domain],
                                            stock_macros=STOCK_MACROS)
        lens[domain] = len(feats)
        avg_costs[domain] = feats[10]
    check("t1_16_dim_all_four",
          all(v == N_FEATURES == 16 for v in lens.values()),
          f"lengths {lens} (N_FEATURES {N_FEATURES})")
    codes = [extended_features_4d_market(cands[d][0], cands[d][1], d,
                                         market=markets[d])[8]
             for d in DOMAINS_4D]
    check("t1_domain_codes_distinct",
          len(set(codes)) == 4 and codes == [DOMAIN_CODE[d] for d in DOMAINS_4D],
          f"domain codes {codes} (math 0.0, code 1.0, calculus 2.0, physics 3.0)")
    check("t1_price_live_all_four",
          all(v > 0.0 for v in avg_costs.values()),
          f"avg_cost by domain {avg_costs} (all > 0.0 — live reads, "
          f"not 0.0; code via {move})")
    check("t1_code_features_match_market",
          _code_price_matches_usage(parent, cand, move),
          f"code avg_cost equals 1.0 + 0.2*uses for the found move {move}")
    check("t1_calc_phys_usage_live",
          market_price_features(("DERIV_EXPAND", "MACRO3"), CHAMP22,
                                "calculus", market=markets["calculus"])[3] > 0.0
          and market_price_features(("MACRO6", "DERIV_EXPAND"), CHAMP22,
                                    "physics", market=markets["physics"])[3] > 0.0,
          "log_mean_usage > 0 for calculus and physics (usage is live)")


def t2_feature_reads_never_move_any_market():
    markets = _markets_with_usage()
    parent, cand, _ = _code_pair()
    before = {d: dict(m.usage) for d, m in markets.items()}
    avg_before = {d: m.avg_cost(("EXPAND_POW", "DISTRIBUTE", "COLLECT"))
                  for d, m in markets.items()}
    seqs = [CHAMP22, S57,
            ("DERIV_EXPAND", "EXPAND_POW", "COLLECT"),
            ("MACRO6", "MACRO8", "DERIV_EXPAND", "MACRO3", "COLLECT")]
    for seq in seqs:
        for domain in ("math", "calculus", "physics"):
            extended_features_4d_market(seq, CHAMP22, domain,
                                        market=markets[domain],
                                        stock_macros=STOCK_MACROS)
            pred = MarketFourDomainPredictor(
                MarketFourDomainPolicy(seed=0), domain,
                market=markets[domain])
            pred.predict(seq, CHAMP22,
                         base_context={"market": markets[domain]})
        extended_features_4d_market(cand, parent, "code",
                                    market=markets["code"])
        pred_c = MarketFourDomainPredictor(
            MarketFourDomainPolicy(seed=0), "code",
            market=markets["code"])
        pred_c.predict(cand, parent,
                       base_context={"market": markets["code"]})
    after = {d: dict(m.usage) for d, m in markets.items()}
    check("t2_no_market_moved_by_reads",
          before == after,
          f"usage before {before} == after {after} across all four markets")
    check("t2_prices_unchanged_by_reads",
          all(abs(markets[d].avg_cost(("EXPAND_POW", "DISTRIBUTE", "COLLECT"))
                  - avg_before[d]) < 1e-9 for d in markets),
          "avg_cost of a fixed sequence is identical before/after the reads")


def t3_only_lean_records():
    """A 1-round market cycle: each domain's market snapshot holds
    exactly the items of that round's LEAN candidates — nothing
    from micro evaluation, champion re-evaluations, or feature
    reads got recorded."""
    pol_micro = MarketFourDomainPolicy(seed=11)
    pol_macro = MarketFourDomainPolicy(seed=22)
    recs = run_cross_domain_4d_market_cycle(
        pol_micro, pol_macro, build_probes(), build_calc7(),
        *build_phys7(),
        random.Random(11), random.Random(11),
        random.Random(11), random.Random(11),
        rounds=1, label="t3", clean="C1", family="mixed", seed=11,
        train=True)
    by_domain = {r["domain"]: r for r in recs}
    ok = True
    info = {}
    for domain in ("code", "calculus", "physics"):
        r = by_domain[domain]
        snap = r["market_snapshot"]
        macro_cands = r["macro"]["candidates"]
        if domain == "code":
            fat = r["macro"]["base"]
            expected = set()
            for c in macro_cands:
                expected |= set(move_sequence_for(fat, c))
        else:
            expected = set()
            for c in macro_cands:
                expected |= set(c)
        info[domain] = (f"snapshot keys {sorted(snap)} vs lean items "
                        f"{sorted(expected)}")
        if set(snap) != expected:
            ok = False
    check("t3_snapshot_is_exactly_lean_items",
          ok, "; ".join(f"{d}: {info[d]}" for d in info))
    check("t3_lean_profit_priced_all_three",
          all(by_domain[d]["lean_profit"] is not None
              for d in ("code", "calculus", "physics")),
          "lean_profit not None for code/calculus/physics "
          f"({[by_domain[d]['lean_profit'] for d in ('code', 'calculus', 'physics')]})")
    check("t3_calc_phys_lean_profit_negative",
          by_domain["calculus"]["lean_profit"] < 0
          and by_domain["physics"]["lean_profit"] < 0,
          "calculus/physics lean profits negative (bounty caps below "
          "rising avg_cost), as caveated")


def t4_tournament_wiring_live_markets():
    probes = build_calc7()
    phys_probes, phys_expected = build_phys7()
    # Calculus tournament, market predictor + live market.
    m_calc = CalcMarketplace()
    m_calc.record(("DERIV_EXPAND", "MACRO3"))
    pm = MarketFourDomainPredictor(MarketFourDomainPolicy(seed=0),
                                   "calculus", market=m_calc)
    pM = MarketFourDomainPredictor(MarketFourDomainPolicy(seed=1),
                                   "calculus", market=m_calc)
    tourney = CrossDomainTournament(
        pm, pM,
        lambda c, b, y, label="": evaluate_calc_candidate(c, b, probes, label=label),
        calc_measured_best, "calculus")
    res = tourney.run(CHAMP22, [S57, CHAMP22, tuple(CHAMP22) + ("MACRO3",)],
                      "fat", label="t4-calc")
    check("t4_calc_tournament_runs_live_market",
          res["accuracy"] in (0.0, 1.0) and res["eligible"] == [0, 1, 2],
          f"acc {res['accuracy']}, eligible {res['eligible']}")
    check("t4_calc_train_record_16_dim_live",
          res["train_record"] is not None
          and all(len(f) == 16 for f in res["train_record"]["features"])
          and any(f[10] > 0.0 for f in res["train_record"]["features"]),
          "calc train record features are 16-dim with live avg_cost")
    # Physics tournament, market predictor + live market.
    m_phys = PhysMarketplace()
    m_phys.record(("MACRO6", "DERIV_EXPAND"))
    base = phys_base_for_seed(11, phys_probes, phys_expected)
    cands = phys_macro_candidates(base, k=3, bank=None)
    pm = MarketFourDomainPredictor(MarketFourDomainPolicy(seed=0),
                                   "physics", market=m_phys)
    pM = MarketFourDomainPredictor(MarketFourDomainPolicy(seed=1),
                                   "physics", market=m_phys)
    tourney = CrossDomainTournament(
        pm, pM,
        lambda c, b, y, label="": evaluate_phys_candidate(c, phys_probes, phys_expected, label=label),
        phys_measured_best, "physics")
    res = tourney.run(base, cands, "lean", label="t4-phys")
    check("t4_phys_tournament_runs_live_market",
          res["accuracy"] in (0.0, 1.0, None),
          f"acc {res['accuracy']}, eligible {res['eligible']}")
    check("t4_phys_train_record_16_dim_live",
          (res["train_record"] is None
           or (all(len(f) == 16 for f in res["train_record"]["features"])
               and any(f[10] > 0.0
                       for f in res["train_record"]["features"]))),
          "phys train record features are 16-dim with live avg_cost when present")
    # Code tournament, market predictor + live market.
    m_code = CodeMarketplace()
    parent, cand, _ = _code_pair()
    m_code.record(move_sequence_for(parent, cand))
    pm = MarketFourDomainPredictor(MarketFourDomainPolicy(seed=0),
                                   "code", market=m_code)
    pM = MarketFourDomainPredictor(MarketFourDomainPolicy(seed=1),
                                   "code", market=m_code)
    cands = code_macro_candidates(parent, k=3)
    tourney = CrossDomainTournament(
        pm, pM,
        lambda c, b, y, label="": evaluate_code_candidate(c, b, label=label),
        code_measured_best, "code")
    res = tourney.run(parent, cands, "lean", label="t4-code")
    check("t4_code_tournament_runs_live_market",
          res["accuracy"] in (0.0, 1.0, None),
          f"acc {res['accuracy']}, eligible {res['eligible']}")
    check("t4_code_train_record_16_dim_live",
          (res["train_record"] is None
           or (all(len(f) == 16 for f in res["train_record"]["features"])
               and any(f[10] > 0.0
                       for f in res["train_record"]["features"]))),
          "code train record features are 16-dim with live avg_cost when present")


def t5_cycle_runs_all_four_domains_live():
    pol_micro = MarketFourDomainPolicy(seed=11)
    pol_macro = MarketFourDomainPolicy(seed=22)
    recs = run_cross_domain_4d_market_cycle(
        pol_micro, pol_macro, build_probes(), build_calc7(),
        *build_phys7(),
        random.Random(11), random.Random(11),
        random.Random(11), random.Random(11),
        rounds=1, label="t5", clean="C1", family="mixed", seed=11,
        train=True)
    check("t5_cycle_4_records_1_round",
          len(recs) == 4 and {r["domain"] for r in recs} == set(DOMAINS_4D),
          f"{len(recs)} records, domains {[r['domain'] for r in recs]}")
    n16 = n_total = 0
    for r in recs:
        for key in ("micro", "macro"):
            t = r[key]
            if t is not None and t.get("train_record") is not None:
                n_total += 1
                if all(len(f) == 16 for f in t["train_record"]["features"]):
                    n16 += 1
    check("t5_train_records_16_dim",
          n_total > 0 and n16 == n_total,
          f"{n16}/{n_total} train records have 16-dim features")
    check("t5_policies_trained",
          pol_micro.n_updates > 0 and pol_macro.n_updates > 0,
          f"micro updates {pol_micro.n_updates}, "
          f"macro updates {pol_macro.n_updates}")
    by_domain = {r["domain"]: r for r in recs}
    check("t5_lean_features_live_code_calc_phys",
          all(by_domain[d]["lean_price_features"][0] > 0.0
              for d in ("code", "calculus", "physics")),
          "lean champions' avg_cost > 0 for code/calculus/physics "
          f"({[by_domain[d]['lean_price_features'][0] for d in ('code', 'calculus', 'physics')]})")
    check("t5_fat_features_live_calc_phys",
          all(by_domain[d]["fat_price_features"][0] > 0.0
              for d in ("calculus", "physics")),
          "fat champions' avg_cost > 0 for calculus/physics "
          f"({[by_domain[d]['fat_price_features'][0] for d in ('calculus', 'physics')]})")
    check("t5_code_fat_features_zero_by_construction",
          by_domain["code"]["fat_price_features"] == [0.0] * N_PRICE_FEATURES,
          "code fat champion is a bloat with no attributable move — "
          "all zeros by construction, not a dead market")
    check("t5_market_snapshots_nonempty",
          all(by_domain[d]["market_snapshot"]
              for d in ("code", "calculus", "physics")),
          "code/calculus/physics markets moved during the round")


def t6_transfer_wiring():
    pol_micro = MarketFourDomainPolicy(seed=11)
    pol_macro = MarketFourDomainPolicy(seed=22)
    recs = run_cross_domain_4d_market_cycle(
        pol_micro, pol_macro, build_probes(), build_calc7(),
        *build_phys7(),
        random.Random(11), random.Random(11),
        random.Random(11), random.Random(11),
        rounds=1, label="t6", clean="C1", family="mixed", seed=11,
        train=True, train_domains={"calculus"})
    check("t6_calculus_only_trains",
          len(recs) == 4 and pol_micro.n_updates > 0,
          f"{len(recs)} records, micro updates {pol_micro.n_updates}")
    recs_z = run_cross_domain_4d_market_cycle(
        pol_micro, pol_macro, build_probes(), build_calc7(),
        *build_phys7(),
        random.Random(11), random.Random(11),
        random.Random(11), random.Random(11),
        rounds=1, label="t6z", clean="C1", family="mixed", seed=11,
        train=False)
    zs = [r for r in recs_z if r["domain"] != "calculus"]
    check("t6_zeroshot_other_three_records",
          len(zs) == 3 and {r["domain"] for r in zs}
          == {"math", "code", "physics"},
          f"zero-shot domains {[r['domain'] for r in zs]}")


def _fake_summary(acc, n=16):
    return {"micro_accuracy": acc, "n_micro": 8,
            "macro_accuracy": acc, "n_macro": 8,
            "accuracy": acc, "n": n,
            "net_micro_on_micro": acc, "net_macro_on_macro": acc,
            "net_macro_on_micro": acc, "net_micro_on_macro": acc,
            "synergy_rate": 0.5, "n_synergy": n,
            "lean_gate_pass": "8/8"}


def t7_strips_builder_fills_4x4_other_null():
    singles = {}
    for s in DOMAINS_4D:
        singles[s] = {
            "trained": {d: _fake_summary(0.5) for d in DOMAINS_4D},
            "zero_shot": {d: _fake_summary(0.25) for d in DOMAINS_4D},
        }
    results = {"rounds": 4, "seeds": [11, 22],
               "baselines": {"chance_acc": 1 / 3},
               "verdict": {"verdict": "NULL"},
               "singles": singles}
    strips = build_strips_4d(results)
    ok4 = True
    for name, t in strips["tables"].items():
        for s in DOMAINS_4D:
            for c in DOMAINS_4D:
                if t["cells"][f"{s}->{c}"] is None:
                    ok4 = False
    check("t7_builder_4x4_filled",
          ok4, "every math/code/calculus/physics cell has a value")
    ok_other = True
    for name, t in strips["tables"].items():
        for s in list(DOMAINS_4D) + ["other"]:
            for c in list(DOMAINS_4D) + ["other"]:
                if s == "other" or c == "other":
                    if t["cells"][f"{s}->{c}"] is not None:
                        ok_other = False
    check("t7_builder_other_stays_no_data",
          ok_other, "all 9 cells involving 'other' are null")
    check("t7_builder_diagonal_is_trained",
          strips["tables"]["combined"]["cells"]["math->math"]["accuracy"] == 0.5
          and strips["tables"]["combined"]["cells"]["math->code"]["accuracy"] == 0.25,
          "diagonal takes trained (0.5), off-diagonal takes zero-shot (0.25)")


def t8_real_results_shape_and_live_features():
    res_path = os.path.join(HERE, "cross_domain_4d_market_results.json")
    check("t8_results_file_exists", os.path.exists(res_path),
          "run run_cross_domain_4d_market.py first")
    if not os.path.exists(res_path):
        return
    with open(res_path) as f:
        r = json.load(f)
    pooled = r["pooled"]["summary"]
    ok_shape = (
        r.get("signal") == "price_usage_features_4d_market"
        and r.get("rounds") == 4 and r.get("seeds") == [11, 22]
        and all(d in pooled for d in list(DOMAINS_4D) + ["pooled"])
        and all(pooled[d]["accuracy"] is not None for d in DOMAINS_4D)
        and "zero_shot_combined" in r
        and all(t in r["zero_shot_combined"] for t in DOMAINS_4D)
        and all(d in r["singles"] for d in DOMAINS_4D))
    check("t8_results_shape_like_4d",
          ok_shape,
          "pooled math/code/calculus/physics/overall + zero-shot combined + 4 singles")
    check("t8_pooled_counts",
          pooled["pooled"]["n"] == 64
          and all(pooled[d]["n"] == 16 for d in DOMAINS_4D),
          f"pooled n={pooled['pooled']['n']} (expect 64 = 4 domains x 16); "
          f"per-domain n={[pooled[d]['n'] for d in DOMAINS_4D]}")
    check("t8_verdict_present",
          r.get("verdict", {}).get("verdict") in ("REAL", "NULL")
          and "skill_pooled" in r.get("verdict", {}),
          f"verdict {r.get('verdict', {}).get('verdict')}, skill present")
    diag = r.get("pooled", {}).get("feature_diagnostics", {})
    check("t8_lean_features_live_code_calc_phys",
          all(diag.get(f"{d}_lean_price_features", {}).get("avg_cost", 0.0) > 0.0
              for d in ("code", "calculus", "physics")),
          f"mean lean avg_cost by domain: "
          f"{ {d: diag.get(f'{d}_lean_price_features', {}).get('avg_cost') for d in ('code', 'calculus', 'physics')} }")
    check("t8_fat_features_live_calc_phys",
          all(diag.get(f"{d}_fat_price_features", {}).get("avg_cost", 0.0) > 0.0
              for d in ("calculus", "physics")),
          "mean fat avg_cost > 0 for calculus/physics")
    check("t8_code_fat_features_zero_by_construction",
          diag.get("code_fat_price_features", {}).get("avg_cost") == 0.0,
          "code fat avg_cost 0.0 (bloats, no attributable move)")
    strips = r.get("strips")
    ok4 = bool(strips)
    if strips:
        for name, t in strips["tables"].items():
            for src in DOMAINS_4D:
                for tgt in DOMAINS_4D:
                    if t["cells"].get(f"{src}->{tgt}") is None:
                        ok4 = False
    check("t8_strips_block_4x4_filled",
          ok4, "strips block embedded in the results JSON, every 4x4 cell filled")
    check("t8_comparison_vs_4d_baseline_present",
          r.get("comparison", {}).get("no_marketplace_4d", {}).get("pooled_overall") == 0.5625,
          "comparison block cites the 4d no-marketplace pooled 0.5625")


def main():
    t1_features_16_dim_all_domains_live()
    t2_feature_reads_never_move_any_market()
    t3_only_lean_records()
    t4_tournament_wiring_live_markets()
    t5_cycle_runs_all_four_domains_live()
    t6_transfer_wiring()
    t7_strips_builder_fills_4x4_other_null()
    t8_real_results_shape_and_live_features()
    print(f"\nTEST_CROSS_DOMAIN_4D_MARKET {len(PASS)}/{len(PASS) + len(FAIL)} passed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
