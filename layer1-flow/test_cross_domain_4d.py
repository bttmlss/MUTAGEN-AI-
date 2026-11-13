#!/usr/bin/env python3
"""test_cross_domain_4d: independent tests for the four-domain
cross-domain net (cross_domain_4d.py). Run: python3
test_cross_domain_4d.py. Prints PASS/FAIL per test and a summary.
Exit code 0 iff all pass.

The full-run / strips-file checks (t7-t8) read the artifacts the
runner produces (cross_domain_4d_results.json and the updated
cross_domain_strips.json) — run run_cross_domain_4d.py first.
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

from cross_domain_4d import (DOMAINS_4D, DOMAIN_CODE, FourDomainPolicy,
                             FourDomainPredictor, calc_measured_best,
                             extended_features_4d,
                             phys_measured_best,
                             run_cross_domain_4d_cycle,
                             shared_features_4d)
from cross_domain_net import CrossDomainTournament
from cross_domain_pricefeat import (N_FEATURES, N_PRICE_FEATURES,
                                    price_usage_features)
from abc_tournament import STOCK_MACROS
from calc_abc_tournament import CHAMP22, evaluate_calc_candidate
from code_complexity import complexity_vector
from expr import Add, Const, Let, Mul, Pow, Var
from marketplace import Marketplace
from phys_abc_tournament import (evaluate_phys_candidate,
                                 phys_base_for_seed,
                                 phys_macro_candidates)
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
BASE_CODE = Mul((Add((Var("x"), Const(2))), Const(3)))
P1 = Let("u0", Add((Const(2), Var("x"))),
         Mul((Var("u0"), Const(3))))
S57 = ("DERIV_EXPAND", "MACRO3", "SPLIT_COEFF", "MACRO10", "MACRO6",
       "MACRO2", "MACRO9", "EXPAND_POW", "MACRO14", "MACRO8",
       "MACRO6", "COLLECT")
S103 = tuple(CHAMP22) + ("MACRO3",)


def _market_with_usage():
    m = Marketplace()
    for _ in range(5):
        m.record(("EXPAND_POW", "DISTRIBUTE"))
    m.record(("COLLECT",))
    for _ in range(10):
        m.record(("MACRO2",))
    return m


def t1_features_16_dim_all_domains():
    m = _market_with_usage()
    cands = {
        "math": (("EXPAND_POW", "DISTRIBUTE"), BASE_MATH),
        "code": (P1, BASE_CODE),
        "calculus": (CHAMP22, CHAMP22),
        "physics": (("DERIV_EXPAND", "EXPAND_POW", "COLLECT"),
                    ("DERIV_EXPAND", "EXPAND_POW", "COLLECT")),
    }
    lens = {}
    for domain in DOMAINS_4D:
        cand, base = cands[domain]
        feats = extended_features_4d(cand, base, domain, market=m,
                                     stock_macros=STOCK_MACROS)
        lens[domain] = len(feats)
    check("t1_16_dim_all_four",
          all(v == N_FEATURES == 16 for v in lens.values()),
          f"lengths {lens} (N_FEATURES {N_FEATURES})")
    codes = [extended_features_4d(cands[d][0], cands[d][1], d)[8]
             for d in DOMAINS_4D]
    check("t1_domain_codes_distinct",
          len(set(codes)) == 4 and codes == [DOMAIN_CODE[d] for d in DOMAINS_4D],
          f"domain codes {codes} (math 0.0, code 1.0, calculus 2.0, physics 3.0)")
    check("t1_math_price_live_calc_phys_zero",
          extended_features_4d(("EXPAND_POW", "DISTRIBUTE"), BASE_MATH,
                               "math", market=m,
                               stock_macros=STOCK_MACROS)[10] > 0.0
          and extended_features_4d(CHAMP22, CHAMP22, "calculus",
                                   market=m)[10:] == [0.0] * N_PRICE_FEATURES
          and extended_features_4d(("DERIV_EXPAND",), ("DERIV_EXPAND",),
                                   "physics", market=m)[10:] == [0.0] * N_PRICE_FEATURES,
          "math avg_cost live; calculus/physics price features all zero (no marketplace)")


def t2_calc_phys_features_do_not_move_market():
    m = _market_with_usage()
    before_usage = dict(m.usage)
    before_avg = m.avg_cost(("EXPAND_POW", "DISTRIBUTE", "COLLECT"))
    seqs = [CHAMP22, S57, S103,
            ("DERIV_EXPAND", "EXPAND_POW", "COLLECT"),
            ("MACRO6", "MACRO8", "DERIV_EXPAND", "MACRO3", "COLLECT")]
    for seq in seqs:
        extended_features_4d(seq, CHAMP22, "calculus", market=m,
                             stock_macros=STOCK_MACROS)
        extended_features_4d(seq, CHAMP22, "physics", market=m,
                             stock_macros=STOCK_MACROS)
        # A predictor's predict() is a read too (record=False path).
        pred = FourDomainPredictor(FourDomainPolicy(seed=0), "calculus")
        pred.predict(seq, CHAMP22, base_context={"market": m})
        pred_p = FourDomainPredictor(FourDomainPolicy(seed=0), "physics")
        pred_p.predict(seq, CHAMP22, base_context={"market": m})
    after_usage = dict(m.usage)
    after_avg = m.avg_cost(("EXPAND_POW", "DISTRIBUTE", "COLLECT"))
    check("t2_market_unmoved_by_calc_phys_reads",
          before_usage == after_usage and abs(before_avg - after_avg) < 1e-9,
          f"usage {before_usage} unchanged after calc/phys feature reads + predicts")
    # And the math reads still do not move it either (pricefeat t2).
    for seq in [("EXPAND_POW", "DISTRIBUTE"), ("MACRO2",)]:
        extended_features_4d(seq, BASE_MATH, "math", market=m,
                             stock_macros=STOCK_MACROS)
    check("t2_math_reads_still_unmoved",
          dict(m.usage) == before_usage,
          "math feature reads are pure reads, as in the pricefeat test")


def t3_measured_best_calc_phys():
    # Calculus: sizes 60/58/57; lean has no Pareto dominator
    # ((58,0,5) loses to (57,0,6) on depth), so lean = lowest N (57).
    calc_evals = [{"vector": (60, 0, 5), "size": 60},
                  {"vector": (58, 0, 5), "size": 58},
                  {"vector": (57, 0, 6), "size": 57}]
    check("t3_calc_fat_biggest",
          calc_measured_best(calc_evals, [0, 1, 2], "fat") == 0,
          "fat measured-best is the biggest (60)")
    check("t3_calc_lean_lowest_n_no_dominator",
          calc_measured_best(calc_evals, [0, 1, 2], "lean") == 2,
          "lean measured-best is the lowest N (57) — no dominator")
    # Physics: (49,9,19) dominates both others, so lean = 1;
    # fat = biggest N+L = (50,10,20) -> 2.
    phys_evals = [{"vector": (49, 10, 19), "size": 59},
                  {"vector": (49, 9, 19), "size": 58},
                  {"vector": (50, 10, 20), "size": 60}]
    check("t3_phys_fat_biggest",
          phys_measured_best(phys_evals, [0, 1, 2], "fat") == 2,
          "fat measured-best is the biggest size (60)")
    check("t3_phys_lean_dominator",
          phys_measured_best(phys_evals, [0, 1, 2], "lean") == 1,
          "lean measured-best is the Pareto dominator (49,9,19)")
    check("t3_measured_best_none_when_no_eligible",
          calc_measured_best(calc_evals, [], "fat") is None
          and phys_measured_best(phys_evals, [], "lean") is None,
          "no eligible -> None")


def t4_tournament_wiring_calc_phys():
    probes = build_calc7()
    phys_probes, phys_expected = build_phys7()
    # Calculus tournament, real predictor + real evals.
    pm = FourDomainPredictor(FourDomainPolicy(seed=0), "calculus")
    pM = FourDomainPredictor(FourDomainPolicy(seed=1), "calculus")
    tourney = CrossDomainTournament(
        pm, pM,
        lambda c, b, y, label="": evaluate_calc_candidate(c, b, probes, label=label),
        calc_measured_best, "calculus")
    res = tourney.run(CHAMP22, [S57, CHAMP22, S103], "fat", label="t4-calc")
    check("t4_calc_tournament_runs",
          res["accuracy"] in (0.0, 1.0) and res["eligible"] == [0, 1, 2],
          f"acc {res['accuracy']}, eligible {res['eligible']}")
    check("t4_calc_train_record_16_dim",
          res["train_record"] is not None
          and all(len(f) == 16 for f in res["train_record"]["features"]),
          "calc train record features are 16-dim")
    # Physics tournament, real predictor + real evals.
    base = phys_base_for_seed(11, phys_probes, phys_expected)
    cands = phys_macro_candidates(base, k=3, bank=None)
    pm = FourDomainPredictor(FourDomainPolicy(seed=0), "physics")
    pM = FourDomainPredictor(FourDomainPolicy(seed=1), "physics")
    tourney = CrossDomainTournament(
        pm, pM,
        lambda c, b, y, label="": evaluate_phys_candidate(c, phys_probes, phys_expected, label=label),
        phys_measured_best, "physics")
    res = tourney.run(base, cands, "lean", label="t4-phys")
    check("t4_phys_tournament_runs",
          res["accuracy"] in (0.0, 1.0, None),
          f"acc {res['accuracy']}, eligible {res['eligible']}")
    check("t4_phys_train_record_16_dim",
          (res["train_record"] is None
           or all(len(f) == 16 for f in res["train_record"]["features"])),
          "phys train record features are 16-dim when present")


def t5_cycle_runs_all_four_domains():
    pol_micro = FourDomainPolicy(seed=11)
    pol_macro = FourDomainPolicy(seed=22)
    recs = run_cross_domain_4d_cycle(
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
    check("t5_calc_phys_price_features_zero",
          all(r["fat_price_features"] == [0.0] * N_PRICE_FEATURES
              and r["lean_price_features"] == [0.0] * N_PRICE_FEATURES
              for r in recs if r["domain"] in ("calculus", "physics")),
          "calculus/physics champions' price features are all zero")


def t6_transfer_wiring():
    # Train on calculus only (1 round), then a train=False zero-shot
    # pass — the zero-shot records exist for the other three domains.
    pol_micro = FourDomainPolicy(seed=11)
    pol_macro = FourDomainPolicy(seed=22)
    recs = run_cross_domain_4d_cycle(
        pol_micro, pol_macro, build_probes(), build_calc7(),
        *build_phys7(),
        random.Random(11), random.Random(11),
        random.Random(11), random.Random(11),
        rounds=1, label="t6", clean="C1", family="mixed", seed=11,
        train=True, train_domains={"calculus"})
    check("t6_calculus_only_trains",
          len(recs) == 4 and pol_micro.n_updates > 0,
          f"{len(recs)} records, micro updates {pol_micro.n_updates}")
    recs_z = run_cross_domain_4d_cycle(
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


def t8_real_results_shape_and_strips():
    res_path = os.path.join(HERE, "cross_domain_4d_results.json")
    strips_path = os.path.join(HERE, "cross_domain_strips.json")
    check("t8_results_file_exists", os.path.exists(res_path),
          "run run_cross_domain_4d.py first")
    if not os.path.exists(res_path):
        return
    with open(res_path) as f:
        r = json.load(f)
    pooled = r["pooled"]["summary"]
    ok_shape = (
        r.get("signal") == "price_usage_features_4d"
        and r.get("rounds") == 4 and r.get("seeds") == [11, 22]
        and all(d in pooled for d in list(DOMAINS_4D) + ["pooled"])
        and all(pooled[d]["accuracy"] is not None for d in DOMAINS_4D)
        and "zero_shot_combined" in r
        and all(t in r["zero_shot_combined"] for t in DOMAINS_4D)
        and all(d in r["singles"] for d in DOMAINS_4D))
    check("t8_results_shape_like_pricefeat",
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
    check("t8_strips_file_exists", os.path.exists(strips_path),
          "runner updates cross_domain_strips.json by default")
    if not os.path.exists(strips_path):
        return
    with open(strips_path) as f:
        s = json.load(f)
    ok4 = True
    for name, t in s["tables"].items():
        for src in DOMAINS_4D:
            for tgt in DOMAINS_4D:
                if t["cells"].get(f"{src}->{tgt}") is None:
                    ok4 = False
    check("t8_strips_4x4_filled_real_file",
          ok4, "every 4x4 cell has a value in cross_domain_strips.json")
    ok_other = True
    for name, t in s["tables"].items():
        for src in list(DOMAINS_4D) + ["other"]:
            for tgt in list(DOMAINS_4D) + ["other"]:
                if src == "other" or tgt == "other":
                    if t["cells"].get(f"{src}->{tgt}") is not None:
                        ok_other = False
    check("t8_strips_other_stays_no_data_real_file",
          ok_other, "'other' cells are still null")
    check("t8_strips_source_is_4d",
          s.get("source") == "cross_domain_4d_results.json",
          f"source {s.get('source')}")


def main():
    t1_features_16_dim_all_domains()
    t2_calc_phys_features_do_not_move_market()
    t3_measured_best_calc_phys()
    t4_tournament_wiring_calc_phys()
    t5_cycle_runs_all_four_domains()
    t6_transfer_wiring()
    t7_strips_builder_fills_4x4_other_null()
    t8_real_results_shape_and_strips()
    print(f"\nTEST_CROSS_DOMAIN_4D {len(PASS)}/{len(PASS) + len(FAIL)} passed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
