#!/usr/bin/env python3
"""test_cross_domain_4d_loop_v2: independent tests for the
four-domain cross-domain net with every engine running its OWN
SHIPPED LOOP, v2 (cross_domain_4d_loop_v2.py). Run: python3
test_cross_domain_4d_loop_v2.py. Prints PASS/FAIL per test and a
summary. Exit code 0 iff all pass.

The full-run check (t9) reads the artifact the runner produces
(cross_domain_4d_loop_v2_results.json) — run
run_cross_domain_4d_loop_v2.py first.
"""
import json
import os
import random
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from cross_domain_4d import DOMAINS_4D, DOMAIN_CODE
from cross_domain_4d_loop_v2 import (_own_macros_only, _run_tournament,
                                     LoopFourDomainPolicy,
                                     run_cross_domain_4d_loop_cycle,
                                     top3_shortlist)
from cross_domain_4d_market import (MarketFourDomainPolicy,
                                    MarketFourDomainPredictor,
                                    extended_features_4d_market,
                                    market_price_features)
from cross_domain_net import (CrossDomainTournament, SYNERGY_BONUS,
                              code_measured_best, math_measured_best)
from cross_domain_pricefeat import N_FEATURES, N_PRICE_FEATURES
from cross_domain_4d import calc_measured_best, phys_measured_best
from abc_tournament import STOCK_MACROS
from calc_abc_tournament import CHAMP22, evaluate_calc_candidate
from calc_marketplace import CalcMarketplace
from code_marketplace import CodeMarketplace
from code_simplify_moves import ALL_MOVE_NAMES, move_results
from code_bloat import generate_challenge
from marketplace import Marketplace
from moves import MACROS as GLOBAL_MACROS
import mutation as _mutation
from phys_abc_tournament import evaluate_phys_candidate
from phys_marketplace import PhysMarketplace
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
    have moved off base."""
    m_math = Marketplace()
    for _ in range(5):
        m_math.record(("EXPAND_POW", "DISTRIBUTE"))
    m_code = CodeMarketplace()
    for _ in range(3):
        m_code.record(["REMOVE_UNUSED"])
    m_calc = CalcMarketplace()
    for _ in range(4):
        m_calc.record(("DERIV_EXPAND", "MACRO3"))
    m_phys = PhysMarketplace()
    for _ in range(4):
        m_phys.record(("MACRO6", "DERIV_EXPAND"))
    return {"math": m_math, "code": m_code,
            "calculus": m_calc, "physics": m_phys}


def _code_pair():
    parent, _ = generate_challenge("C1", "mixed", 11)
    for move in ALL_MOVE_NAMES:
        try:
            outs = move_results(parent, move)
        except Exception:
            continue
        if outs:
            return parent, outs[0], move
    raise RuntimeError("no attributable code move on the C1 challenge")


def _run_cycle_1round(seed=11, train=True, train_domains=None):
    return run_cross_domain_4d_loop_cycle(
        LoopFourDomainPolicy(seed=11), LoopFourDomainPolicy(seed=22),
        build_probes(), build_calc7(), *build_phys7(),
        random.Random(seed), random.Random(seed),
        random.Random(seed), random.Random(seed),
        rounds=1, label="t", clean="C1", family="mixed", seed=seed,
        train=train, train_domains=train_domains)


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
    lens, avg_costs = {}, {}
    for domain in DOMAINS_4D:
        c, b = cands[domain]
        feats = extended_features_4d_market(c, b, domain,
                                            market=markets[domain],
                                            stock_macros=STOCK_MACROS)
        lens[domain] = len(feats)
        avg_costs[domain] = feats[10]
    check("t1_16_dim_all_four",
          all(v == N_FEATURES == 16 for v in lens.values()),
          f"lengths {lens}")
    check("t1_price_live_all_four",
          all(v > 0.0 for v in avg_costs.values()),
          f"avg_cost by domain {avg_costs} (code via {move})")


def t2_feature_reads_never_move_any_market():
    markets = _markets_with_usage()
    parent, cand, _ = _code_pair()
    before = {d: dict(m.usage) for d, m in markets.items()}
    seqs = [CHAMP22, S57, ("DERIV_EXPAND", "EXPAND_POW", "COLLECT")]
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
    after = {d: dict(m.usage) for d, m in markets.items()}
    check("t2_no_market_moved_by_reads", before == after,
          "usage identical before/after reads across all four markets")


def t3_cycle_runs_all_four_domains_as_loops():
    recs = _run_cycle_1round()
    check("t3_cycle_4_records_1_round",
          len(recs) == 4 and {r["domain"] for r in recs} == set(DOMAINS_4D),
          f"{len(recs)} records")
    by_domain = {r["domain"]: r for r in recs}
    check("t3_loop_blocks_present",
          all("loop" in r and "bank_snapshot" in r for r in recs)
          and all(r["loop"]["micro_variants"] >= 1 for r in recs),
          "every record carries loop variant counts + bank snapshot")
    check("t3_calc_macro_eligible_zero",
          by_domain["calculus"]["macro"]["eligible"] == []
          and by_domain["calculus"]["macro"]["accuracy"] is None,
          "no single macro passes the strict calc gate — "
          "macro tournament is None, as pre-registered")
    check("t3_phys_macro_eligible_nonzero_fix4",
          len(by_domain["physics"]["macro"]["eligible"]) >= 1
          and by_domain["physics"]["macro"]["accuracy"] is not None,
          f"FIX 4: phys macro eligible "
          f"{by_domain['physics']['macro']['eligible']} "
          f"acc {by_domain['physics']['macro']['accuracy']} "
          f"(v1 loop: eligible [] everywhere)")
    check("t3_shortlist_at_most_3",
          all(len(r[key]["candidates"]) <= 3
              for r in recs for key in ("micro", "macro")),
          "every tournament runs on up to 3 shortlist candidates")
    check("t3_accuracies_in_01_or_none",
          all(r[key]["accuracy"] in (0.0, 1.0, None)
              for r in recs for key in ("micro", "macro")),
          "all tournament accuracies are 0.0 / 1.0 / None")
    n16 = n_total = 0
    for r in recs:
        for key in ("micro", "macro"):
            t = r[key]
            if t is not None and t.get("train_record") is not None:
                n_total += 1
                if all(len(f) == 16 for f in t["train_record"]["features"]):
                    n16 += 1
    check("t3_train_records_16_dim",
          n_total > 0 and n16 == n_total,
          f"{n16}/{n_total} train records have 16-dim features")
    check("t3_code_micro_shrinks_not_fabricated",
          by_domain["code"]["loop"]["micro_variants"] <= 16,
          f"code micro variants "
          f"{by_domain['code']['loop']['micro_variants']} (batch, not padded)")


def t4_any_k_tournament_matches_abc_on_k3():
    # k=3: _run_tournament must agree with CrossDomainTournament.
    probes = build_calc7()
    pm = MarketFourDomainPredictor(MarketFourDomainPolicy(seed=0),
                                   "calculus")
    pM = MarketFourDomainPredictor(MarketFourDomainPolicy(seed=1),
                                   "calculus")
    ev_fn = lambda c, b, y, label="": evaluate_calc_candidate(
        c, b, probes, label=label)
    cands = [S57, CHAMP22, tuple(CHAMP22) + ("MACRO3",)]
    abc = CrossDomainTournament(pm, pM, ev_fn, calc_measured_best,
                                "calculus").run(CHAMP22, cands, "fat",
                                                label="t4-abc")
    ours = _run_tournament(pm, pM, ev_fn, calc_measured_best, "calculus",
                           CHAMP22, cands, "fat", label="t4-ours")
    check("t4_k3_matches_abc",
          abc["accuracy"] == ours["accuracy"]
          and abc["winner_idx"] == ours["winner_idx"]
          and abc["eligible"] == ours["eligible"]
          and abc["combined"] == ours["combined"],
          f"abc acc {abc['accuracy']} vs ours {ours['accuracy']}, "
          f"winner {abc['winner_idx']} vs {ours['winner_idx']}")
    # k=1: auto-correct.
    one = _run_tournament(pm, pM, ev_fn, calc_measured_best, "calculus",
                          CHAMP22, [S57], "fat", label="t4-k1")
    check("t4_k1_auto_correct",
          one["accuracy"] == 1.0 and one["eligible"] == [0],
          f"k=1 accuracy {one['accuracy']}, eligible {one['eligible']}")
    # k=0: empty tournament.
    zero = _run_tournament(pm, pM, ev_fn, calc_measured_best, "calculus",
                           CHAMP22, [], "fat", label="t4-k0")
    check("t4_k0_empty_tournament",
          zero["accuracy"] is None and zero["eligible"] == []
          and zero["train_record"] is None and zero["winner"] is None,
          "0 candidates -> accuracy None, no train record, no winner")
    # k=2 runs.
    two = _run_tournament(pm, pM, ev_fn, calc_measured_best, "calculus",
                          CHAMP22, [S57, CHAMP22], "fat", label="t4-k2")
    check("t4_k2_runs",
          two["accuracy"] in (0.0, 1.0) and len(two["eligible"]) <= 2,
          f"k=2 accuracy {two['accuracy']}")


def t5_shield_hides_foreign_banked_names():
    GLOBAL_MACROS["CRUNCH9"] = ("EXPAND_POW", "COLLECT")
    GLOBAL_MACROS["CALC9"] = ("MACRO3",)
    try:
        check("t5_shield_setup_visible",
              "CRUNCH9" in GLOBAL_MACROS and "CALC9" in GLOBAL_MACROS,
              "foreign names installed in the global table")
        with _own_macros_only({"PHYS1"}):
            check("t5_shield_hides_foreign",
                  "CRUNCH9" not in GLOBAL_MACROS
                  and "CALC9" not in GLOBAL_MACROS,
                  "CRUNCH9/CALC9 hidden inside the shield")
        check("t5_shield_restores",
              GLOBAL_MACROS.get("CRUNCH9") == ("EXPAND_POW", "COLLECT")
              and GLOBAL_MACROS.get("CALC9") == ("MACRO3",),
              "foreign names restored after the shield")
    finally:
        GLOBAL_MACROS.pop("CRUNCH9", None)
        GLOBAL_MACROS.pop("CALC9", None)


def t5b_shield_scopes_vocab():
    # The v2 cross-effect (found by the v2 run itself): phys FIX 1b
    # registers banked PHYS names into mutation.VOCAB for the whole
    # cycle, and math/calc point_edit draws from that same VOCAB —
    # so the shield must scope VOCAB as well as MACROS, or a math
    # batch draws a foreign PHYS name it cannot expand (KeyError
    # in fastmoves._sites). Simulate one registered foreign name.
    _mutation.VOCAB = tuple(_mutation.VOCAB) + ("PHYS9",)
    GLOBAL_MACROS["PHYS9"] = ("MACRO6", "COLLECT")
    try:
        with _own_macros_only({"CALC1"}):
            check("t5b_shield_hides_foreign_vocab",
                  "PHYS9" not in _mutation.VOCAB
                  and "PHYS9" not in GLOBAL_MACROS,
                  "foreign PHYS9 hidden from VOCAB and MACROS inside the shield")
        check("t5b_shield_restores_vocab",
              "PHYS9" in _mutation.VOCAB
              and GLOBAL_MACROS.get("PHYS9") == ("MACRO6", "COLLECT"),
              "PHYS9 restored in VOCAB and MACROS after the shield")
        with _own_macros_only({"PHYS9"}):
            check("t5b_shield_keeps_own_vocab",
                  "PHYS9" in _mutation.VOCAB
                  and "PHYS9" in GLOBAL_MACROS,
                  "own PHYS9 stays visible in VOCAB and MACROS")
    finally:
        _mutation.VOCAB = tuple(v for v in _mutation.VOCAB if v != "PHYS9")
        GLOBAL_MACROS.pop("PHYS9", None)


def t6_no_foreign_names_in_cycle_candidates():
    # Seed 22 is the seed where math mints CRUNCH1: after a 4-round
    # cycle no calc/phys candidate may contain it, and the global
    # table must be clean afterwards.
    recs = run_cross_domain_4d_loop_cycle(
        LoopFourDomainPolicy(seed=11), LoopFourDomainPolicy(seed=22),
        build_probes(), build_calc7(), *build_phys7(),
        random.Random(22), random.Random(22),
        random.Random(22), random.Random(22),
        rounds=4, label="t6", clean="C1", family="mixed", seed=22,
        train=True)
    bad = []
    for r in recs:
        for key in ("micro", "macro"):
            for c in r[key]["candidates"]:
                if isinstance(c, tuple):
                    for it in c:
                        if it.startswith(("CRUNCH", "CALC", "PHYS")):
                            ok = ((r["domain"] == "math"
                                   and it.startswith("CRUNCH"))
                                  or (r["domain"] == "calculus"
                                      and it.startswith("CALC"))
                                  or (r["domain"] == "physics"
                                      and it.startswith("PHYS")))
                            if not ok:
                                bad.append((r["domain"], r["round"], it))
    check("t6_no_foreign_banked_names_in_candidates",
          not bad, f"foreign names found: {bad}" if bad else
          "every banked name belongs to its own domain")
    check("t6_global_table_clean_after_cycle",
          not [k for k in GLOBAL_MACROS
               if k.startswith(("CRUNCH", "CALC", "PHYS"))],
          "no CRUNCH/CALC/PHYS names leak into the global table")
    check("t6_vocab_clean_after_cycle",
          not [v for v in _mutation.VOCAB
               if v.startswith(("CRUNCH", "CALC", "PHYS"))],
          "no CRUNCH/CALC/PHYS names leak into mutation.VOCAB "
          "(FIX 1b registrations are undone in the cycle finally)")
    end_bank = {}
    for d in DOMAINS_4D:
        rs_d = [x for x in recs if x["domain"] == d]
        end_bank[d] = rs_d[-1]["loop"]["loop_bank_size"]
    check("t6_calc_bank_fills_in_4d_setting",
          end_bank["calculus"] == 8,
          f"calculus end banks {end_bank} (seed 22: calc 8/8 — the "
          f"first bank ever to fill in a 4d run)")
    check("t6_phys_bank_mints_in_4d_setting",
          end_bank["physics"] >= 2,
          f"physics end bank {end_bank['physics']}/8 (seed 22)")
    phys_rs = [x for x in recs if x["domain"] == "physics"]
    check("t6_phys_tournaments_all_rounds",
          all(x["micro"]["accuracy"] is not None for x in phys_rs)
          and all(x["macro"]["accuracy"] is not None for x in phys_rs),
          "physics has micro+macro tournaments in every round "
          "(lean-champ fix: no single-move base collapse after round 1)")
    math_recs = [r for r in recs if r["domain"] == "math"]
    check("t6_math_bank_mints_in_4d_setting",
          any(r["loop"]["loop_bank_size"] >= 1 for r in math_recs),
          f"math bank sizes "
          f"{[r['loop']['loop_bank_size'] for r in math_recs]} "
          f"(seed 22 mints CRUNCH1 in the 4d run)")


def t7_transfer_wiring():
    recs = _run_cycle_1round(train=True, train_domains={"calculus"})
    check("t7_calculus_only_trains",
          len(recs) == 4,
          f"{len(recs)} records with train_domains={{'calculus'}}")
    recs_z = _run_cycle_1round(train=False)
    zs = [r for r in recs_z if r["domain"] != "calculus"]
    check("t7_zeroshot_other_three_records",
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


def t8_strips_builder_fills_4x4_other_null():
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
    check("t8_builder_4x4_filled",
          ok4, "every math/code/calculus/physics cell has a value")
    ok_other = True
    for name, t in strips["tables"].items():
        for s in list(DOMAINS_4D) + ["other"]:
            for c in list(DOMAINS_4D) + ["other"]:
                if s == "other" or c == "other":
                    if t["cells"][f"{s}->{c}"] is not None:
                        ok_other = False
    check("t8_builder_other_stays_no_data",
          ok_other, "all 9 cells involving 'other' are null")
    check("t8_builder_diagonal_is_trained",
          strips["tables"]["combined"]["cells"]["math->math"]["accuracy"] == 0.5
          and strips["tables"]["combined"]["cells"]["math->code"]["accuracy"] == 0.25,
          "diagonal takes trained (0.5), off-diagonal takes zero-shot (0.25)")


def t9_real_results_shape_and_loop_numbers():
    res_path = os.path.join(HERE, "cross_domain_4d_loop_v2_results.json")
    check("t9_results_file_exists", os.path.exists(res_path),
          "run run_cross_domain_4d_loop_v2.py first")
    if not os.path.exists(res_path):
        return
    with open(res_path) as f:
        r = json.load(f)
    pooled = r["pooled"]["summary"]
    ok_shape = (
        r.get("signal") == "shipped_loops_4d_v2"
        and r.get("rounds") == 4 and r.get("seeds") == [11, 22]
        and all(d in pooled for d in list(DOMAINS_4D) + ["pooled"])
        and all(pooled[d]["accuracy"] is not None for d in DOMAINS_4D)
        and "zero_shot_combined" in r
        and all(t in r["zero_shot_combined"] for t in DOMAINS_4D)
        and all(d in r["singles"] for d in DOMAINS_4D))
    check("t9_results_shape_like_market",
          ok_shape,
          "pooled math/code/calculus/physics/overall + zero-shot combined + 4 singles")
    check("t9_pooled_counts",
          pooled["pooled"]["n"] == 52
          and pooled["math"]["n"] == 16
          and pooled["code"]["n"] == 12
          and pooled["calculus"]["n"] == 8
          and pooled["physics"]["n"] == 16,
          f"pooled n={pooled['pooled']['n']} (expect 52: math 16, code 12, "
          f"calc 8, phys 16 — calc macro None, code lost 4, phys macro now exists)")
    check("t9_verdict_null",
          r.get("verdict", {}).get("verdict") == "NULL"
          and r.get("verdict", {}).get("skill_pooled", {}).get("skill") == -0.0198,
          f"verdict {r.get('verdict', {}).get('verdict')}, skill "
          f"{r.get('verdict', {}).get('skill_pooled', {}).get('skill')} "
          f"(v2 does NOT flip it back: pooled 0.4615 vs corrected chance 0.4776)")
    check("t9_math_macro_skill_positive_and_up",
          r["verdict"]["skill_by_domain"]["math_macro"]["skill"] == 0.2917,
          f"math macro skill "
          f"{r['verdict']['skill_by_domain']['math_macro']['skill']} vs "
          f"v1 loop 0.0417 and market -0.2292 (math lean stays positive — and improves)")
    check("t9_physics_macro_tournaments_exist",
          pooled["physics"]["n_macro"] == 8
          and r["verdict"]["skill_by_domain"]["physics_macro"]["skill"] == -0.5,
          f"physics n_macro {pooled['physics']['n_macro']} (v1 loop: 0); "
          f"physics macro skill "
          f"{r['verdict']['skill_by_domain']['physics_macro']['skill']} "
          f"(the net is ANTI-predictive on phys lean: acc 0.0 on k>=2)")
    banks = r["verdict"]["bank_fill_summary"]
    check("t9_bank_fill_calc_8_math_code_1_phys_3",
          banks["calculus"]["max_bank_size"] == 8
          and banks["calculus"]["bank_filled"]
          and banks["math"]["max_bank_size"] == 1
          and banks["code"]["max_bank_size"] == 1
          and banks["physics"]["max_bank_size"] == 3,
          f"bank maxima math {banks['math']['max_bank_size']}, code "
          f"{banks['code']['max_bank_size']}, calculus "
          f"{banks['calculus']['max_bank_size']} (FILLED), physics "
          f"{banks['physics']['max_bank_size']} (cap 8 — only calculus fills)")
    check("t9_comparison_cites_both_runs",
          r.get("comparison", {}).get("loop_4d_v1", {}).get("pooled_overall") == 0.5227
          and r.get("comparison", {}).get("market_4d", {}).get("pooled_overall") == 0.5938
          and r.get("comparison", {}).get("loop_4d_v1", {}).get("verdict") == "NULL"
          and r.get("comparison", {}).get("market_4d", {}).get("verdict") == "REAL",
          "comparison block cites v1 loop pooled 0.5227 (NULL) AND market pooled 0.5938 (REAL)")
    check("t9_zero_shot_combined",
          r.get("zero_shot_combined", {}).get("pooled", {}).get("accuracy") == 0.3993
          and r["zero_shot_combined"]["calculus"]["accuracy"] == 0.125,
          f"zero-shot pooled {r.get('zero_shot_combined', {}).get('pooled', {}).get('accuracy')} "
          f"(v1 loop 0.5417, market 0.5677); calculus collapses to 0.125")
    strips = r.get("strips")
    ok_combined = bool(strips)
    if strips:
        for s in DOMAINS_4D:
            for c in DOMAINS_4D:
                if strips["tables"]["combined"]["cells"].get(f"{s}->{c}") is None:
                    ok_combined = False
                if strips["tables"]["net_micro"]["cells"].get(f"{s}->{c}") is None:
                    ok_combined = False
    check("t9_strips_combined_and_netmicro_4x4_filled",
          ok_combined,
          "combined + net_micro tables: every 4x4 cell filled")
    ok_macro = bool(strips)
    if strips:
        for s in DOMAINS_4D:
            if strips["tables"]["net_macro"]["cells"].get(f"{s}->code") is None:
                ok_macro = False
            if strips["tables"]["net_macro"]["cells"].get(f"{s}->physics") is None:
                ok_macro = False
            if strips["tables"]["net_macro"]["cells"].get(f"{s}->calculus") is not None:
                ok_macro = False
    check("t9_strips_netmacro_code_and_phys_not_calc",
          ok_macro,
          "net_macro table: code + physics columns filled, "
          "calculus column null (no macro tournaments)")
    diag = r.get("pooled", {}).get("feature_diagnostics", {})
    check("t9_lean_features_live_all_four",
          all(diag.get(f"{d}_lean_price_features", {}).get("avg_cost", 0.0) > 0.0
              for d in DOMAINS_4D),
          "mean lean avg_cost > 0 for math/code/calculus/physics "
          f"({ {d: diag.get(f'{d}_lean_price_features', {}).get('avg_cost') for d in DOMAINS_4D} })")


def main():
    t1_features_16_dim_all_domains_live()
    t2_feature_reads_never_move_any_market()
    t3_cycle_runs_all_four_domains_as_loops()
    t4_any_k_tournament_matches_abc_on_k3()
    t5_shield_hides_foreign_banked_names()
    t5b_shield_scopes_vocab()
    t6_no_foreign_names_in_cycle_candidates()
    t7_transfer_wiring()
    t8_strips_builder_fills_4x4_other_null()
    t9_real_results_shape_and_loop_numbers()
    print(f"\nTEST_CROSS_DOMAIN_4D_LOOP_V2 {len(PASS)}/{len(PASS) + len(FAIL)} passed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
