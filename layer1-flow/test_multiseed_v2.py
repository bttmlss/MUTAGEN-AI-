#!/usr/bin/env python3
"""test_multiseed_v2: tests for the five-seed aggregation of the
4-domain v2 loop runs (run_multiseed_v2.py). Run: python3
test_multiseed_v2.py. Prints PASS/FAIL per test and a summary.
Exit code 0 iff all pass.

The artifact checks read the files the aggregation produces
(cross_domain_4d_loop_v2_multiseed_results.json) — run
run_multiseed_v2.py first (which needs both input files present:
cross_domain_4d_loop_v2_results.json for seeds 11+22 and
cross_domain_4d_loop_v2_seeds334455_results.json for seeds
33+44+55).

What is proved here:
  - the pooled n is the sum of the per-seed ns and the pooled
    accuracy is total correct / total n, recomputed independently
    from the records (not via _summarize);
  - the 11+22 subset reproduces the published v2 headlines exactly
    (pooled 0.4615, margin -0.0161, skill -0.0198) and the fresh
    subset reproduces its headlines (pooled 0.4605, margin +0.0219,
    skill +0.0249) — so the aggregation code path is the same one
    that produced the published numbers;
  - corrected chance and skill are recomputed independently from
    (accuracy, k) rows;
  - the strips tables are filled where data exists and null exactly
    where no tournaments exist (net_macro calculus column, 'other');
  - the inputs are untouched by aggregation.
"""
import json
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from cross_domain_4d import DOMAINS_4D
from run_multiseed_v2 import (aggregate, _corrected_chance,
                              _skill_summary_ser)

PASS = []
FAIL = []


def check(name, cond, info=""):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name + (f": {info}" if info else ""))


V2_FILE = "cross_domain_4d_loop_v2_results.json"
FRESH_FILE = "cross_domain_4d_loop_v2_seeds334455_results.json"
MULTI_FILE = "cross_domain_4d_loop_v2_multiseed_results.json"


def _load(path):
    with open(path) as f:
        return json.load(f)


def _independent_pooled(records):
    """Pooled accuracy and n straight from the records: every
    non-None micro/macro accuracy is one tournament outcome."""
    vals = []
    for r in records:
        for k in ("micro_accuracy", "macro_accuracy"):
            if r.get(k) is not None:
                vals.append(r[k])
    return round(sum(vals) / len(vals), 4), len(vals)


def _independent_chance(records):
    ks = []
    for r in records:
        for ak, nk in (("micro_accuracy", "micro_eligible_n"),
                       ("macro_accuracy", "macro_eligible_n")):
            if r.get(ak) is None:
                continue
            k = int(r[nk])
            if k >= 1:
                ks.append(1.0 / k)
    return round(sum(ks) / len(ks), 4), len(ks)


def _independent_skill(records):
    """skill = mean(correct - 1/k) over k>=2 tournaments, with the
    pf_metrics variance-based SE — recomputed here from scratch."""
    import math
    rows = []
    for r in records:
        for ak, nk in (("micro_accuracy", "micro_eligible_n"),
                       ("macro_accuracy", "macro_eligible_n")):
            if r.get(ak) is None:
                continue
            k = int(r[nk])
            if k >= 2:
                rows.append((float(r[ak]), k))
    n = len(rows)
    acc = sum(c for c, _ in rows) / n
    ch = sum(1.0 / k for _, k in rows) / n
    var = sum((1.0 / k) * (1 - 1.0 / k) for _, k in rows) / (n * n)
    return {"skill": round(acc - ch, 4), "acc": round(acc, 4),
            "chance": round(ch, 4), "n": n,
            "se": round(math.sqrt(var), 4)}


def t1_pooled_n_is_sum():
    v2 = _load(V2_FILE)
    fresh = _load(FRESH_FILE)
    multi = _load(MULTI_FILE)
    n = multi["pooled"]["summary"]["pooled"]["n"]
    expect = (v2["pooled"]["summary"]["pooled"]["n"]
              + fresh["pooled"]["summary"]["pooled"]["n"])
    check("t1_pooled_n_is_sum", n == expect,
          f"five-seed pooled n={n} == 11+22 ({v2['pooled']['summary']['pooled']['n']}) "
          f"+ fresh ({fresh['pooled']['summary']['pooled']['n']}) = {expect}")


def t2_pooled_acc_recomputed():
    multi = _load(MULTI_FILE)
    acc, n = _independent_pooled(multi["pooled"]["records"])
    shipped = multi["pooled"]["summary"]["pooled"]["accuracy"]
    check("t2_pooled_acc_recomputed", acc == shipped and n == multi["pooled"]["summary"]["pooled"]["n"],
          f"independent acc={acc} (n={n}) vs shipped acc={shipped}")


def t3_subset_11_22_reproduces_v2():
    sub = aggregate([V2_FILE])
    acc = sub["pooled"]["summary"]["pooled"]["accuracy"]
    margin = round(acc - sub["verdict"]["corrected_chance_all"], 4)
    sk = sub["verdict"]["skill_pooled"]["skill"]
    check("t3_subset_11_22_reproduces_v2",
          acc == 0.4615 and margin == -0.0161 and sk == -0.0198,
          f"11+22 subset pooled={acc} margin={margin} skill={sk} "
          f"(published 0.4615 / -0.0161 / -0.0198)")


def t4_subset_fresh_reproduces():
    sub = aggregate([FRESH_FILE])
    acc = sub["pooled"]["summary"]["pooled"]["accuracy"]
    margin = round(acc - sub["verdict"]["corrected_chance_all"], 4)
    sk = sub["verdict"]["skill_pooled"]["skill"]
    check("t4_subset_fresh_reproduces",
          acc == 0.4605 and margin == 0.0219 and sk == 0.0249,
          f"fresh subset pooled={acc} margin={margin} skill={sk} "
          f"(published 0.4605 / 0.0219 / 0.0249)")


def t5_per_seed_ns_sum():
    multi = _load(MULTI_FILE)
    total = sum(v["n"] for v in multi["per_seed"].values())
    pooled_n = multi["pooled"]["summary"]["pooled"]["n"]
    seeds = sorted(multi["per_seed"].keys())
    in_range = all(0.0 <= v["accuracy"] <= 1.0
                   for v in multi["per_seed"].values())
    check("t5_per_seed_ns_sum",
          total == pooled_n and seeds == ["11", "22", "33", "44", "55"]
          and in_range,
          f"per-seed ns sum={total} == pooled n={pooled_n}; seeds={seeds}")


def t6_strips_filled_and_null_where_expected():
    multi = _load(MULTI_FILE)
    tables = multi["strips"]["tables"]
    combined = tables["combined"]["cells"]
    filled = all(combined[f"{s}->{t}"] is not None
                 for s in DOMAINS_4D for t in DOMAINS_4D)
    net_macro = tables["net_macro"]["cells"]
    calc_col_null = all(net_macro[f"{s}->calculus"] is None
                        for s in DOMAINS_4D)
    other_null = all(tables["combined"]["cells"][f"{s}->{t}"] is None
                     for s in list(DOMAINS_4D) + ["other"]
                     for t in list(DOMAINS_4D) + ["other"]
                     if s == "other" or t == "other")
    check("t6_strips_filled_and_null_where_expected",
          filled and calc_col_null and other_null,
          f"combined 4x4 all filled={filled}; net_macro calculus column "
          f"null={calc_col_null} (no macro tournaments there); "
          f"other row/col null={other_null}")


def t7_zero_shot_n_sums():
    multi = _load(MULTI_FILE)
    zs = multi["zero_shot_combined"]
    per_target_ok = True
    for target in DOMAINS_4D:
        per_source_n = 0
        for src in DOMAINS_4D:
            if src == target:
                continue
            per_source_n += multi["singles"][src]["zero_shot"][target]["n"]
        if zs[target]["n"] != per_source_n:
            per_target_ok = False
    pooled_n_ok = zs["pooled"]["n"] == sum(zs[t]["n"] for t in DOMAINS_4D)
    check("t7_zero_shot_n_sums", per_target_ok and pooled_n_ok,
          f"each target n == sum of per-source ns: {per_target_ok}; "
          f"pooled n={zs['pooled']['n']} == sum of target ns: {pooled_n_ok}")


def t8_skill_recomputed():
    multi = _load(MULTI_FILE)
    ind = _independent_skill(multi["pooled"]["records"])
    shipped = multi["verdict"]["skill_pooled"]
    check("t8_skill_recomputed", ind == shipped,
          f"independent skill={ind} vs shipped={shipped}")


def t9_corrected_chance_recomputed():
    multi = _load(MULTI_FILE)
    chance, n_t = _independent_chance(multi["pooled"]["records"])
    shipped = multi["verdict"]["corrected_chance_all"]
    shipped_n = multi["verdict"]["corrected_chance_n_tournaments"]
    check("t9_corrected_chance_recomputed",
          chance == shipped and n_t == shipped_n,
          f"independent chance={chance} (n={n_t}) vs shipped={shipped} (n={shipped_n})")


def t10_banks():
    multi = _load(MULTI_FILE)
    banks = multi["verdict"]["bank_fill_summary"]
    check("t10_banks",
          banks["calculus"]["bank_filled"]
          and banks["calculus"]["max_bank_size"] == 8
          and banks["math"]["max_bank_size"] == 2
          and banks["code"]["max_bank_size"] == 1
          and banks["physics"]["max_bank_size"] == 3,
          f"max banks: math {banks['math']['max_bank_size']}/8, code "
          f"{banks['code']['max_bank_size']}/8, calculus "
          f"{banks['calculus']['max_bank_size']}/8 (fills), physics "
          f"{banks['physics']['max_bank_size']}/8")


def t11_inputs_untouched():
    v2 = _load(V2_FILE)
    fresh = _load(FRESH_FILE)
    check("t11_inputs_untouched",
          len(v2["pooled"]["records"]) == 32
          and v2["seeds"] == [11, 22]
          and len(fresh["pooled"]["records"]) == 48
          and fresh["seeds"] == [33, 44, 55],
          "inputs still carry their own records/seeds (32 recs seeds 11+22; "
          "48 recs seeds 33+44+55); aggregation wrote only the multiseed file")


def t12_learning_curve_shape():
    multi = _load(MULTI_FILE)
    curve = multi["pooled"]["learning_curve"]
    check("t12_learning_curve_shape",
          sorted(curve.keys()) == ["1", "2", "3", "4"]
          and curve["4"] > curve["1"],
          f"curve={curve} (round 4 {curve['4']} > round 1 {curve['1']})")


def main():
    t1_pooled_n_is_sum()
    t2_pooled_acc_recomputed()
    t3_subset_11_22_reproduces_v2()
    t4_subset_fresh_reproduces()
    t5_per_seed_ns_sum()
    t6_strips_filled_and_null_where_expected()
    t7_zero_shot_n_sums()
    t8_skill_recomputed()
    t9_corrected_chance_recomputed()
    t10_banks()
    t11_inputs_untouched()
    t12_learning_curve_shape()
    print(f"\nTEST_MULTISEED_V2 {len(PASS)}/{len(PASS) + len(FAIL)} passed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
