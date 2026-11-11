#!/usr/bin/env python3
"""run_cross_domain_onenet: CLI runner for the ONE-NET hypothesis
test (Adrian's question, 2026-11-11: "maybe the micro and macro
nets are confused").

Usage:
  PYTHONHASHSEED=0 python3 run_cross_domain_onenet.py [--rounds 4]
      [--seeds 11,22,33,44,55] [--clean C1] [--family mixed]
      [--out cross_domain_onenet_results.json]

Same protocol as run_cross_domain_4d_loop_v2.py — pooled,
math-only, code-only, calculus-only, physics-only, seeds
11/22/33/44/55, 4 rounds each, the same v2 loops
(code_loop_v2, calc_loop_v2, phys_loop_v2, math shipped loop) —
with the SINGLE change that ONE net (OneNetPolicy, seed 11) does
all the predicting and all the training, instead of Net_micro +
Net_macro. The cycle is run_cycle_onenet (the shipped v2 cycle
called with the same policy object as both arguments; see
cross_domain_onenet.py for the equivalence proof). The output JSON
has the same shape as cross_domain_4d_loop_v2_results.json plus
per_seed, single_net_type_split, and a verification block, so the
numbers compare directly against the five-seed two-net baseline
(multiseed v2: pooled 0.4609, margin +0.0065, skill +0.0076).

VERDICT (pre-registered, same bar as the v1 loop, v2 loop, and
market runs): REAL iff the pooled overall accuracy beats the
corrected chance (mean 1/k over ALL tournaments) by more than
0.15 AND the pooled skill (k>=2) is positive. Otherwise NULL.
THE FOUR QUESTIONS (answered in the verdict evidence, with
numbers, whichever way they fall):
  (1) does one net beat the two-net combined (pooled/margin/skill)?
  (2) does it fix the physics lean anti-prediction
      (physics macro skill -0.2692 -> ?)?
  (3) does it fix the math lean confusion
      (math macro skill +0.0667 -> ?)?
  (4) does it change the calculus zero-shot (0.1833 -> ?)?

No existing file is overwritten: the one-net results live in
cross_domain_onenet_results.json only.
"""
import argparse
import json
import os
import random
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from cross_domain_4d import DOMAINS_4D
from cross_domain_net import (BASELINE_CODE_HEURISTIC_ACC,
                              BASELINE_MATH_MULTI_NET_ACC, CHANCE_ACC)
from cross_domain_onenet import (ONENET_SEED, OneNetPolicy,
                                 run_cycle_onenet,
                                 single_net_type_split,
                                 verify_single_net_records)
from cross_domain_pricefeat import PRICE_FEATURE_NAMES  # noqa: F401
from pf_metrics import skill
from run_cross_domain_4d import (_corrected_chance_all,
                                 _feature_diagnostics, _serialize_record,
                                 _skill_summary, _summarize,
                                 build_strips_4d)
from run_cross_domain_4d_loop_v2 import (_bank_fill_summary,
                                         _lean_profit_summary)
from run_cross_domain_net import _learning_curve
from run_design_b import build_probes
from run_engine_e import build_calc7
from run_engine_p import build_phys7
from run_multiseed_v2 import pooled_numbers

# Five-seed TWO-NET baseline (multiseed v2,
# cross_domain_4d_loop_v2_multiseed_results.json) — the numbers the
# one net has to beat.
TWONET = {"pooled": 0.4609, "pooled_n": 128, "chance": 0.4544,
          "margin": 0.0065, "skill": 0.0076, "skill_se": 0.0456,
          "math": 0.3846, "code": 0.7333, "calculus": 0.25,
          "physics": 0.4359, "math_macro_skill": 0.0667,
          "physics_macro_skill": -0.2692, "physics_micro": 0.35,
          "physics_macro_net": 0.5789,
          "zeroshot_pooled": 0.4035, "zeroshot_math": 0.282,
          "zeroshot_code": 0.7556, "zeroshot_calculus": 0.1833,
          "zeroshot_physics": 0.3932,
          "bank_max": {"math": 2, "code": 1, "calculus": 8,
                       "physics": 3},
          "verdict": "NULL",
          "strips_combined": {
              "math": [0.385, 0.8, 0.1, 0.487],
              "code": [0.333, 0.733, 0.2, 0.333],
              "calculus": [0.256, 0.767, 0.15, 0.359],
              "physics": [0.256, 0.7, 0.25, 0.385]}}
# 4-domain v1 LOOP numbers (cross_domain_4d_loop_results.json).
LOOP_POOLED_OVERALL = 0.5227
LOOP_POOLED_MATH = 0.375
LOOP_POOLED_CODE = 0.9167
LOOP_POOLED_CALCULUS = 0.25
LOOP_POOLED_PHYSICS = 0.5
LOOP_CORRECTED_CHANCE = 0.4205
LOOP_SKILL_POOLED = 0.1154
LOOP_MATH_MACRO_SKILL = 0.0417
LOOP_PHYSICS_SKILL = 0.1667
LOOP_ZEROSHOT_POOLED = 0.5417
LOOP_VERDICT = "NULL"
# 4-domain MARKET numbers (cross_domain_4d_market_results.json).
MKT_POOLED_OVERALL = 0.5938
MKT_CORRECTED_CHANCE = 0.4349
MKT_SKILL_POOLED = 0.1723
MKT_MATH_MACRO_SKILL = -0.2292
MKT_PHYSICS_SKILL = 0.125
MKT_ZEROSHOT_POOLED = 0.5677
MKT_VERDICT = "REAL"
CORRECTED_CHANCE_PRIOR = 0.475


def _run_cycle(seeds, rounds, clean, family, label, train,
               train_domains):
    """Run the 4-domain v2 loop cycle with ONE net for each seed;
    return raw records. One fresh net per _run_cycle call (pooled
    gets its own; each singles run gets its own, carried from its
    trained phase into its zero-shot phase — mirroring the v2
    runner, where both nets carried over the same way)."""
    policy = OneNetPolicy(seed=ONENET_SEED)
    all_records = []
    for seed in seeds:
        t0 = time.time()
        probes = build_probes()
        calc_probes = build_calc7()
        phys_probes, phys_expected = build_phys7()
        recs = run_cycle_onenet(
            policy, probes, calc_probes, phys_probes, phys_expected,
            random.Random(seed), random.Random(seed),
            random.Random(seed), random.Random(seed),
            rounds=rounds, label=label, clean=clean, family=family,
            seed=seed, train=train, train_domains=train_domains)
        all_records.extend(recs)
        print(f"  {label} s{seed}: {len(recs)} records "
              f"({round(time.time() - t0, 1)}s)", flush=True)
    return all_records, policy


def _run_pooled(seeds, rounds, clean, family, verbose=True):
    """Pooled: one fresh net, interleaved 4-domain loop training."""
    recs, policy = _run_cycle(seeds, rounds, clean, family, "pooled",
                              train=True, train_domains=None)
    if verbose:
        for rec in recs:
            print(f"  pooled s{rec['seed']} r{rec['round']} {rec['domain']}: "
                  f"fat {rec['fat_eval']['size']} -> "
                  f"lean {rec['lean_eval']['size']} "
                  f"gate={rec['lean_eval']['gate_pass']} "
                  f"micro_acc={rec['micro']['accuracy']} "
                  f"macro_acc={rec['macro']['accuracy'] if rec['macro'] else None} "
                  f"lean_profit={rec.get('lean_profit')} "
                  f"via={rec['loop']['advanced_via']} "
                  f"bank={rec['loop']['loop_bank_size']}", flush=True)
    return recs, policy


def _transfer_run(seeds, rounds, clean, family, train_domains):
    """One fresh net; train only on train_domains; evaluate the
    other domains zero-shot (tournaments run, no training) with
    the SAME (now trained) net — mirroring the v2 runner."""
    policy = OneNetPolicy(seed=ONENET_SEED)
    trained_recs = []
    for seed in seeds:
        probes = build_probes()
        calc_probes = build_calc7()
        phys_probes, phys_expected = build_phys7()
        recs = run_cycle_onenet(
            policy, probes, calc_probes, phys_probes, phys_expected,
            random.Random(seed), random.Random(seed),
            random.Random(seed), random.Random(seed),
            rounds=rounds, label="transfer", clean=clean,
            family=family, seed=seed, train=True,
            train_domains=train_domains)
        trained_recs.extend(recs)
    trained_recs = [r for r in trained_recs
                    if r["domain"] in train_domains]
    zero_recs = []
    for seed in seeds:
        probes = build_probes()
        calc_probes = build_calc7()
        phys_probes, phys_expected = build_phys7()
        recs = run_cycle_onenet(
            policy, probes, calc_probes, phys_probes, phys_expected,
            random.Random(seed), random.Random(seed),
            random.Random(seed), random.Random(seed),
            rounds=rounds, label="zeroshot", clean=clean,
            family=family, seed=seed, train=False,
            train_domains=None)
        zero_recs.extend(recs)
    zero_recs = [r for r in zero_recs
                 if r["domain"] not in train_domains]
    trained_ser = [_serialize_record(r) for r in trained_recs]
    zero_ser = [_serialize_record(r) for r in zero_recs]
    for raw, ser in zip(trained_recs, trained_ser):
        ser["market_snapshot"] = raw.get("market_snapshot")
        ser["bank_snapshot"] = raw.get("bank_snapshot")
        ser["loop"] = raw.get("loop")
    for raw, ser in zip(zero_recs, zero_ser):
        ser["market_snapshot"] = raw.get("market_snapshot")
        ser["bank_snapshot"] = raw.get("bank_snapshot")
        ser["loop"] = raw.get("loop")
    return {
        "train_domains": sorted(train_domains),
        "trained": _summarize(trained_ser),
        "trained_records": trained_ser,
        "zero_shot": _summarize(zero_ser),
        "zero_shot_records": zero_ser,
        "summary": {"trained": _summarize(trained_ser),
                    "zero_shot": _summarize(zero_ser)},
        "_trained_raw": trained_recs,
        "_zero_shot_raw": zero_recs,
        "_policy_n_updates": policy.n_updates,
    }


def _verdict(pooled_summary, pooled_raw, pooled_ser, singles,
             type_split, zero_shot_combined):
    """REAL or NULL, pre-registered bar (same as the v2 loop run),
    plus the four one-net questions answered with numbers."""
    evidence = []
    pooled_overall = pooled_summary["pooled"]["accuracy"]
    corr_chance, n_t = _corrected_chance_all(pooled_raw)
    sk = _skill_summary(pooled_raw)["all"]
    sk_by_domain = _skill_summary(pooled_raw)
    evidence.append(
        f"ONE NET pooled overall acc {pooled_overall} "
        f"(n={pooled_summary['pooled']['n']}) vs two-net five-seed "
        f"{TWONET['pooled']} (n={TWONET['pooled_n']}), v1 loop "
        f"{LOOP_POOLED_OVERALL}, market {MKT_POOLED_OVERALL}; "
        f"per-domain pooled: "
        + ", ".join(f"{d} {pooled_summary[d]['accuracy']}"
                    for d in DOMAINS_4D)
        + f" (two-net: math {TWONET['math']}, code {TWONET['code']}, "
        f"calculus {TWONET['calculus']}, physics {TWONET['physics']})")
    margin = (round(pooled_overall - corr_chance, 4)
              if pooled_overall is not None and corr_chance is not None
              else None)
    evidence.append(
        f"corrected chance (mean 1/k over all {n_t} pooled "
        f"tournaments) {corr_chance} vs two-net {TWONET['chance']}; "
        f"raw margin over corrected chance {margin} (bar: +0.15; "
        f"two-net margin {TWONET['margin']})")
    evidence.append(
        f"pooled SKILL (acc - mean 1/k, k>=2 only; 0 = chance): "
        f"{sk['skill']} (acc {sk['acc']} vs chance {sk['chance']}, "
        f"n={sk['n']}, se={sk['se']}) vs two-net skill "
        f"{TWONET['skill']} (se {TWONET['skill_se']}), v1 loop skill "
        f"{LOOP_SKILL_POOLED}, market skill {MKT_SKILL_POOLED}")
    evidence.append(
        f"Q1 does one net beat two-net: pooled "
        f"{pooled_overall} vs {TWONET['pooled']} "
        f"(delta {round(pooled_overall - TWONET['pooled'], 4)}), margin "
        f"{margin} vs {TWONET['margin']} "
        f"(delta {round(margin - TWONET['margin'], 4)}), skill "
        f"{sk['skill']} vs {TWONET['skill']} "
        f"(delta {round(sk['skill'] - TWONET['skill'], 4)})")
    evidence.append(
        f"Q2 physics lean: physics macro skill "
        f"{sk_by_domain['physics_macro']['skill']} "
        f"(acc {sk_by_domain['physics_macro']['acc']} vs chance "
        f"{sk_by_domain['physics_macro']['chance']}, "
        f"n={sk_by_domain['physics_macro']['n']}) vs two-net "
        f"{TWONET['physics_macro_skill']}; physics micro skill "
        f"{sk_by_domain['physics_micro']['skill']}; physics micro acc "
        f"{pooled_summary['physics']['micro_accuracy']} vs two-net "
        f"net_micro_on_micro {TWONET['physics_micro']}; one-net macro "
        f"acc {pooled_summary['physics']['macro_accuracy']} vs "
        f"two-net net_macro_on_macro {TWONET['physics_macro_net']}")
    evidence.append(
        f"Q3 math lean: math macro skill "
        f"{sk_by_domain['math_macro']['skill']} "
        f"(acc {sk_by_domain['math_macro']['acc']} vs chance "
        f"{sk_by_domain['math_macro']['chance']}, "
        f"n={sk_by_domain['math_macro']['n']}) vs two-net "
        f"{TWONET['math_macro_skill']}; math micro skill "
        f"{sk_by_domain['math_micro']['skill']}; math skill "
        f"{sk_by_domain['math']['skill']}; physics skill "
        f"{sk_by_domain['physics']['skill']} vs two-net physics "
        f"skill (from multiseed: -0.0657)")
    evidence.append(
        f"single-net accuracy split by tournament type (the "
        f"dissociation question — one net, both types): pooled micro "
        f"{type_split['pooled']['micro']} (n={type_split['pooled']['n_micro']}) "
        f"vs macro {type_split['pooled']['macro']} "
        f"(n={type_split['pooled']['n_macro']}); per domain: "
        + "; ".join(f"{d} micro {type_split[d]['micro']} "
                    f"(n={type_split[d]['n_micro']}) / macro "
                    f"{type_split[d]['macro']} (n={type_split[d]['n_macro']})"
                    for d in DOMAINS_4D))
    profits = _lean_profit_summary(pooled_raw)
    evidence.append(
        f"lean profits (diagnostic — the loop's own profit signal): "
        + "; ".join(f"{d} mean {profits[d]['mean_lean_profit']} "
                    f"(avg_cost {profits[d]['mean_lean_avg_cost']}, "
                    f"n={profits[d]['n']}, "
                    f"all_negative={profits[d]['all_negative']})"
                    for d in DOMAINS_4D))
    banks = _bank_fill_summary(pooled_raw)
    evidence.append(
        "bank fill (loop banks, cap 8, end of pooled run): "
        + "; ".join(f"{d} max {banks[d]['max_bank_size']}/8 "
                    f"(filled={banks[d]['bank_filled']}, "
                    f"crunch-banked {banks[d]['crunch_banked_rounds']} rounds, "
                    f"via {banks[d]['advanced_via']})"
                    for d in DOMAINS_4D)
        + f" (two-net max: math {TWONET['bank_max']['math']}, code "
        f"{TWONET['bank_max']['code']}, calculus "
        f"{TWONET['bank_max']['calculus']}, physics "
        f"{TWONET['bank_max']['physics']})")
    for target in DOMAINS_4D:
        zs = zero_shot_combined[target]
        evidence.append(
            f"zero-shot COMBINED -> {target}: {zs['accuracy']} "
            f"(n={zs['n']}, per source {zs['per_source']}) vs two-net "
            f"{TWONET['zeroshot_' + target]}")
    evidence.append(
        f"Q4 calculus zero-shot: {zero_shot_combined['calculus']['accuracy']} "
        f"vs two-net {TWONET['zeroshot_calculus']}; zero-shot pooled: "
        f"{zero_shot_combined['pooled']['accuracy']} "
        f"(n={zero_shot_combined['pooled']['n']}) vs two-net "
        f"{TWONET['zeroshot_pooled']}, v1 loop {LOOP_ZEROSHOT_POOLED}, "
        f"market {MKT_ZEROSHOT_POOLED}")
    diag = _feature_diagnostics(pooled_ser)
    evidence.append(
        f"feature diagnostics (pooled champions): {json.dumps(diag)}")
    real = False
    if (pooled_overall is not None and corr_chance is not None
            and pooled_overall > corr_chance + 0.15
            and sk["skill"] is not None and sk["skill"] > 0):
        real = True
        evidence.append(
            "pooled overall beats corrected chance by >0.15 AND pooled "
            "skill is positive — the ONE NET flips the combined to "
            "REAL where the two-net five-seed run stayed NULL")
    else:
        evidence.append(
            "pooled overall does NOT beat corrected chance by >0.15 with "
            "positive skill — the ONE NET stays NULL, same as the "
            "two-net five-seed run; collapsing the nets does not flip it")
    return {"verdict": "REAL" if real else "NULL", "evidence": evidence,
            "feature_diagnostics": diag,
            "corrected_chance_all": corr_chance,
            "corrected_chance_n_tournaments": n_t,
            "skill_pooled": sk,
            "skill_by_domain": sk_by_domain,
            "lean_profit_summary": profits,
            "bank_fill_summary": banks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22,33,44,55")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="cross_domain_onenet_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rounds = args.rounds

    print(f"== pooled ONE NET (math+code+calculus+physics training, "
          f"SHIPPED LOOPS v2), seeds {seeds}, {rounds} rounds ==",
          flush=True)
    pooled_recs, pooled_policy = _run_pooled(seeds, rounds, args.clean,
                                             args.family)
    pooled_ser = [_serialize_record(r) for r in pooled_recs]
    for raw, ser in zip(pooled_recs, pooled_ser):
        ser["market_snapshot"] = raw.get("market_snapshot")
        ser["bank_snapshot"] = raw.get("bank_snapshot")
        ser["loop"] = raw.get("loop")
    pooled_summary = _summarize(pooled_ser)
    pooled_curve = _learning_curve(pooled_ser)
    pooled_skill = _skill_summary(pooled_recs)
    pooled_ver = verify_single_net_records(pooled_recs)
    print("pooled summary:", json.dumps(pooled_summary), flush=True)
    print("pooled skill:", json.dumps(pooled_skill), flush=True)
    print("pooled learning curve (acc by round):",
          json.dumps(pooled_curve), flush=True)
    print("pooled one-net verification:", json.dumps(pooled_ver), flush=True)
    assert pooled_ver["failures"] == [], pooled_ver["failures"]
    type_split = single_net_type_split(pooled_ser)
    print("single-net type split:", json.dumps(type_split), flush=True)

    singles = {}
    for domain in DOMAINS_4D:
        print(f"== {domain}-only training, other three zero-shot "
              f"(ONE NET, SHIPPED LOOPS v2) ==", flush=True)
        run = _transfer_run(seeds, rounds, args.clean, args.family,
                            train_domains={domain})
        singles[domain] = run
        print(f"{domain}-only summary:", json.dumps(run["summary"]),
              flush=True)
        v_tr = verify_single_net_records(run["_trained_raw"])
        v_zs = verify_single_net_records(run["_zero_shot_raw"])
        print(f"  {domain} verification trained {v_tr} zero-shot {v_zs}",
              flush=True)
        assert v_tr["failures"] == [] and v_zs["failures"] == []

    zero_shot_combined = {}
    for target in DOMAINS_4D:
        accs = []
        ns = []
        for src in DOMAINS_4D:
            if src == target:
                continue
            a = singles[src]["zero_shot"][target]["accuracy"]
            if a is not None:
                accs.append(a)
                ns.append(singles[src]["zero_shot"][target]["n"])
        zero_shot_combined[target] = {
            "accuracy": round(sum(accs) / len(accs), 4) if accs else None,
            "n": sum(ns),
            "per_source": {src: singles[src]["zero_shot"][target]["accuracy"]
                           for src in DOMAINS_4D if src != target},
        }
    zero_shot_all = [v["accuracy"] for v in zero_shot_combined.values()
                     if v["accuracy"] is not None]
    zero_shot_combined["pooled"] = {
        "accuracy": round(sum(zero_shot_all) / len(zero_shot_all), 4)
                    if zero_shot_all else None,
        "n": sum(v["n"] for v in zero_shot_combined.values()
                 if isinstance(v, dict) and "n" in v),
    }

    verdict = _verdict(pooled_summary, pooled_recs, pooled_ser, singles,
                       type_split, zero_shot_combined)
    print("VERDICT:", verdict["verdict"], flush=True)
    for line in verdict["evidence"]:
        print("  -", line, flush=True)

    per_seed = {}
    for seed in seeds:
        rs = [r for r in pooled_ser if r["seed"] == seed]
        per_seed[str(seed)] = pooled_numbers(rs)
    print("== per-seed pooled ==", flush=True)
    for seed, nums in per_seed.items():
        print(f"  s{seed}: acc {nums['accuracy']} (n={nums['n']}) "
              f"margin {nums['margin']} skill {nums['skill']['skill']}",
              flush=True)

    singles_out = {}
    for domain, run in singles.items():
        singles_out[domain] = {k: v for k, v in run.items()
                               if not k.startswith("_")}
    out = {
        "signal": "shipped_loops_4d_v2_onenet",
        "architecture": "one_net",
        "net": {
            "policy": "PriceFeatCrossDomainPolicy (imported, 17-dim "
                      "input: 16 features + yardstick bit)",
            "seed": ONENET_SEED,
            "training_rule": "shipped binary REINFORCE (reward 1 if "
                             "greedy pick is measured-best else 0, "
                             "baseline FIXED at chance 1/3, two "
                             "updates per record — fat head vs "
                             "measured_best_fat, lean head vs "
                             "measured_best_lean); NOT the Issue-1 "
                             "cross-entropy fix (adoption pending, "
                             "and switching learner + architecture "
                             "at once would confound the test)",
            "routing": "none — the single net scores BOTH tournament "
                       "types; the Issue-1 own-net routing is "
                       "vacuous for one net",
            "averaging": "none — combined IS the single net's scores",
            "synergy_bonus": "none in the pure tournament; the "
                             "reused v2 cycle still adds +0.10 to "
                             "the top candidate, proved "
                             "winner-neutral (see verification)",
        },
        "rounds": rounds, "seeds": seeds,
        "clean": args.clean, "family": args.family,
        "domains": list(DOMAINS_4D),
        "baselines": {
            "math_multi_net_acc": BASELINE_MATH_MULTI_NET_ACC,
            "code_heuristic_acc": BASELINE_CODE_HEURISTIC_ACC,
            "chance_acc": CHANCE_ACC,
            "corrected_chance_prior": CORRECTED_CHANCE_PRIOR,
        },
        "comparison": {
            "twonet_5seed_multiseed_v2": TWONET,
            "loop_4d_v1": {
                "pooled_overall": LOOP_POOLED_OVERALL,
                "pooled_math": LOOP_POOLED_MATH,
                "pooled_code": LOOP_POOLED_CODE,
                "pooled_calculus": LOOP_POOLED_CALCULUS,
                "pooled_physics": LOOP_POOLED_PHYSICS,
                "corrected_chance": LOOP_CORRECTED_CHANCE,
                "skill_pooled": LOOP_SKILL_POOLED,
                "math_macro_skill": LOOP_MATH_MACRO_SKILL,
                "physics_skill": LOOP_PHYSICS_SKILL,
                "zeroshot_pooled": LOOP_ZEROSHOT_POOLED,
                "verdict": LOOP_VERDICT,
            },
            "market_4d": {
                "pooled_overall": MKT_POOLED_OVERALL,
                "corrected_chance": MKT_CORRECTED_CHANCE,
                "skill_pooled": MKT_SKILL_POOLED,
                "math_macro_skill": MKT_MATH_MACRO_SKILL,
                "physics_skill": MKT_PHYSICS_SKILL,
                "zeroshot_pooled": MKT_ZEROSHOT_POOLED,
                "verdict": MKT_VERDICT,
            },
        },
        "pooled": {"records": pooled_ser, "summary": pooled_summary,
                   "learning_curve": pooled_curve,
                   "skill": pooled_skill,
                   "corrected_chance_all": verdict["corrected_chance_all"],
                   "feature_diagnostics": verdict["feature_diagnostics"]},
        "per_seed": per_seed,
        "singles": singles_out,
        "zero_shot_combined": zero_shot_combined,
        "single_net_type_split": type_split,
        "verification": {
            "pooled": pooled_ver,
            "note": "every tournament re-proved as one net: pred "
                    "slots identical, combined == single-net scores, "
                    "winner == single-net top pick, accuracy == "
                    "single-net top-pick accuracy",
        },
        "verdict": verdict,
    }
    strips = build_strips_4d(out)
    strips["source"] = "cross_domain_onenet_results.json"
    # Relabel the strips tables: the builder's titles describe the
    # two-net system (average of both nets + synergy). The cells
    # are the same shape, but the net_micro/net_macro tables are
    # the single net on each tournament type by construction.
    strips["tables"]["combined"]["title"] = \
        "COMBINED prediction (ONE NET — single net, no averaging, no synergy)"
    strips["tables"]["net_micro"]["title"] = \
        "One net on micro (fat) tournaments"
    strips["tables"]["net_macro"]["title"] = \
        "One net on macro (lean) tournaments"
    out["strips"] = strips
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)

    for name, t in strips["tables"].items():
        print(f"== strips {name} ==", flush=True)
        for s in list(DOMAINS_4D) + ["other"]:
            row = []
            for c in list(DOMAINS_4D) + ["other"]:
                cell = t["cells"][f"{s}->{c}"]
                row.append("no data" if cell is None
                           else f"{cell['accuracy']:.3f}")
            print(f"  {s} -> {row}", flush=True)
    return out


if __name__ == "__main__":
    main()
