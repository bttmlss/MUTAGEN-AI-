#!/usr/bin/env python3
"""run_cross_domain_4d_loop_v2: CLI runner for the four-domain
cross-domain net test with every engine running its OWN SHIPPED
LOOP, v2 (cross_domain_4d_loop_v2.py).

Usage:
  PYTHONHASHSEED=0 python3 run_cross_domain_4d_loop_v2.py [--rounds 4]
      [--seeds 11,22] [--clean C1] [--family mixed]
      [--out cross_domain_4d_loop_v2_results.json]

Same protocol as run_cross_domain_4d_loop.py — pooled, math-only,
code-only, calculus-only, physics-only, seeds 11 and 22, 4 rounds
each — with the single change that code, calculus and physics run
their v2 loops (math keeps its v1 shipped loop), and the net
predicts the loop's top-3 shortlist per phase (see
cross_domain_4d_loop_v2.py). Writes a JSON with the same shape as
cross_domain_4d_loop_results.json, plus a comparison block against
BOTH the v1 4-domain LOOP numbers (pooled overall 0.5227, verdict
NULL, corrected chance 0.4205, skill +0.1154) and the 4-domain
MARKET numbers (pooled overall 0.5938, verdict REAL-by-one,
corrected chance 0.4349, skill +0.1723), and the 4x4 strips tables
embedded under "strips".

The shared cross_domain_strips.json is deliberately NOT updated:
it belongs to the no-marketplace baseline run. The v2 loop strips
live in this run's own results JSON. cross_domain_4d_loop_results.json
and cross_domain_4d_market_results.json are NOT overwritten.

PRE-REGISTERED COUNTS (the v2 loops' honest shape, not a
surprise): pooled n is AT MOST 56, not 64 — calculus contributes
micro-only tournaments (8 per seed-pair; its macro gate is still
0/12 standalone, so macro accuracy is None), while physics now
contributes micro+macro (16: FIX 4 gives it a lean gate of 12/12
standalone). Code is the thin end: its standalone lean gate is
5/12 and a fully-leaned base contributes nothing, so code loses
tournaments the same way it did in v1 (12 of 16 there). Zero-shot
combined n is 48 for math targets, up to 48 for code/physics
targets, and 24 for calculus targets, for the same reason.

VERDICT (pre-registered before the run, same bar as the v1 loop
and market runs): REAL iff the pooled overall accuracy beats the
corrected chance (mean 1/k over ALL tournaments, k=1 counting as
1.0) by more than 0.15 AND the pooled skill (k>=2 tournaments) is
positive. Otherwise NULL. THE QUESTION: do the v2 fixes flip the
4-domain combined back to REAL (and past REAL-by-one to something
sturdier), do the banks fill, and does math lean stay positive?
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
from cross_domain_4d_loop_v2 import (LoopFourDomainPolicy,
                                     run_cross_domain_4d_loop_cycle)
from cross_domain_net import (BASELINE_CODE_HEURISTIC_ACC,
                              BASELINE_MATH_MULTI_NET_ACC, CHANCE_ACC)
from cross_domain_pricefeat import PRICE_FEATURE_NAMES
from pf_metrics import skill
from run_cross_domain_4d import (_corrected_chance_all,
                                 _feature_diagnostics, _serialize_record,
                                 _skill_summary, _summarize,
                                 build_strips_4d)
from run_cross_domain_net import _learning_curve
from run_design_b import build_probes
from run_engine_e import build_calc7
from run_engine_p import build_phys7

# 4-domain MARKET numbers being compared against (shipped,
# cross_domain_4d_market_results.json).
MKT_POOLED_OVERALL = 0.5938
MKT_POOLED_MATH = 0.5625
MKT_POOLED_CODE = 0.8125
MKT_POOLED_CALCULUS = 0.4375
MKT_POOLED_PHYSICS = 0.5625
MKT_CORRECTED_CHANCE = 0.4349
MKT_SKILL_POOLED = 0.1723
MKT_SKILL_MATH = -0.1061
MKT_MATH_MACRO_SKILL = -0.2292
MKT_PHYSICS_SKILL = 0.125
MKT_ZEROSHOT_MATH = 0.5208
MKT_ZEROSHOT_CODE = 0.7708
MKT_ZEROSHOT_CALCULUS = 0.4375
MKT_ZEROSHOT_PHYSICS = 0.5417
MKT_ZEROSHOT_POOLED = 0.5677
MKT_VERDICT = "REAL"
# 4-domain v1 LOOP numbers being compared against (shipped,
# cross_domain_4d_loop_results.json).
LOOP_POOLED_OVERALL = 0.5227
LOOP_POOLED_MATH = 0.375
LOOP_POOLED_CODE = 0.9167
LOOP_POOLED_CALCULUS = 0.25
LOOP_POOLED_PHYSICS = 0.5
LOOP_POOLED_N = 44
LOOP_CORRECTED_CHANCE = 0.4205
LOOP_SKILL_POOLED = 0.1154
LOOP_SKILL_MATH = 0.0
LOOP_MATH_MACRO_SKILL = 0.0417
LOOP_PHYSICS_SKILL = 0.1667
LOOP_ZEROSHOT_MATH = 0.2917
LOOP_ZEROSHOT_CODE = 0.9167
LOOP_ZEROSHOT_CALCULUS = 0.5
LOOP_ZEROSHOT_PHYSICS = 0.4583
LOOP_ZEROSHOT_POOLED = 0.5417
LOOP_VERDICT = "NULL"
LOOP_BANK_MAX = {"math": 1, "code": 0, "calculus": 0, "physics": 0}
CORRECTED_CHANCE_PRIOR = 0.475


def _run_cycle(policy_micro, policy_macro, seeds, rounds, clean, family,
               label, train, train_domains):
    """Run the 4-domain loop cycle for each seed; return raw records."""
    all_records = []
    for seed in seeds:
        t0 = time.time()
        probes = build_probes()
        calc_probes = build_calc7()
        phys_probes, phys_expected = build_phys7()
        recs = run_cross_domain_4d_loop_cycle(
            policy_micro, policy_macro, probes, calc_probes,
            phys_probes, phys_expected,
            random.Random(seed), random.Random(seed),
            random.Random(seed), random.Random(seed),
            rounds=rounds, label=label, clean=clean, family=family,
            seed=seed, train=train, train_domains=train_domains)
        all_records.extend(recs)
        print(f"  {label} s{seed}: {len(recs)} records "
              f"({round(time.time() - t0, 1)}s)", flush=True)
    return all_records


def _run_pooled(seeds, rounds, clean, family, verbose=True):
    """Pooled: fresh policies, interleaved 4-domain loop training."""
    policy_micro = LoopFourDomainPolicy(seed=11)
    policy_macro = LoopFourDomainPolicy(seed=22)
    recs = _run_cycle(policy_micro, policy_macro, seeds, rounds,
                      clean, family, "pooled", train=True,
                      train_domains=None)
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
                  f"bank={rec['loop']['loop_bank_size']} "
                  f"agree={rec['micro']['agreement']}", flush=True)
    return recs


def _transfer_run(seeds, rounds, clean, family, train_domains):
    """Fresh policies; train only on train_domains; evaluate the
    other domains zero-shot (tournaments run, no training)."""
    policy_micro = LoopFourDomainPolicy(seed=11)
    policy_macro = LoopFourDomainPolicy(seed=22)
    trained_recs = _run_cycle(policy_micro, policy_macro, seeds, rounds,
                              clean, family, "transfer", train=True,
                              train_domains=train_domains)
    trained_recs = [r for r in trained_recs if r["domain"] in train_domains]
    zero_recs = _run_cycle(policy_micro, policy_macro, seeds, rounds,
                           clean, family, "zeroshot", train=False,
                           train_domains=None)
    zero_recs = [r for r in zero_recs if r["domain"] not in train_domains]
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
    }


def _lean_profit_summary(raw_records):
    """Mean lean profit / avg_cost per domain over the pooled raw
    records (the loop's own profit signal; None where the macro
    phase has no champion — calculus/physics throughout)."""
    out = {}
    for d in DOMAINS_4D:
        profits = [r["lean_profit"] for r in raw_records
                   if r["domain"] == d and r.get("lean_profit") is not None]
        costs = [r["lean_avg_cost"] for r in raw_records
                 if r["domain"] == d and r.get("lean_avg_cost") is not None]
        out[d] = {
            "mean_lean_profit": (round(sum(profits) / len(profits), 4)
                                 if profits else None),
            "mean_lean_avg_cost": (round(sum(costs) / len(costs), 4)
                                   if costs else None),
            "n": len(profits),
            "all_negative": all(p < 0 for p in profits) if profits else None,
        }
    return out


def _bank_fill_summary(raw_records):
    """Per-domain, per-seed bank fill at the END of the pooled run
    (last round's loop_bank_size), plus the loop's own bank
    diagnostics: advance counts and crunch outcomes."""
    out = {}
    for d in DOMAINS_4D:
        per_seed = {}
        for seed in sorted({r["seed"] for r in raw_records
                            if r["domain"] == d}):
            rs = [r for r in raw_records
                  if r["domain"] == d and r["seed"] == seed]
            last = rs[-1]
            per_seed[str(seed)] = {
                "loop_bank_size": last["loop"]["loop_bank_size"],
                "loop_bank": last["loop"]["loop_bank"],
                "simplify_banked": last["loop"].get("simplify_banked"),
            }
        vias = {}
        for r in raw_records:
            if r["domain"] == d:
                vias[r["loop"]["advanced_via"]] = \
                    vias.get(r["loop"]["advanced_via"], 0) + 1
        crunch_names = sum(
            1 for r in raw_records
            if r["domain"] == d and r["loop"]["crunch"].get("name"))
        crunch_reasons = {}
        for r in raw_records:
            if r["domain"] == d:
                reason = r["loop"]["crunch"].get("reason") or "banked"
                crunch_reasons[reason] = crunch_reasons.get(reason, 0) + 1
        out[d] = {
            "per_seed": per_seed,
            "bank_filled": any(v["loop_bank_size"] >= 8
                               for v in per_seed.values()),
            "max_bank_size": max((v["loop_bank_size"]
                                  for v in per_seed.values()), default=0),
            "advanced_via": vias,
            "crunch_banked_rounds": crunch_names,
            "crunch_reasons": crunch_reasons,
        }
    return out


def _verdict(pooled_summary, pooled_raw, pooled_ser, singles):
    """REAL or NULL, pre-registered bar: pooled overall accuracy
    beats the CORRECTED chance (mean 1/k over all tournaments) by
    more than 0.15 AND the pooled skill (k>=2) is positive.
    Evidence reports BOTH raw accuracy vs corrected chance AND the
    skill metric, plus the comparison against the 4-domain MARKET
    numbers, the per-net dissociation, and the bank-fill status."""
    evidence = []
    pooled_overall = pooled_summary["pooled"]["accuracy"]
    corr_chance, n_t = _corrected_chance_all(pooled_raw)
    sk = _skill_summary(pooled_raw)["all"]
    sk_by_domain = _skill_summary(pooled_raw)
    evidence.append(
        f"pooled overall acc {pooled_overall} (n={pooled_summary['pooled']['n']}) "
        f"vs v1 LOOP {LOOP_POOLED_OVERALL} (n={LOOP_POOLED_N}) and "
        f"4-domain MARKET {MKT_POOLED_OVERALL}; per-domain pooled: "
        + ", ".join(f"{d} {pooled_summary[d]['accuracy']}"
                    for d in DOMAINS_4D)
        + f" (v1 loop: math {LOOP_POOLED_MATH}, code {LOOP_POOLED_CODE}, "
        f"calculus {LOOP_POOLED_CALCULUS}, physics {LOOP_POOLED_PHYSICS}; "
        f"market: math {MKT_POOLED_MATH}, code {MKT_POOLED_CODE}, "
        f"calculus {MKT_POOLED_CALCULUS}, physics {MKT_POOLED_PHYSICS})")
    evidence.append(
        f"corrected chance (mean 1/k over all {n_t} pooled tournaments) "
        f"{corr_chance} vs v1 loop {LOOP_CORRECTED_CHANCE} and market "
        f"{MKT_CORRECTED_CHANCE} and naive chance {CHANCE_ACC}; raw margin "
        f"over corrected chance "
        f"{round(pooled_overall - corr_chance, 4) if pooled_overall is not None and corr_chance is not None else None} "
        f"(bar: +0.15; v1 loop margin "
        f"{round(LOOP_POOLED_OVERALL - LOOP_CORRECTED_CHANCE, 4)}, market margin "
        f"{round(MKT_POOLED_OVERALL - MKT_CORRECTED_CHANCE, 4)})")
    evidence.append(
        f"pooled SKILL (acc - mean 1/k, k>=2 only; 0 = chance): "
        f"{sk['skill']} (acc {sk['acc']} vs chance {sk['chance']}, "
        f"n={sk['n']}, se={sk['se']}) vs v1 loop skill {LOOP_SKILL_POOLED} "
        f"and market skill {MKT_SKILL_POOLED}")
    evidence.append(
        f"math macro skill (the lean direction conflict): "
        f"{sk_by_domain['math_macro']['skill']} "
        f"(acc {sk_by_domain['math_macro']['acc']} vs chance "
        f"{sk_by_domain['math_macro']['chance']}, n={sk_by_domain['math_macro']['n']}) "
        f"vs v1 loop {LOOP_MATH_MACRO_SKILL} and market {MKT_MATH_MACRO_SKILL}; "
        f"math skill {sk_by_domain['math']['skill']} vs v1 loop {LOOP_SKILL_MATH} "
        f"and market {MKT_SKILL_MATH}; "
        f"physics skill {sk_by_domain['physics']['skill']} "
        f"vs v1 loop {LOOP_PHYSICS_SKILL} and market {MKT_PHYSICS_SKILL}")
    profits = _lean_profit_summary(pooled_raw)
    evidence.append(
        f"lean profits (diagnostic — the loop's own profit signal; "
        f"profit does not decide the net's measured-best): "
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
                    for d in DOMAINS_4D))
    # Zero-shot combined per target domain (mean over the three
    # source configs that did not train on it).
    mkt_zs = {"math": MKT_ZEROSHOT_MATH, "code": MKT_ZEROSHOT_CODE,
              "calculus": MKT_ZEROSHOT_CALCULUS,
              "physics": MKT_ZEROSHOT_PHYSICS}
    loop_zs = {"math": LOOP_ZEROSHOT_MATH, "code": LOOP_ZEROSHOT_CODE,
               "calculus": LOOP_ZEROSHOT_CALCULUS,
               "physics": LOOP_ZEROSHOT_PHYSICS}
    for target in DOMAINS_4D:
        zs_accs = []
        for src, run in singles.items():
            if src == target:
                continue
            a = run["zero_shot"][target]["accuracy"]
            if a is not None:
                zs_accs.append(a)
        zs = round(sum(zs_accs) / len(zs_accs), 4) if zs_accs else None
        evidence.append(
            f"zero-shot COMBINED -> {target}: {zs} (mean over "
            f"{len(zs_accs)} source configs: {zs_accs}) "
            f"vs v1 loop {loop_zs[target]} and market {mkt_zs[target]}")
    # Per-net dissociation, zero-shot, by direction.
    for src, run in singles.items():
        for tgt in DOMAINS_4D:
            if tgt == src:
                continue
            s = run["zero_shot"][tgt]
            evidence.append(
                f"zero-shot {src}->{tgt}: combined {s['accuracy']}, "
                f"Net_micro fat {s['net_micro_on_micro']}, "
                f"Net_macro lean {s['net_macro_on_macro']} "
                f"(n={s['n']}, lean_gate {s['lean_gate_pass']})")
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
            "skill is positive — the v2 full-loop 4-domain combined flips "
            "back to REAL; the margin vs the v1 loop run (+0.1022) and "
            "the market run (+0.1589) decides whether it is sturdier "
            "than REAL-by-one")
    else:
        evidence.append(
            "pooled overall does NOT beat corrected chance by >0.15 with "
            "positive skill — the v2 full-loop 4-domain combined stays "
            "NULL (neither the v1 loop run nor the v2 fixes flip it; the "
            "market run's REAL-by-one does not survive the shipped loops)")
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
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="cross_domain_4d_loop_v2_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rounds = args.rounds

    print(f"== pooled (math+code+calculus+physics training, SHIPPED LOOPS v2), seeds {seeds}, {rounds} rounds ==", flush=True)
    pooled_recs = _run_pooled(seeds, rounds, args.clean, args.family)
    pooled_ser = [_serialize_record(r) for r in pooled_recs]
    for raw, ser in zip(pooled_recs, pooled_ser):
        ser["market_snapshot"] = raw.get("market_snapshot")
        ser["bank_snapshot"] = raw.get("bank_snapshot")
        ser["loop"] = raw.get("loop")
    pooled_summary = _summarize(pooled_ser)
    pooled_curve = _learning_curve(pooled_ser)
    pooled_skill = _skill_summary(pooled_recs)
    print("pooled summary:", json.dumps(pooled_summary), flush=True)
    print("pooled skill:", json.dumps(pooled_skill), flush=True)
    print("pooled learning curve (acc by round):", json.dumps(pooled_curve), flush=True)

    singles = {}
    for domain in DOMAINS_4D:
        print(f"== {domain}-only training, other three zero-shot (SHIPPED LOOPS v2) ==", flush=True)
        run = _transfer_run(seeds, rounds, args.clean, args.family,
                            train_domains={domain})
        singles[domain] = run
        print(f"{domain}-only summary:", json.dumps(run["summary"]), flush=True)

    # Zero-shot combined per target (mean over the three source runs).
    # n is summed from the actual summaries: calculus targets have
    # only micro tournaments (n=8 per source run); math/code/physics
    # targets have micro+macro (n=16 per source run, less for code
    # where a fully-leaned base loses tournaments).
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

    verdict = _verdict(pooled_summary, pooled_recs, pooled_ser, singles)
    print("VERDICT:", verdict["verdict"], flush=True)
    for line in verdict["evidence"]:
        print("  -", line, flush=True)

    singles_out = {}
    for domain, run in singles.items():
        singles_out[domain] = {k: v for k, v in run.items()
                               if not k.startswith("_")}
    out = {
        "signal": "shipped_loops_4d_v2",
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
            "loop_4d_v1": {
                "pooled_math": LOOP_POOLED_MATH,
                "pooled_code": LOOP_POOLED_CODE,
                "pooled_calculus": LOOP_POOLED_CALCULUS,
                "pooled_physics": LOOP_POOLED_PHYSICS,
                "pooled_overall": LOOP_POOLED_OVERALL,
                "pooled_n": LOOP_POOLED_N,
                "corrected_chance": LOOP_CORRECTED_CHANCE,
                "skill_pooled": LOOP_SKILL_POOLED,
                "skill_math": LOOP_SKILL_MATH,
                "math_macro_skill": LOOP_MATH_MACRO_SKILL,
                "physics_skill": LOOP_PHYSICS_SKILL,
                "zeroshot_math": LOOP_ZEROSHOT_MATH,
                "zeroshot_code": LOOP_ZEROSHOT_CODE,
                "zeroshot_calculus": LOOP_ZEROSHOT_CALCULUS,
                "zeroshot_physics": LOOP_ZEROSHOT_PHYSICS,
                "zeroshot_pooled": LOOP_ZEROSHOT_POOLED,
                "bank_max": LOOP_BANK_MAX,
                "verdict": LOOP_VERDICT,
            },
            "market_4d": {
                "pooled_math": MKT_POOLED_MATH,
                "pooled_code": MKT_POOLED_CODE,
                "pooled_calculus": MKT_POOLED_CALCULUS,
                "pooled_physics": MKT_POOLED_PHYSICS,
                "pooled_overall": MKT_POOLED_OVERALL,
                "corrected_chance": MKT_CORRECTED_CHANCE,
                "skill_pooled": MKT_SKILL_POOLED,
                "skill_math": MKT_SKILL_MATH,
                "math_macro_skill": MKT_MATH_MACRO_SKILL,
                "physics_skill": MKT_PHYSICS_SKILL,
                "zeroshot_math": MKT_ZEROSHOT_MATH,
                "zeroshot_code": MKT_ZEROSHOT_CODE,
                "zeroshot_calculus": MKT_ZEROSHOT_CALCULUS,
                "zeroshot_physics": MKT_ZEROSHOT_PHYSICS,
                "zeroshot_pooled": MKT_ZEROSHOT_POOLED,
                "verdict": MKT_VERDICT,
            },
        },
        "pooled": {"records": pooled_ser, "summary": pooled_summary,
                   "learning_curve": pooled_curve,
                   "skill": pooled_skill,
                   "corrected_chance_all": verdict["corrected_chance_all"],
                   "feature_diagnostics": verdict["feature_diagnostics"]},
        "singles": singles_out,
        "zero_shot_combined": zero_shot_combined,
        "verdict": verdict,
    }
    # Strips tables embedded in this run's own JSON (the shared
    # cross_domain_strips.json is NOT touched — it belongs to the
    # no-marketplace baseline).
    strips = build_strips_4d(out)
    strips["source"] = "cross_domain_4d_loop_v2_results.json"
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
