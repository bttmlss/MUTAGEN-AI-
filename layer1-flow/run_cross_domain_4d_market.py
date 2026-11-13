#!/usr/bin/env python3
"""run_cross_domain_4d_market: CLI runner for the four-domain
cross-domain net test with LIVE marketplaces on all four domains
(cross_domain_4d_market.py).

Usage:
  PYTHONHASHSEED=0 python3 run_cross_domain_4d_market.py [--rounds 4]
      [--seeds 11,22] [--clean C1] [--family mixed]
      [--out cross_domain_4d_market_results.json]

Same protocol as run_cross_domain_4d.py — pooled, math-only,
code-only, calculus-only, physics-only, seeds 11 and 22, 4 rounds
each — with the single change that every domain's price/usage
features are read live from its OWN marketplace (math, code,
calculus, physics). Writes a JSON with the same shape as
cross_domain_4d_results.json, plus a comparison block against the
4-domain NO-marketplace numbers (pooled overall 0.5625, verdict
NULL, corrected chance 0.4427, skill +0.1299) and the 4x4 strips
tables embedded under "strips".

The shared cross_domain_strips.json is deliberately NOT updated:
it belongs to the no-marketplace baseline run, and overwriting it
would destroy the baseline artifact. The market strips live in
this run's own results JSON.

VERDICT (pre-registered before the run, same bar as the 4d run):
REAL iff the pooled overall accuracy beats the corrected chance
(mean 1/k over ALL tournaments, k=1 counting as 1.0) by more than
0.15 AND the pooled skill (k>=2 tournaments) is positive.
Otherwise NULL.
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
from cross_domain_4d_market import (MarketFourDomainPolicy,
                                    run_cross_domain_4d_market_cycle)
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

# 4-domain NO-marketplace numbers being compared against (shipped,
# cross_domain_4d_results.json).
NOMKT_POOLED_OVERALL = 0.5625
NOMKT_POOLED_MATH = 0.4375
NOMKT_POOLED_CODE = 0.8125
NOMKT_POOLED_CALCULUS = 0.5625
NOMKT_POOLED_PHYSICS = 0.4375
NOMKT_CORRECTED_CHANCE = 0.4427
NOMKT_SKILL_POOLED = 0.1299
NOMKT_MATH_MACRO_SKILL = -0.4792
NOMKT_PHYSICS_SKILL = -0.0208
NOMKT_ZEROSHOT_MATH = 0.4792
NOMKT_ZEROSHOT_CODE = 0.8125
NOMKT_ZEROSHOT_CALCULUS = 0.375
NOMKT_ZEROSHOT_PHYSICS = 0.5
NOMKT_ZEROSHOT_POOLED = 0.5417
CORRECTED_CHANCE_PRIOR = 0.475


def _run_cycle(policy_micro, policy_macro, seeds, rounds, clean, family,
               label, train, train_domains):
    """Run the 4-domain market cycle for each seed; return raw records."""
    all_records = []
    for seed in seeds:
        t0 = time.time()
        probes = build_probes()
        calc_probes = build_calc7()
        phys_probes, phys_expected = build_phys7()
        recs = run_cross_domain_4d_market_cycle(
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
    """Pooled: fresh policies, interleaved 4-domain market training."""
    policy_micro = MarketFourDomainPolicy(seed=11)
    policy_macro = MarketFourDomainPolicy(seed=22)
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
                  f"agree={rec['micro']['agreement']}", flush=True)
    return recs


def _transfer_run(seeds, rounds, clean, family, train_domains):
    """Fresh policies; train only on train_domains; evaluate the
    other domains zero-shot (tournaments run, no training)."""
    policy_micro = MarketFourDomainPolicy(seed=11)
    policy_macro = MarketFourDomainPolicy(seed=22)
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
    # Attach each record's market snapshot (the runner's serializer
    # does not know the market fields).
    for raw, ser in zip(trained_recs, trained_ser):
        ser["market_snapshot"] = raw.get("market_snapshot")
    for raw, ser in zip(zero_recs, zero_ser):
        ser["market_snapshot"] = raw.get("market_snapshot")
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
    records (the profit signal the features carry, even though
    profit does not decide the measured-best)."""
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


def _verdict(pooled_summary, pooled_raw, pooled_ser, singles):
    """REAL or NULL, pre-registered bar: pooled overall accuracy
    beats the CORRECTED chance (mean 1/k over all tournaments) by
    more than 0.15 AND the pooled skill (k>=2) is positive.
    Evidence reports BOTH raw accuracy vs corrected chance AND the
    skill metric, plus the comparison against the 4-domain
    no-marketplace numbers and the per-net dissociation."""
    evidence = []
    pooled_overall = pooled_summary["pooled"]["accuracy"]
    corr_chance, n_t = _corrected_chance_all(pooled_raw)
    sk = _skill_summary(pooled_raw)["all"]
    sk_by_domain = _skill_summary(pooled_raw)
    evidence.append(
        f"pooled overall acc {pooled_overall} (n={pooled_summary['pooled']['n']}) "
        f"vs 4-domain no-marketplace {NOMKT_POOLED_OVERALL}; per-domain pooled: "
        + ", ".join(f"{d} {pooled_summary[d]['accuracy']}"
                    for d in DOMAINS_4D)
        + f" (no-marketplace: math {NOMKT_POOLED_MATH}, code {NOMKT_POOLED_CODE}, "
        f"calculus {NOMKT_POOLED_CALCULUS}, physics {NOMKT_POOLED_PHYSICS})")
    evidence.append(
        f"corrected chance (mean 1/k over all {n_t} pooled tournaments) "
        f"{corr_chance} vs no-marketplace {NOMKT_CORRECTED_CHANCE} and naive "
        f"chance {CHANCE_ACC}; raw margin over corrected chance "
        f"{round(pooled_overall - corr_chance, 4) if pooled_overall is not None and corr_chance is not None else None} "
        f"(bar: +0.15; no-marketplace margin "
        f"{round(NOMKT_POOLED_OVERALL - NOMKT_CORRECTED_CHANCE, 4)})")
    evidence.append(
        f"pooled SKILL (acc - mean 1/k, k>=2 only; 0 = chance): "
        f"{sk['skill']} (acc {sk['acc']} vs chance {sk['chance']}, "
        f"n={sk['n']}, se={sk['se']}) vs no-marketplace skill {NOMKT_SKILL_POOLED}")
    evidence.append(
        f"math macro skill (the lean direction conflict): "
        f"{sk_by_domain['math_macro']['skill']} "
        f"(acc {sk_by_domain['math_macro']['acc']} vs chance "
        f"{sk_by_domain['math_macro']['chance']}, n={sk_by_domain['math_macro']['n']}) "
        f"vs no-marketplace {NOMKT_MATH_MACRO_SKILL}; "
        f"physics skill {sk_by_domain['physics']['skill']} "
        f"vs no-marketplace {NOMKT_PHYSICS_SKILL}")
    profits = _lean_profit_summary(pooled_raw)
    evidence.append(
        f"lean profits (diagnostic — profit does not decide measured-best): "
        + "; ".join(f"{d} mean {profits[d]['mean_lean_profit']} "
                    f"(avg_cost {profits[d]['mean_lean_avg_cost']}, "
                    f"all_negative={profits[d]['all_negative']})"
                    for d in DOMAINS_4D))
    # Zero-shot combined per target domain (mean over the three
    # source configs that did not train on it).
    nomkt_zs = {"math": NOMKT_ZEROSHOT_MATH, "code": NOMKT_ZEROSHOT_CODE,
                "calculus": NOMKT_ZEROSHOT_CALCULUS,
                "physics": NOMKT_ZEROSHOT_PHYSICS}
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
            f"vs no-marketplace {nomkt_zs[target]}")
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
            "skill is positive — live marketplaces on all four domains "
            "flip the 4-domain combined from NULL to REAL")
    else:
        evidence.append(
            "pooled overall does NOT beat corrected chance by >0.15 with "
            "positive skill — live marketplaces on all four domains do "
            "NOT flip the 4-domain combined; it stays NULL")
    return {"verdict": "REAL" if real else "NULL", "evidence": evidence,
            "feature_diagnostics": diag,
            "corrected_chance_all": corr_chance,
            "corrected_chance_n_tournaments": n_t,
            "skill_pooled": sk,
            "skill_by_domain": sk_by_domain,
            "lean_profit_summary": profits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="cross_domain_4d_market_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rounds = args.rounds

    print(f"== pooled (math+code+calculus+physics training, LIVE markets), seeds {seeds}, {rounds} rounds ==", flush=True)
    pooled_recs = _run_pooled(seeds, rounds, args.clean, args.family)
    pooled_ser = [_serialize_record(r) for r in pooled_recs]
    for raw, ser in zip(pooled_recs, pooled_ser):
        ser["market_snapshot"] = raw.get("market_snapshot")
    pooled_summary = _summarize(pooled_ser)
    pooled_curve = _learning_curve(pooled_ser)
    pooled_skill = _skill_summary(pooled_recs)
    print("pooled summary:", json.dumps(pooled_summary), flush=True)
    print("pooled skill:", json.dumps(pooled_skill), flush=True)
    print("pooled learning curve (acc by round):", json.dumps(pooled_curve), flush=True)

    singles = {}
    for domain in DOMAINS_4D:
        print(f"== {domain}-only training, other three zero-shot (LIVE markets) ==", flush=True)
        run = _transfer_run(seeds, rounds, args.clean, args.family,
                            train_domains={domain})
        singles[domain] = run
        print(f"{domain}-only summary:", json.dumps(run["summary"]), flush=True)

    # Zero-shot combined per target (mean over the three source runs).
    zero_shot_combined = {}
    for target in DOMAINS_4D:
        accs = []
        for src in DOMAINS_4D:
            if src == target:
                continue
            a = singles[src]["zero_shot"][target]["accuracy"]
            if a is not None:
                accs.append(a)
        zero_shot_combined[target] = {
            "accuracy": round(sum(accs) / len(accs), 4) if accs else None,
            "n": 16 * len(accs),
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
        "signal": "price_usage_features_4d_market",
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
            "no_marketplace_4d": {
                "pooled_math": NOMKT_POOLED_MATH,
                "pooled_code": NOMKT_POOLED_CODE,
                "pooled_calculus": NOMKT_POOLED_CALCULUS,
                "pooled_physics": NOMKT_POOLED_PHYSICS,
                "pooled_overall": NOMKT_POOLED_OVERALL,
                "corrected_chance": NOMKT_CORRECTED_CHANCE,
                "skill_pooled": NOMKT_SKILL_POOLED,
                "math_macro_skill": NOMKT_MATH_MACRO_SKILL,
                "physics_skill": NOMKT_PHYSICS_SKILL,
                "zeroshot_math": NOMKT_ZEROSHOT_MATH,
                "zeroshot_code": NOMKT_ZEROSHOT_CODE,
                "zeroshot_calculus": NOMKT_ZEROSHOT_CALCULUS,
                "zeroshot_physics": NOMKT_ZEROSHOT_PHYSICS,
                "zeroshot_pooled": NOMKT_ZEROSHOT_POOLED,
                "verdict": "NULL",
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
    strips["source"] = "cross_domain_4d_market_results.json"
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
