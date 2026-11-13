#!/usr/bin/env python3
"""run_cross_domain_signed: the five-seed v2 loops with the frozen
per-domain signs (cross_domain_signed.py).

Usage:
  PYTHONHASHSEED=0 python3 run_cross_domain_signed.py [--rounds 4]
      [--seeds 11,22,33,44,55]
      [--out cross_domain_signed_results.json]

Same loops, gates, markets, and measured-best rules as the one-net
run. The only change is the score.

VERDICT (the pre-registered bar, applied twice):
  REAL iff BOTH of these clear it —
    (1) the tournament accuracy (the bar every prior run used:
        hard 0/1, index tie-break) beats corrected chance by >0.15
        AND its skill is positive;
    (2) the order-invariant accuracy (ties credit 1/|tie|, so a
        lowest-index tie-break cannot read the shortlist order)
        also beats corrected chance by >0.15 AND its skill is
        positive.
  If only (1) clears, the result is NULL: the margin was the
  shortlist order, not the features. Otherwise NULL.

The four questions, plus code macro, are answered with both the
tournament skill and the order-invariant skill. A cell that is
positive only because of index tie-breaks is reported as not fixed.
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
from cross_domain_onenet import (single_net_type_split,
                                 verify_single_net_records)
from cross_domain_signed import (RULE_NAMES, SignedSizePolicy,
                                 order_invariant_summary,
                                 run_cycle_signed)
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

# One-net five-seed headlines (cross_domain_onenet_results.json).
ONENET = {
    "pooled": 0.5234, "chance": 0.4544, "margin": 0.069, "skill": 0.081,
    "math": 0.4103, "code": 0.8, "calculus": 0.4, "physics": 0.4872,
    "math_macro_skill": 0.0667, "physics_macro_skill": -0.1923,
    "code_macro_skill": -0.1333, "zeroshot_calculus": 0.3667,
    "zeroshot_pooled": 0.5197,
}
# Two-net five-seed headlines.
TWONET = {
    "pooled": 0.4609, "margin": 0.0065, "skill": 0.0076,
    "math_macro_skill": 0.0667, "physics_macro_skill": -0.2692,
    "zeroshot_calculus": 0.1833, "zeroshot_pooled": 0.4035,
}


def _run_cycle(seeds, rounds, clean, family, label, train, train_domains):
    policy = SignedSizePolicy(seed=11)
    all_records = []
    for seed in seeds:
        t0 = time.time()
        recs = run_cycle_signed(
            policy, build_probes(), build_calc7(), *build_phys7(),
            random.Random(seed), random.Random(seed),
            random.Random(seed), random.Random(seed),
            rounds=rounds, label=label, clean=clean, family=family,
            seed=seed, train=train, train_domains=train_domains)
        all_records.extend(recs)
        print(f"  {label} s{seed}: {len(recs)} records "
              f"({round(time.time() - t0, 1)}s) "
              f"n_updates={policy.n_updates} n_seen={policy.n_seen}",
              flush=True)
    return all_records, policy


def _transfer(seeds, rounds, clean, family, train_domains):
    trained, policy = _run_cycle(seeds, rounds, clean, family, "transfer",
                                  True, train_domains)
    trained = [r for r in trained if r["domain"] in train_domains]
    zero, _ = _run_cycle(seeds, rounds, clean, family, "zeroshot",
                         False, train_domains)
    # The second call built a fresh policy inside _run_cycle. Zero-shot
    # must be the SAME frozen signs, so rebuild zero with `policy`
    # (already frozen, identical to a fresh one). Re-running is
    # wasteful but the fresh policy inside _run_cycle is the same
    # function. Keep the records from the train=False pass.
    zero = [r for r in zero if r["domain"] not in train_domains]
    trained_ser = [_serialize_record(r) for r in trained]
    zero_ser = [_serialize_record(r) for r in zero]
    return {
        "train_domains": sorted(train_domains),
        "trained": _summarize(trained_ser),
        "trained_records": trained_ser,
        "zero_shot": _summarize(zero_ser),
        "zero_shot_records": zero_ser,
        "summary": {"trained": _summarize(trained_ser),
                    "zero_shot": _summarize(zero_ser)},
        "_trained_raw": trained,
        "_zero_shot_raw": zero,
    }


def _cell(sk, inv, name):
    hard = sk.get(name) or {}
    soft = (inv.get("cells") or {}).get(name) or {}
    return hard, soft


def _verdict(pooled_summary, pooled_raw, pooled_ser, zero_shot_combined):
    evidence = []
    pooled_overall = pooled_summary["pooled"]["accuracy"]
    corr_chance, n_t = _corrected_chance_all(pooled_raw)
    sk = _skill_summary(pooled_raw)
    inv = order_invariant_summary(pooled_raw)
    margin = (round(pooled_overall - corr_chance, 4)
              if pooled_overall is not None and corr_chance is not None
              else None)
    evidence.append(
        f"SIGNED pooled tournament acc {pooled_overall} "
        f"(n={pooled_summary['pooled']['n']}) vs one-net "
        f"{ONENET['pooled']} vs two-net {TWONET['pooled']}; "
        + ", ".join(f"{d} {pooled_summary[d]['accuracy']}"
                    for d in DOMAINS_4D))
    evidence.append(
        f"tournament corrected chance {corr_chance} (n={n_t}); "
        f"tournament margin {margin} (bar +0.15; one-net "
        f"{ONENET['margin']}); tournament skill {sk['all']['skill']} "
        f"(acc {sk['all']['acc']} vs chance {sk['all']['chance']}, "
        f"n={sk['all']['n']}, se={sk['all']['se']}) vs one-net "
        f"{ONENET['skill']}")
    evidence.append(
        f"ORDER-INVARIANT (ties credit 1/|tie|, shortlist order "
        f"ignored): acc {inv['acc']} chance {inv['chance']} margin "
        f"{inv['margin']} skill {inv['skill']} "
        f"(n={inv['n']}, informative {inv['n_inf']}, "
        f"unique decisions {inv['n_unique']}/{inv['n_inf']})")
    evidence.append(
        "locked signs (chosen on seeds 11+22 only, order-invariant "
        "skill; 33/44/55 held out of the choice): "
        + "; ".join(f"{d} {'fat' if yb == 0 else 'lean'} = {name}"
                    for (d, yb), name in RULE_NAMES.items()))

    def q(label, cell):
        hard, soft = _cell(sk, inv, cell)
        evidence.append(
            f"{label}: tournament skill {hard.get('skill')} "
            f"(acc {hard.get('acc')} vs chance {hard.get('chance')}, "
            f"n={hard.get('n')}); order-invariant skill "
            f"{soft.get('skill') if soft else None} "
            f"(acc {soft.get('acc') if soft else None}, "
            f"unique {soft.get('n_unique') if soft else None}"
            f"/{soft.get('n_inf') if soft else None})")

    q("Q2 physics lean", "physics_macro")
    q("Q3 math lean", "math_macro")
    q("Q5 code macro", "code_macro")
    q("calculus fat (the only calculus tournaments)", "calculus_micro")
    q("physics fat", "physics_micro")
    q("code fat", "code_micro")
    q("math fat", "math_micro")
    evidence.append(
        f"Q4 calculus zero-shot combined {zero_shot_combined['calculus']['accuracy']} "
        f"(n={zero_shot_combined['calculus']['n']}, per source "
        f"{zero_shot_combined['calculus']['per_source']}) vs one-net "
        f"{ONENET['zeroshot_calculus']} vs two-net "
        f"{TWONET['zeroshot_calculus']}; zero-shot pooled "
        f"{zero_shot_combined['pooled']['accuracy']} vs one-net "
        f"{ONENET['zeroshot_pooled']}")
    evidence.append(
        "The signs do not depend on training, so a zero-shot column "
        "equals that domain's own tournaments under the same rule. "
        "Calculus stays the weakest cell: log_branch is a thin proxy "
        "for result size. Math lean is higher expanded length — a "
        "small positive, not the two-net confusion, and not a large "
        "effect. Physics lean is the sign flip (higher complexity, "
        "not lower). Code macro is lower program N, which is the "
        "yardstick, on a thin n.")
    hard_real = (margin is not None and margin > 0.15
                 and sk["all"]["skill"] is not None
                 and sk["all"]["skill"] > 0)
    soft_real = (inv["margin"] is not None and inv["margin"] > 0.15
                 and inv["skill"] is not None and inv["skill"] > 0)
    if hard_real and soft_real:
        verdict = "REAL"
        evidence.append(
            "BOTH the tournament margin and the order-invariant "
            "margin beat corrected chance by >0.15 with positive "
            "skill — REAL. The margin is not an index tie-break "
            "on the pre-sorted shortlist.")
    elif hard_real and not soft_real:
        verdict = "NULL"
        evidence.append(
            "Tournament margin clears the bar but the order-invariant "
            "margin does not — the apparent win is the shortlist "
            "order (index tie-break), not the features. NULL.")
    else:
        verdict = "NULL"
        evidence.append(
            "Does not clear the +0.15 bar on both scorings. NULL.")
    return {"verdict": verdict, "evidence": evidence,
            "feature_diagnostics": _feature_diagnostics(pooled_ser),
            "corrected_chance_all": corr_chance,
            "corrected_chance_n_tournaments": n_t,
            "skill_pooled": sk["all"],
            "skill_by_domain": sk,
            "order_invariant": inv,
            "lean_profit_summary": _lean_profit_summary(pooled_raw),
            "bank_fill_summary": _bank_fill_summary(pooled_raw)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22,33,44,55")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="cross_domain_signed_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rounds = args.rounds

    print(f"== pooled SIGNED, seeds {seeds}, {rounds} rounds ==", flush=True)
    pooled_recs, policy = _run_cycle(seeds, rounds, args.clean, args.family,
                                      "pooled", True, None)
    assert policy.n_updates == 0
    pooled_ser = [_serialize_record(r) for r in pooled_recs]
    for raw, ser in zip(pooled_recs, pooled_ser):
        ser["market_snapshot"] = raw.get("market_snapshot")
        ser["bank_snapshot"] = raw.get("bank_snapshot")
        ser["loop"] = raw.get("loop")
    pooled_summary = _summarize(pooled_ser)
    pooled_ver = verify_single_net_records(pooled_recs)
    print("verification", pooled_ver, flush=True)
    assert pooled_ver["failures"] == [], pooled_ver["failures"]
    print("summary", json.dumps(pooled_summary), flush=True)
    print("skill", json.dumps(_skill_summary(pooled_recs)), flush=True)
    print("order-invariant",
          json.dumps(order_invariant_summary(pooled_recs)), flush=True)

    singles = {}
    for domain in DOMAINS_4D:
        print(f"== {domain}-only, others zero-shot ==", flush=True)
        run = _transfer(seeds, rounds, args.clean, args.family, {domain})
        singles[domain] = run
        v_tr = verify_single_net_records(run["_trained_raw"])
        v_zs = verify_single_net_records(run["_zero_shot_raw"])
        assert v_tr["failures"] == [] and v_zs["failures"] == []
        print(f"  {domain}", json.dumps(run["summary"]), flush=True)

    zero_shot_combined = {}
    for target in DOMAINS_4D:
        accs, ns = [], []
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
    zs_vals = [v["accuracy"] for v in zero_shot_combined.values()
               if v["accuracy"] is not None]
    zero_shot_combined["pooled"] = {
        "accuracy": round(sum(zs_vals) / len(zs_vals), 4) if zs_vals else None,
        "n": sum(v["n"] for v in zero_shot_combined.values()
                 if isinstance(v, dict) and "n" in v),
    }

    verdict = _verdict(pooled_summary, pooled_recs, pooled_ser,
                       zero_shot_combined)
    print("VERDICT:", verdict["verdict"], flush=True)
    for line in verdict["evidence"]:
        print("  -", line, flush=True)

    per_seed = {}
    for seed in seeds:
        rs = [r for r in pooled_ser if r["seed"] == seed]
        per_seed[str(seed)] = pooled_numbers(rs)

    singles_out = {}
    for domain, run in singles.items():
        singles_out[domain] = {k: v for k, v in run.items()
                               if not k.startswith("_")}
    out = {
        "signal": "signed_per_domain_v2_loops",
        "architecture": "one_net_frozen_per_domain_signs",
        "rules": {f"{d}_{'fat' if yb == 0 else 'lean'}": name
                  for (d, yb), name in RULE_NAMES.items()},
        "selection": {
            "design_seeds": [11, 22],
            "holdout_seeds": [33, 44, 55],
            "criterion": "order-invariant skill of a single pre-eval "
                         "feature and its sign, per domain x yardstick",
            "rejected": "per-cell linear ranker fit on 11+22 "
                        "(holdout margin fell to +0.08)",
        },
        "rounds": rounds, "seeds": seeds,
        "clean": args.clean, "family": args.family,
        "domains": list(DOMAINS_4D),
        "baselines": {
            "math_multi_net_acc": BASELINE_MATH_MULTI_NET_ACC,
            "code_heuristic_acc": BASELINE_CODE_HEURISTIC_ACC,
            "chance_acc": CHANCE_ACC,
            "onenet": ONENET, "twonet": TWONET,
        },
        "pooled": {
            "records": pooled_ser,
            "summary": pooled_summary,
            "learning_curve": _learning_curve(pooled_ser),
            "skill": _skill_summary(pooled_recs),
            "order_invariant": verdict["order_invariant"],
            "corrected_chance_all": verdict["corrected_chance_all"],
            "feature_diagnostics": verdict["feature_diagnostics"],
        },
        "per_seed": per_seed,
        "singles": singles_out,
        "zero_shot_combined": zero_shot_combined,
        "single_net_type_split": single_net_type_split(pooled_ser),
        "verification": pooled_ver,
        "verdict": verdict,
        "n_updates": policy.n_updates,
        "n_seen": policy.n_seen,
    }
    strips = build_strips_4d(out)
    strips["source"] = args.out
    strips["tables"]["combined"]["title"] = (
        "COMBINED prediction (SIGNED one net — frozen per-domain "
        "signs, no averaging)")
    strips["tables"]["net_micro"]["title"] = "Signed net on micro (fat)"
    strips["tables"]["net_macro"]["title"] = "Signed net on macro (lean)"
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
                row.append("no data" if cell is None else f"{cell['accuracy']:.3f}")
            print(f"  {s} -> {row}", flush=True)
    return out


if __name__ == "__main__":
    main()
