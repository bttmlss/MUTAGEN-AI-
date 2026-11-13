#!/usr/bin/env python3
"""run_cross_domain_unified: CLI runner for the unified rank-signal
test (cross_domain_unified.py).

Usage:
  python3 run_cross_domain_unified.py [--rounds 4] [--seeds 11,22]
      [--clean C1] [--family mixed] [--out cross_domain_unified_results.json]

Same protocol as run_cross_domain_net.py, with rank-trained nets:
  pooled     fresh RankCrossDomainPolicy nets, interleaved math+code
             training (the unified-signal test).
  math-only  fresh nets, train on math only, then evaluate on code
             zero-shot (train=False, no code training).
  code-only  fresh nets, train on code only, then evaluate on math
             zero-shot.
Writes a JSON with per-domain and pooled accuracy, synergy rate per
domain and pooled, the learning curve (accuracy by round), the mean
rank accuracy (the unified signal's own training metric), and the
transfer verdict (REAL or NULL, with the numbers). Baselines: math
multi-net 0.8125, code heuristic 1.0, chance 1/3.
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

from cross_domain_net import (BASELINE_CODE_HEURISTIC_ACC,
                              BASELINE_MATH_MULTI_NET_ACC, CHANCE_ACC)
from cross_domain_unified import (RankCrossDomainPolicy,
                                  run_cross_domain_unified_cycle)
from run_cross_domain_net import (_learning_curve, _serialize_record,
                                  _summarize, _verdict)
from run_design_b import build_probes


def _run_pooled(seeds, rounds, clean, family, verbose=True):
    """Pooled: fresh rank policies, interleaved math+code training."""
    probes = build_probes()
    policy_micro = RankCrossDomainPolicy(seed=11)
    policy_macro = RankCrossDomainPolicy(seed=22)
    all_records = []
    for seed in seeds:
        t0 = time.time()
        recs = run_cross_domain_unified_cycle(
            policy_micro, policy_macro, probes,
            random.Random(seed), random.Random(seed),
            rounds=rounds, label="pooled", clean=clean, family=family,
            seed=seed, train=True)
        secs = round(time.time() - t0, 1)
        all_records.extend(recs)
        if verbose:
            for rec in recs:
                print(f"  pooled s{seed} r{rec['round']} {rec['domain']}: "
                      f"fat {rec['fat_eval']['size']} -> "
                      f"lean {rec['lean_eval']['size']} "
                      f"gate={rec['lean_eval']['gate_pass']} "
                      f"micro_acc={rec['micro']['accuracy']} "
                      f"macro_acc={rec['macro']['accuracy'] if rec['macro'] else None} "
                      f"agree={rec['micro']['agreement']}")
            print(f"  pooled s{seed}: {secs}s")
    return all_records, _summarize([_serialize_record(r) for r in all_records])


def _transfer_run(seeds, rounds, clean, family, train_domains):
    """Fresh rank policies; train only on train_domains; evaluate the
    other domain zero-shot (tournaments run, no training)."""
    probes = build_probes()
    policy_micro = RankCrossDomainPolicy(seed=11)
    policy_macro = RankCrossDomainPolicy(seed=22)
    trained_recs = []
    zero_shot_recs = []
    for seed in seeds:
        recs = run_cross_domain_unified_cycle(
            policy_micro, policy_macro, probes,
            random.Random(seed), random.Random(seed),
            rounds=rounds, label="transfer", clean=clean, family=family,
            seed=seed, train=True, train_domains=train_domains)
        trained_recs.extend([r for r in recs
                             if r["domain"] in train_domains])
        recs_z = run_cross_domain_unified_cycle(
            policy_micro, policy_macro, probes,
            random.Random(seed), random.Random(seed),
            rounds=rounds, label="zeroshot", clean=clean, family=family,
            seed=seed, train=False)
        zero_shot_recs.extend([r for r in recs_z
                               if r["domain"] not in train_domains])
    trained_ser = [_serialize_record(r) for r in trained_recs]
    zero_ser = [_serialize_record(r) for r in zero_shot_recs]
    return {
        "train_domains": sorted(train_domains),
        "trained": _summarize(trained_ser),
        "trained_records": trained_ser,
        "zero_shot": _summarize(zero_ser),
        "zero_shot_records": zero_ser,
        "summary": {"trained": _summarize(trained_ser),
                    "zero_shot": _summarize(zero_ser)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="cross_domain_unified_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rounds = args.rounds

    print(f"== pooled (math+code training, RANK signal), seeds {seeds}, {rounds} rounds ==")
    pooled_recs, pooled_sum = _run_pooled(seeds, rounds, args.clean, args.family)
    pooled_ser = [_serialize_record(r) for r in pooled_recs]
    pooled_summary = _summarize(pooled_ser)
    pooled_curve = _learning_curve(pooled_ser)
    print("pooled summary:", json.dumps(pooled_summary))
    print("pooled learning curve (acc by round):", json.dumps(pooled_curve))

    print(f"== math-only training, code zero-shot ==")
    math_only = _transfer_run(seeds, rounds, args.clean, args.family,
                              train_domains={"math"})
    print("math-only summary:", json.dumps(math_only["summary"]))
    print(f"== code-only training, math zero-shot ==")
    code_only = _transfer_run(seeds, rounds, args.clean, args.family,
                              train_domains={"code"})
    print("code-only summary:", json.dumps(code_only["summary"]))

    verdict = _verdict(pooled_summary, math_only, code_only)
    print("VERDICT:", verdict["verdict"])
    for line in verdict["evidence"]:
        print("  -", line)

    out = {
        "signal": "rank",
        "rounds": rounds, "seeds": seeds,
        "clean": args.clean, "family": args.family,
        "baselines": {
            "math_multi_net_acc": BASELINE_MATH_MULTI_NET_ACC,
            "code_heuristic_acc": BASELINE_CODE_HEURISTIC_ACC,
            "chance_acc": CHANCE_ACC,
        },
        "pooled": {"records": pooled_ser, "summary": pooled_summary,
                   "learning_curve": pooled_curve},
        "math_only": math_only,
        "code_only": code_only,
        "verdict": verdict,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}")
    return out


if __name__ == "__main__":
    main()
