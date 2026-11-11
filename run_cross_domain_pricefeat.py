#!/usr/bin/env python3
"""run_cross_domain_pricefeat: CLI runner for the price/usage-features
cross-domain net test (cross_domain_pricefeat.py).

Usage:
  python3 run_cross_domain_pricefeat.py [--rounds 4] [--seeds 11,22]
      [--clean C1] [--family mixed] [--out cross_domain_pricefeat_results.json]

Same protocol as run_cross_domain_net.py / run_cross_domain_unified.py /
run_cross_domain_normimp.py, with price-feat-trained nets (binary win
target — the point is to test whether the FEATURES flip the binary
combined, holding the target fixed):
  pooled     fresh PriceFeatCrossDomainPolicy nets, interleaved
             math+code training (the price-feature test).
  math-only  fresh nets, train on math only, then evaluate on code
             zero-shot (train=False, no code training).
  code-only  fresh nets, train on code only, then evaluate on math
             zero-shot.
Writes a JSON with the same shape as cross_domain_unified_results.json
(per-domain and pooled accuracy, synergy rate per domain and pooled,
the learning curve, and the transfer verdict), plus a comparison block
against the binary, rank, and NI numbers and price-feature
diagnostics (the champions' price/usage features, proving the
features were live in the real run). The verdict compares against
binary (pooled 0.375 math, 0.25 code, 0.3125 overall; zero-shot
0.375 math, 0.0625 code), rank (0.375 / 0.25 / 0.3125; zero-shot
0.3125 / 0.125), and NI (0.3125 / 0.1875 / 0.25; zero-shot 0.3125 /
0.1875), and against chance (1/3). Baselines: math multi-net 0.8125,
code heuristic 1.0, chance 1/3.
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
from cross_domain_pricefeat import (
    BINARY_POOLED_CODE, BINARY_POOLED_MATH, BINARY_POOLED_OVERALL,
    BINARY_ZEROSHOT_CODE, BINARY_ZEROSHOT_MATH, NI_POOLED_CODE,
    NI_POOLED_MATH, NI_POOLED_OVERALL, NI_ZEROSHOT_CODE,
    NI_ZEROSHOT_MATH, PRICE_FEATURE_NAMES, PriceFeatCrossDomainPolicy,
    RANK_POOLED_CODE, RANK_POOLED_MATH, RANK_POOLED_OVERALL,
    RANK_ZEROSHOT_CODE, RANK_ZEROSHOT_MATH,
    run_cross_domain_pricefeat_cycle)
from run_cross_domain_net import (_learning_curve, _serialize_record,
                                  _summarize)
from run_design_b import build_probes


def _serialize_record_pf(rec):
    """_serialize_record plus the champions' price/usage features
    (the 6-dim vectors attached by the cycle as diagnostics)."""
    out = _serialize_record(rec)
    out["fat_price_features"] = list(rec.get("fat_price_features") or [])
    out["lean_price_features"] = list(rec.get("lean_price_features") or [])
    return out


def _feature_diagnostics(records):
    """Mean price/usage features of the pooled champions — proof the
    features were live (nonzero on math, zero on code) and a read on
    whether the winners carry the price signal (a lean champion with
    a high avg_cost would be a much-used macro; a lean champion with
    a low avg_cost is a cheap one)."""
    out = {}
    for domain in ("math", "code"):
        rs = [r for r in records if r["domain"] == domain]
        for champ in ("fat_price_features", "lean_price_features"):
            vals = [r[champ] for r in rs if r.get(champ)]
            if not vals:
                continue
            out[f"{domain}_{champ}"] = {
                name: round(sum(v[i] for v in vals) / len(vals), 4)
                for i, name in enumerate(PRICE_FEATURE_NAMES)
            }
    return out


def _run_pooled(seeds, rounds, clean, family, verbose=True):
    """Pooled: fresh price-feat policies, interleaved math+code training."""
    probes = build_probes()
    policy_micro = PriceFeatCrossDomainPolicy(seed=11)
    policy_macro = PriceFeatCrossDomainPolicy(seed=22)
    all_records = []
    for seed in seeds:
        t0 = time.time()
        recs = run_cross_domain_pricefeat_cycle(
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
                      f"agree={rec['micro']['agreement']} "
                      f"lean_pf={rec.get('lean_price_features')}")
            print(f"  pooled s{seed}: {secs}s")
    return all_records, _summarize([_serialize_record_pf(r) for r in all_records])


def _transfer_run(seeds, rounds, clean, family, train_domains):
    """Fresh price-feat policies; train only on train_domains;
    evaluate the other domain zero-shot (tournaments run, no
    training)."""
    probes = build_probes()
    policy_micro = PriceFeatCrossDomainPolicy(seed=11)
    policy_macro = PriceFeatCrossDomainPolicy(seed=22)
    trained_recs = []
    zero_shot_recs = []
    for seed in seeds:
        recs = run_cross_domain_pricefeat_cycle(
            policy_micro, policy_macro, probes,
            random.Random(seed), random.Random(seed),
            rounds=rounds, label="transfer", clean=clean, family=family,
            seed=seed, train=True, train_domains=train_domains)
        trained_recs.extend([r for r in recs
                             if r["domain"] in train_domains])
        recs_z = run_cross_domain_pricefeat_cycle(
            policy_micro, policy_macro, probes,
            random.Random(seed), random.Random(seed),
            rounds=rounds, label="zeroshot", clean=clean, family=family,
            seed=seed, train=False)
        zero_shot_recs.extend([r for r in recs_z
                               if r["domain"] not in train_domains])
    trained_ser = [_serialize_record_pf(r) for r in trained_recs]
    zero_ser = [_serialize_record_pf(r) for r in zero_shot_recs]
    return {
        "train_domains": sorted(train_domains),
        "trained": _summarize(trained_ser),
        "trained_records": trained_ser,
        "zero_shot": _summarize(zero_ser),
        "zero_shot_records": zero_ser,
        "summary": {"trained": _summarize(trained_ser),
                    "zero_shot": _summarize(zero_ser)},
    }


def _verdict(pooled_summary, math_only, code_only, pooled_records):
    """REAL or NULL, with the evidence — and the comparison against
    the BINARY, RANK, and NI tests (the numbers the price features
    have to beat to flip the verdict). Same 'well above chance' bar
    as the binary verdict (chance + 0.15). The per-net dissociation
    is reported alongside, because the combined null (if it holds)
    hides whether the direction conflict is resolved: Net_macro
    lean code->math above chance would mean the price features let
    the net tell the domains apart on lean, and Net_micro fat
    math->code recovering toward 0.875 would mean the NI-era
    degradation (0.625) is repaired."""
    evidence = []
    pooled_math = pooled_summary["math"]["accuracy"]
    pooled_code = pooled_summary["code"]["accuracy"]
    pooled_overall = pooled_summary["pooled"]["accuracy"]
    evidence.append(
        f"pooled math acc {pooled_math} vs binary {BINARY_POOLED_MATH}, "
        f"rank {RANK_POOLED_MATH}, NI {NI_POOLED_MATH} "
        f"(math multi-net baseline {BASELINE_MATH_MULTI_NET_ACC})")
    evidence.append(
        f"pooled code acc {pooled_code} vs binary {BINARY_POOLED_CODE}, "
        f"rank {RANK_POOLED_CODE}, NI {NI_POOLED_CODE} "
        f"(code heuristic baseline {BASELINE_CODE_HEURISTIC_ACC}, ceiling 1.0)")
    evidence.append(
        f"pooled overall acc {pooled_overall} vs binary "
        f"{BINARY_POOLED_OVERALL}, rank {RANK_POOLED_OVERALL}, NI "
        f"{NI_POOLED_OVERALL} vs chance {CHANCE_ACC}")
    zs_math = code_only["zero_shot"]["math"]["accuracy"]
    zs_code = math_only["zero_shot"]["code"]["accuracy"]
    evidence.append(
        f"zero-shot math COMBINED (code-trained nets): {zs_math} vs "
        f"binary {BINARY_ZEROSHOT_MATH}, rank {RANK_ZEROSHOT_MATH}, NI "
        f"{NI_ZEROSHOT_MATH} vs chance {CHANCE_ACC}")
    evidence.append(
        f"zero-shot code COMBINED (math-trained nets): {zs_code} vs "
        f"binary {BINARY_ZEROSHOT_CODE}, rank {RANK_ZEROSHOT_CODE}, NI "
        f"{NI_ZEROSHOT_CODE} vs chance {CHANCE_ACC}")
    zs_math_micro = code_only["zero_shot"]["math"]["net_micro_on_micro"]
    zs_math_macro = code_only["zero_shot"]["math"]["net_macro_on_macro"]
    zs_code_micro = math_only["zero_shot"]["code"]["net_micro_on_micro"]
    zs_code_macro = math_only["zero_shot"]["code"]["net_macro_on_macro"]
    evidence.append(
        f"zero-shot PER-NET: Net_micro fat math->code {zs_code_micro}, "
        f"code->math {zs_math_micro}; Net_macro lean math->code "
        f"{zs_code_macro}, code->math {zs_math_macro}")
    diag = _feature_diagnostics(pooled_records)
    evidence.append(
        f"feature diagnostics (pooled champions): {json.dumps(diag)}")
    real = False
    if pooled_overall is not None and pooled_overall > CHANCE_ACC + 0.15:
        real = True
        evidence.append(
            "pooled overall well above chance — price features flip "
            "the verdict to REAL")
    if zs_math is not None and zs_math > CHANCE_ACC + 0.15:
        real = True
        evidence.append("zero-shot math well above chance — price features transfer")
    if zs_code is not None and zs_code > CHANCE_ACC + 0.15:
        real = True
        evidence.append("zero-shot code well above chance — price features transfer")
    if not real:
        if pooled_overall is not None and pooled_overall > BINARY_POOLED_OVERALL:
            evidence.append(
                f"pooled overall {pooled_overall} beats binary "
                f"{BINARY_POOLED_OVERALL} but not chance + 0.15 — an "
                f"improvement, not a flip")
        else:
            evidence.append(
                f"pooled overall {pooled_overall} does not beat binary "
                f"{BINARY_POOLED_OVERALL} — price features do NOT flip "
                f"the verdict; still NULL")
        if zs_math_macro is not None and zs_math_macro > CHANCE_ACC:
            evidence.append(
                f"but Net_macro lean code->math {zs_math_macro} is above "
                f"chance — the direction conflict may be easing even "
                f"though the combined is null")
        else:
            evidence.append(
                f"Net_macro lean code->math {zs_math_macro} is still at "
                f"or below chance — the direction conflict persists even "
                f"with the price features in the vector")
        if zs_code_micro is not None:
            evidence.append(
                f"Net_micro fat math->code {zs_code_micro} vs binary/rank "
                f"0.875 and NI 0.625 — "
                + ("recovered toward 0.875" if zs_code_micro >= 0.875
                   else "still below the binary/rank 0.875"
                   if zs_code_micro > 0.625
                   else "still at or below the NI-era 0.625"))
    return {"verdict": "REAL" if real else "NULL", "evidence": evidence,
            "feature_diagnostics": diag}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="cross_domain_pricefeat_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rounds = args.rounds

    print(f"== pooled (math+code training, price features), seeds {seeds}, {rounds} rounds ==")
    pooled_recs, pooled_sum = _run_pooled(seeds, rounds, args.clean, args.family)
    pooled_ser = [_serialize_record_pf(r) for r in pooled_recs]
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

    verdict = _verdict(pooled_summary, math_only, code_only, pooled_ser)
    print("VERDICT:", verdict["verdict"])
    for line in verdict["evidence"]:
        print("  -", line)

    out = {
        "signal": "price_usage_features",
        "rounds": rounds, "seeds": seeds,
        "clean": args.clean, "family": args.family,
        "baselines": {
            "math_multi_net_acc": BASELINE_MATH_MULTI_NET_ACC,
            "code_heuristic_acc": BASELINE_CODE_HEURISTIC_ACC,
            "chance_acc": CHANCE_ACC,
        },
        "comparison": {
            "binary": {"pooled_math": BINARY_POOLED_MATH,
                       "pooled_code": BINARY_POOLED_CODE,
                       "pooled_overall": BINARY_POOLED_OVERALL,
                       "zeroshot_math": BINARY_ZEROSHOT_MATH,
                       "zeroshot_code": BINARY_ZEROSHOT_CODE},
            "rank": {"pooled_math": RANK_POOLED_MATH,
                     "pooled_code": RANK_POOLED_CODE,
                     "pooled_overall": RANK_POOLED_OVERALL,
                     "zeroshot_math": RANK_ZEROSHOT_MATH,
                     "zeroshot_code": RANK_ZEROSHOT_CODE},
            "ni": {"pooled_math": NI_POOLED_MATH,
                   "pooled_code": NI_POOLED_CODE,
                   "pooled_overall": NI_POOLED_OVERALL,
                   "zeroshot_math": NI_ZEROSHOT_MATH,
                   "zeroshot_code": NI_ZEROSHOT_CODE},
        },
        "pooled": {"records": pooled_ser, "summary": pooled_summary,
                   "learning_curve": pooled_curve,
                   "feature_diagnostics": verdict["feature_diagnostics"]},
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
