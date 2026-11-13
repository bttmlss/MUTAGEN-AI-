#!/usr/bin/env python3
"""run_cross_domain_normimp: CLI runner for the normalized-improvement
unified signal test (cross_domain_normimp.py).

Usage:
  python3 run_cross_domain_normimp.py [--rounds 4] [--seeds 11,22]
      [--clean C1] [--family mixed] [--out cross_domain_normimp_results.json]

Same protocol as run_cross_domain_unified.py, with NI-trained nets:
  pooled     fresh NormImpCrossDomainPolicy nets, interleaved math+code
             training (the NI test).
  math-only  fresh nets, train on math only, then evaluate on code
             zero-shot (train=False, no code training).
  code-only  fresh nets, train on code only, then evaluate on math
             zero-shot.
Writes a JSON with the same shape as cross_domain_unified_results.json
(per-domain and pooled accuracy, synergy rate per domain and pooled,
the learning curve, and the transfer verdict), plus NI diagnostics
(mean NI of the winners, mean NI-best, and the rate at which NI-best
equals the yardstick measured-best). The verdict compares NI against
the rank test's numbers (pooled 0.375 math, 0.25 code, 0.3125 overall;
zero-shot combined 0.3125 math, 0.125 code) and against chance (1/3).
Baselines: math multi-net 0.8125, code heuristic 1.0, chance 1/3.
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
from cross_domain_normimp import (RANK_POOLED_CODE, RANK_POOLED_MATH,
                                  RANK_POOLED_OVERALL, RANK_ZEROSHOT_CODE,
                                  RANK_ZEROSHOT_MATH,
                                  NormImpCrossDomainPolicy,
                                  run_cross_domain_normimp_cycle)
from run_cross_domain_net import (_learning_curve, _serialize_record,
                                  _summarize)
from run_design_b import build_probes


def _ni_fields(tourney):
    """NI fields from one tournament result dict (or None)."""
    if tourney is None:
        return {}
    ni = tourney.get("ni")
    winner_idx = tourney.get("winner_idx")
    eligible = tourney.get("eligible") or []
    ni_winner = (ni[winner_idx] if ni is not None and winner_idx is not None
                 else None)
    ni_best_value = (max(ni[i] for i in eligible)
                     if ni is not None and eligible else None)
    return {
        "ni": list(ni) if ni is not None else None,
        "ni_best_idx": tourney.get("ni_best_idx"),
        "ni_winner": ni_winner,
        "ni_best_value": ni_best_value,
        "ni_best_is_measured_best": tourney.get("ni_best_is_measured_best"),
        "ni_fat": tourney.get("ni_fat"),
        "ni_lean": tourney.get("ni_lean"),
        "base_yardstick": tourney.get("base_yardstick"),
    }


def _serialize_record_ni(rec):
    """_serialize_record plus the NI fields for both tournaments."""
    out = _serialize_record(rec)
    micro = _ni_fields(rec["micro"])
    macro = _ni_fields(rec["macro"])
    for key, val in micro.items():
        out["ni_micro_" + key] = val
    for key, val in macro.items():
        out["ni_macro_" + key] = val
    return out


def _ni_diagnostics(records):
    """Mean NI of the winners, mean NI-best, and the rate at which
    NI-best equals the yardstick measured-best (should be ~1.0 — NI
    is monotonic in the yardstick within a tournament, so the two
    agree up to tie-breaking)."""
    winners = []
    bests = []
    agree = []
    for r in records:
        for prefix in ("ni_micro_", "ni_macro_"):
            w = r.get(prefix + "ni_winner")
            b = r.get(prefix + "ni_best_value")
            a = r.get(prefix + "ni_best_is_measured_best")
            if w is not None:
                winners.append(w)
            if b is not None:
                bests.append(b)
            if a is not None:
                agree.append(1.0 if a else 0.0)
    return {
        "mean_ni_winner": round(sum(winners) / len(winners), 4) if winners else None,
        "mean_ni_best": round(sum(bests) / len(bests), 4) if bests else None,
        "ni_best_is_measured_best_rate":
            round(sum(agree) / len(agree), 4) if agree else None,
        "n_tournaments": len(winners),
    }


def _run_pooled(seeds, rounds, clean, family, verbose=True):
    """Pooled: fresh NI policies, interleaved math+code training."""
    probes = build_probes()
    policy_micro = NormImpCrossDomainPolicy(seed=11)
    policy_macro = NormImpCrossDomainPolicy(seed=22)
    all_records = []
    for seed in seeds:
        t0 = time.time()
        recs = run_cross_domain_normimp_cycle(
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
                      f"ni_micro={rec['micro'].get('ni')}")
            print(f"  pooled s{seed}: {secs}s")
    return all_records, _summarize([_serialize_record_ni(r) for r in all_records])


def _transfer_run(seeds, rounds, clean, family, train_domains):
    """Fresh NI policies; train only on train_domains; evaluate the
    other domain zero-shot (tournaments run, no training)."""
    probes = build_probes()
    policy_micro = NormImpCrossDomainPolicy(seed=11)
    policy_macro = NormImpCrossDomainPolicy(seed=22)
    trained_recs = []
    zero_shot_recs = []
    for seed in seeds:
        recs = run_cross_domain_normimp_cycle(
            policy_micro, policy_macro, probes,
            random.Random(seed), random.Random(seed),
            rounds=rounds, label="transfer", clean=clean, family=family,
            seed=seed, train=True, train_domains=train_domains)
        trained_recs.extend([r for r in recs
                             if r["domain"] in train_domains])
        recs_z = run_cross_domain_normimp_cycle(
            policy_micro, policy_macro, probes,
            random.Random(seed), random.Random(seed),
            rounds=rounds, label="zeroshot", clean=clean, family=family,
            seed=seed, train=False)
        zero_shot_recs.extend([r for r in recs_z
                               if r["domain"] not in train_domains])
    trained_ser = [_serialize_record_ni(r) for r in trained_recs]
    zero_ser = [_serialize_record_ni(r) for r in zero_shot_recs]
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
    the RANK test (the numbers NI has to beat to flip the verdict).
    Same 'well above chance' bar as the binary verdict (chance +
    0.15). The per-net dissociation is reported alongside, because
    the combined null (if it holds) hides whether the direction
    conflict is resolved: Net_macro lean code->math above chance
    would mean the NI signal lets the net tell the domains apart."""
    evidence = []
    pooled_math = pooled_summary["math"]["accuracy"]
    pooled_code = pooled_summary["code"]["accuracy"]
    pooled_overall = pooled_summary["pooled"]["accuracy"]
    evidence.append(
        f"pooled math acc {pooled_math} vs rank {RANK_POOLED_MATH} "
        f"(math multi-net baseline {BASELINE_MATH_MULTI_NET_ACC})")
    evidence.append(
        f"pooled code acc {pooled_code} vs rank {RANK_POOLED_CODE} "
        f"(code heuristic baseline {BASELINE_CODE_HEURISTIC_ACC}, ceiling 1.0)")
    evidence.append(
        f"pooled overall acc {pooled_overall} vs rank "
        f"{RANK_POOLED_OVERALL} vs chance {CHANCE_ACC}")
    zs_math = code_only["zero_shot"]["math"]["accuracy"]
    zs_code = math_only["zero_shot"]["code"]["accuracy"]
    evidence.append(
        f"zero-shot math COMBINED (code-trained nets): {zs_math} vs "
        f"rank {RANK_ZEROSHOT_MATH} vs chance {CHANCE_ACC}")
    evidence.append(
        f"zero-shot code COMBINED (math-trained nets): {zs_code} vs "
        f"rank {RANK_ZEROSHOT_CODE} vs chance {CHANCE_ACC}")
    zs_math_micro = code_only["zero_shot"]["math"]["net_micro_on_micro"]
    zs_math_macro = code_only["zero_shot"]["math"]["net_macro_on_macro"]
    zs_code_micro = math_only["zero_shot"]["code"]["net_micro_on_micro"]
    zs_code_macro = math_only["zero_shot"]["code"]["net_macro_on_macro"]
    evidence.append(
        f"zero-shot PER-NET: Net_micro fat math->code {zs_code_micro}, "
        f"code->math {zs_math_micro}; Net_macro lean math->code "
        f"{zs_code_macro}, code->math {zs_math_macro}")
    diag = _ni_diagnostics(pooled_records)
    evidence.append(
        f"NI diagnostics (pooled): mean NI of winners "
        f"{diag['mean_ni_winner']}, mean NI-best {diag['mean_ni_best']}, "
        f"NI-best == yardstick measured-best "
        f"{diag['ni_best_is_measured_best_rate']} over "
        f"{diag['n_tournaments']} tournaments")
    real = False
    if pooled_overall is not None and pooled_overall > CHANCE_ACC + 0.15:
        real = True
        evidence.append("pooled overall well above chance — NI flips the verdict to REAL")
    if zs_math is not None and zs_math > CHANCE_ACC + 0.15:
        real = True
        evidence.append("zero-shot math well above chance — NI transfers")
    if zs_code is not None and zs_code > CHANCE_ACC + 0.15:
        real = True
        evidence.append("zero-shot code well above chance — NI transfers")
    if not real:
        if pooled_overall is not None and pooled_overall > RANK_POOLED_OVERALL:
            evidence.append(
                f"pooled overall {pooled_overall} beats rank "
                f"{RANK_POOLED_OVERALL} but not chance + 0.15 — an "
                f"improvement, not a flip")
        else:
            evidence.append(
                f"pooled overall {pooled_overall} does not beat rank "
                f"{RANK_POOLED_OVERALL} — NI does NOT flip the verdict; "
                f"still NULL")
        if zs_math_macro is not None and zs_math_macro > CHANCE_ACC:
            evidence.append(
                f"but Net_macro lean code->math {zs_math_macro} is above "
                f"chance — the direction conflict may be easing even "
                f"though the combined is null")
        else:
            evidence.append(
                f"Net_macro lean code->math {zs_math_macro} is still at "
                f"or below chance — the direction conflict persists: "
                f"math profit depends on marketplace prices not in the "
                f"features, so the net still cannot tell the domains "
                f"apart on lean")
    return {"verdict": "REAL" if real else "NULL", "evidence": evidence,
            "ni_diagnostics": diag}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="cross_domain_normimp_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rounds = args.rounds

    print(f"== pooled (math+code training, NI signal), seeds {seeds}, {rounds} rounds ==")
    pooled_recs, pooled_sum = _run_pooled(seeds, rounds, args.clean, args.family)
    pooled_ser = [_serialize_record_ni(r) for r in pooled_recs]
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
        "signal": "normalized_improvement",
        "rounds": rounds, "seeds": seeds,
        "clean": args.clean, "family": args.family,
        "baselines": {
            "math_multi_net_acc": BASELINE_MATH_MULTI_NET_ACC,
            "code_heuristic_acc": BASELINE_CODE_HEURISTIC_ACC,
            "chance_acc": CHANCE_ACC,
        },
        "rank_comparison": {
            "rank_pooled_math": RANK_POOLED_MATH,
            "rank_pooled_code": RANK_POOLED_CODE,
            "rank_pooled_overall": RANK_POOLED_OVERALL,
            "rank_zeroshot_math": RANK_ZEROSHOT_MATH,
            "rank_zeroshot_code": RANK_ZEROSHOT_CODE,
        },
        "pooled": {"records": pooled_ser, "summary": pooled_summary,
                   "learning_curve": pooled_curve,
                   "ni_diagnostics": verdict["ni_diagnostics"]},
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
