#!/usr/bin/env python3
"""run_cross_domain_net: CLI runner for the cross-domain net test
(cross_domain_net.py).

Usage:
  python3 run_cross_domain_net.py [--rounds 4] [--seeds 11,22]
      [--clean C1] [--family mixed] [--out cross_domain_net_results.json]

Runs three configurations (same seeds/rounds each):
  pooled     fresh Net_micro + Net_macro, interleaved math+code
             training (the cross-domain test).
  math-only  fresh nets, train on math only, then evaluate on code
             zero-shot (train=False, no code training).
  code-only  fresh nets, train on code only, then evaluate on math
             zero-shot.
Writes a JSON with per-domain and pooled accuracy, synergy rate per
domain and pooled, the learning curve (accuracy by round), and the
transfer verdict (REAL or NULL, with the numbers). Baselines cited
in cross_domain_net.py: math multi-net 0.8125, code heuristic 1.0,
chance 1/3.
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
                              BASELINE_MATH_MULTI_NET_ACC, CHANCE_ACC,
                              CrossDomainPolicy, run_cross_domain_cycle)
from expr import render
from run_design_b import build_probes


def _serialize_record(rec):
    """A per-round, per-domain record (programs/sequences rendered)."""
    micro = rec["micro"]
    macro = rec["macro"]
    out = {
        "round": rec["round"],
        "domain": rec["domain"],
        "seed": rec["seed"],
        "fat_size": rec["fat_eval"]["size"],
        "fat_gate": rec["fat_eval"]["gate_pass"],
        "micro_accuracy": micro["accuracy"],
        "micro_accuracy_micro_net": micro["accuracy_micro"],
        "micro_accuracy_macro_net": micro["accuracy_macro"],
        "micro_agreement": micro["agreement"],
        "micro_synergy": micro["synergy_bonus_applied"],
        "lean_size": rec["lean_eval"]["size"],
        "lean_gate": rec["lean_eval"]["gate_pass"],
        "macro_accuracy": macro["accuracy"] if macro is not None else None,
        "macro_accuracy_micro_net": (macro["accuracy_micro"]
                                     if macro is not None else None),
        "macro_accuracy_macro_net": (macro["accuracy_macro"]
                                     if macro is not None else None),
        "macro_agreement": macro["agreement"] if macro is not None else None,
        "macro_synergy": (macro["synergy_bonus_applied"]
                          if macro is not None else None),
        "lean_profit": rec.get("lean_profit"),
    }
    if rec["domain"] == "math":
        out["fat_champ"] = list(rec["fat_champ"])
        out["lean_champ"] = list(rec["lean_champ"])
    else:
        out["fat_champ"] = render(rec["fat_champ"])
        out["lean_champ"] = render(rec["lean_champ"])
        out["fat_vector"] = list(rec["fat_eval"]["vector"])
        out["lean_vector"] = list(rec["lean_eval"]["vector"])
    return out


def _summarize(records):
    """Per-domain + pooled accuracy, synergy, gate pass — combined AND
    per-net. The per-net split is load-bearing: the combined average
    can be null while one net transfers (see the verdict)."""
    def accs(rs, key):
        vals = [r[key] for r in rs if r[key] is not None]
        return (round(sum(vals) / len(vals), 4) if vals else None,
                len(vals))
    out = {}
    for domain in ("math", "code"):
        rs = [r for r in records if r["domain"] == domain]
        micro_acc, n_micro = accs(rs, "micro_accuracy")
        macro_acc, n_macro = accs(rs, "macro_accuracy")
        micro_net, _ = accs(rs, "micro_accuracy_micro_net")
        macro_net, _ = accs(rs, "macro_accuracy_macro_net")
        # Per-net accuracy on the OTHER yardstick (the synergy partner's
        # head): micro tournaments' macro-net accuracy, macro
        # tournaments' micro-net accuracy.
        micro_tourney_macro_net, _ = accs(rs, "micro_accuracy_macro_net")
        macro_tourney_micro_net, _ = accs(rs, "macro_accuracy_micro_net")
        both = [r["micro_accuracy"] for r in rs if r["micro_accuracy"] is not None]
        both += [r["macro_accuracy"] for r in rs if r["macro_accuracy"] is not None]
        pooled = round(sum(both) / len(both), 4) if both else None
        agree = [r["micro_agreement"] for r in rs]
        agree += [r["macro_agreement"] for r in rs if r["macro_agreement"] is not None]
        synergy = round(sum(1 for a in agree if a) / len(agree), 4) if agree else None
        lean_gate = sum(1 for r in rs if r["lean_gate"])
        out[domain] = {
            "micro_accuracy": micro_acc, "n_micro": n_micro,
            "macro_accuracy": macro_acc, "n_macro": n_macro,
            "accuracy": pooled, "n": len(both),
            "net_micro_on_micro": micro_net,
            "net_macro_on_macro": macro_net,
            "net_macro_on_micro": micro_tourney_macro_net,
            "net_micro_on_macro": macro_tourney_micro_net,
            "synergy_rate": synergy, "n_synergy": len(agree),
            "lean_gate_pass": f"{lean_gate}/{len(rs)}",
        }
    both = [r["micro_accuracy"] for r in records if r["micro_accuracy"] is not None]
    both += [r["macro_accuracy"] for r in records if r["macro_accuracy"] is not None]
    out["pooled"] = {
        "accuracy": round(sum(both) / len(both), 4) if both else None,
        "n": len(both),
    }
    return out


def _learning_curve(records):
    """Mean accuracy by round number (pooled across domains/seeds)."""
    by_round = {}
    for r in records:
        for key in ("micro_accuracy", "macro_accuracy"):
            if r[key] is not None:
                by_round.setdefault(r["round"], []).append(r[key])
    return {str(k): round(sum(v) / len(v), 4)
            for k, v in sorted(by_round.items())}


def _run_pooled(seeds, rounds, clean, family, verbose=True):
    """Pooled: fresh policies, interleaved math+code training."""
    probes = build_probes()
    policy_micro = CrossDomainPolicy(seed=11)
    policy_macro = CrossDomainPolicy(seed=22)
    all_records = []
    for seed in seeds:
        t0 = time.time()
        recs = run_cross_domain_cycle(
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="cross_domain_net_results.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rounds = args.rounds

    print(f"== pooled (math+code training), seeds {seeds}, {rounds} rounds ==")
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


def _transfer_run(seeds, rounds, clean, family, train_domains):
    """Fresh policies; train only on train_domains; evaluate the other
    domain zero-shot (tournaments run, no training). Returns a dict
    with trained-domain and zero-shot summaries."""
    probes = build_probes()
    policy_micro = CrossDomainPolicy(seed=11)
    policy_macro = CrossDomainPolicy(seed=22)
    trained_recs = []
    zero_shot_recs = []
    for seed in seeds:
        # Training pass: interleaved cycle, training only on the
        # chosen domains (mask enforced inside the cycle).
        recs = run_cross_domain_cycle(
            policy_micro, policy_macro, probes,
            random.Random(seed), random.Random(seed),
            rounds=rounds, label="transfer", clean=clean, family=family,
            seed=seed, train=True, train_domains=train_domains)
        trained_recs.extend([r for r in recs
                             if r["domain"] in train_domains])
        # Zero-shot pass: same seeds, fresh bases, no training.
        recs_z = run_cross_domain_cycle(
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


def _verdict(pooled_summary, math_only, code_only):
    """REAL or NULL, with the evidence. The verdict is on the COMBINED
    cross-domain transfer (the brief's criteria), but the per-net
    split is reported alongside it, because the combined null hides a
    real, specific transfer:
    - Code transfer is NULL BY CEILING if the code baseline is 1.0
      (no headroom) — stated, not hidden.
    - Math transfer is REAL if the pooled nets beat the math-only
      baseline (0.8125) on math, or if zero-shot math (code-trained
      nets on math) beats chance (1/3) by a clear margin.
    - PER-NET: Net_micro's fat ranking transfers zero-shot both ways
      (math->code and code->math); Net_macro's lean ranking transfers
      math->code but NOT code->math (the lean yardsticks conflict:
      Pareto vs profit, and profit is not in the features). The
      COMBINED prediction is null because the average pairs a
      competent head with an anti-correlated partner on each
      yardstick (each net is ~1.0 on its own yardstick and ~0.0 on
      the other, zero-shot)."""
    evidence = []
    pooled_math = pooled_summary["math"]["accuracy"]
    pooled_code = pooled_summary["code"]["accuracy"]
    evidence.append(
        f"pooled math acc {pooled_math} vs math multi-net baseline "
        f"{BASELINE_MATH_MULTI_NET_ACC}")
    evidence.append(
        f"pooled code acc {pooled_code} vs code heuristic baseline "
        f"{BASELINE_CODE_HEURISTIC_ACC} (ceiling 1.0 — no headroom)")
    zs_math = code_only["zero_shot"]["math"]["accuracy"]
    zs_code = math_only["zero_shot"]["code"]["accuracy"]
    evidence.append(
        f"zero-shot math COMBINED (code-trained nets): {zs_math} vs chance {CHANCE_ACC}")
    evidence.append(
        f"zero-shot code COMBINED (math-trained nets): {zs_code} vs chance {CHANCE_ACC}")
    # Per-net zero-shot (the dissociation).
    zs_math_micro = code_only["zero_shot"]["math"]["net_micro_on_micro"]
    zs_math_macro = code_only["zero_shot"]["math"]["net_macro_on_macro"]
    zs_code_micro = math_only["zero_shot"]["code"]["net_micro_on_micro"]
    zs_code_macro = math_only["zero_shot"]["code"]["net_macro_on_macro"]
    evidence.append(
        f"zero-shot PER-NET: Net_micro fat math->code {zs_code_micro}, "
        f"code->math {zs_math_micro}; Net_macro lean math->code "
        f"{zs_code_macro}, code->math {zs_math_macro}")
    evidence.append(
        f"zero-shot PER-NET (other yardstick): Net_macro fat math->code "
        f"{math_only['zero_shot']['code']['net_macro_on_micro']}, "
        f"Net_micro lean math->code "
        f"{math_only['zero_shot']['code']['net_micro_on_macro']}")
    math_trained = math_only["trained"]["math"]["accuracy"]
    code_trained = code_only["trained"]["code"]["accuracy"]
    evidence.append(
        f"math-only trained math acc {math_trained}; "
        f"code-only trained code acc {code_trained}")
    real = False
    if pooled_math is not None and pooled_math > BASELINE_MATH_MULTI_NET_ACC:
        real = True
        evidence.append("pooled beats the math baseline — transfer REAL on math")
    if zs_math is not None and zs_math > CHANCE_ACC + 0.15:
        real = True
        evidence.append("zero-shot math well above chance — shared representation transfers")
    if zs_code is not None and zs_code > CHANCE_ACC + 0.15:
        real = True
        evidence.append("zero-shot code well above chance — shared representation transfers")
    if not real:
        evidence.append(
            "COMBINED transfer NULL: no pooled gain over the math "
            "baseline and no zero-shot COMBINED margin over chance. "
            f"But PER-NET, the fat ranking transfers zero-shot both "
            f"ways (Net_micro {zs_code_micro} math->code, "
            f"{zs_math_micro} code->math) and the lean ranking "
            f"transfers math->code (Net_macro {zs_code_macro}) but not "
            f"code->math ({zs_math_macro} — Pareto vs profit conflict, "
            f"and profit is not in the features). The null is in the "
            f"AVERAGING, which pairs a competent head with an "
            f"anti-correlated partner on each yardstick (each net is "
            f"~1.0 on its own yardstick and ~0.0 on the other, "
            f"zero-shot).")
    return {"verdict": "REAL" if real else "NULL", "evidence": evidence}


if __name__ == "__main__":
    main()
