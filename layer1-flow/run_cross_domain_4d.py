#!/usr/bin/env python3
"""run_cross_domain_4d: CLI runner for the four-domain cross-domain
net test (cross_domain_4d.py).

Usage:
  PYTHONHASHSEED=0 python3 run_cross_domain_4d.py [--rounds 4]
      [--seeds 11,22] [--clean C1] [--family mixed]
      [--out cross_domain_4d_results.json] [--no-strips]

Same protocol as run_cross_domain_pricefeat.py, extended to four
domains (math, code, calculus, physics), seeds 11 and 22, 4 rounds
each:
  pooled     fresh FourDomainPolicy nets, interleaved 4-domain
             training.
  math-only / code-only / calculus-only / physics-only
             fresh nets, train on one domain only, then evaluate
             the other three zero-shot (train=False, no training
             on the target domains).
Writes a JSON with the same shape as
cross_domain_pricefeat_results.json (per-domain and pooled
accuracy, synergy rate per domain and pooled, the learning curve,
and the transfer verdict), extended with calculus/physics keys,
plus a comparison block against the 2-domain price-features
numbers (pooled overall 0.625, zero-shot code 0.8125, zero-shot
math 0.5) AND against the CORRECTED chance (pf_metrics: accuracy
is scored only among gate-passing candidates, so the real chance
is ~0.47-0.48 overall, not 1/3) and the chance-corrected skill
metric (accuracy minus mean 1/k over tournaments with k>=2
eligible; 0 = chance). By default also updates
cross_domain_strips.json with the 4x4 table (the 5th domain
"other" stays "no data yet").

VERDICT (pre-registered before the run): REAL iff the pooled
overall accuracy beats the corrected chance (mean 1/k over ALL
tournaments, k=1 counting as 1.0) by more than 0.15 AND the pooled
skill (k>=2 tournaments) is positive. Otherwise NULL. The
per-net dissociation and the per-domain zero-shot numbers are
reported alongside, because the combined null (if it holds) hides
whether any single net or direction transfers.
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

from cross_domain_4d import (DOMAINS_4D, FourDomainPolicy,
                             run_cross_domain_4d_cycle)
from cross_domain_net import (BASELINE_CODE_HEURISTIC_ACC,
                              BASELINE_MATH_MULTI_NET_ACC, CHANCE_ACC)
from cross_domain_pricefeat import PRICE_FEATURE_NAMES
from expr import render
from pf_metrics import skill
from run_cross_domain_net import _learning_curve
from run_design_b import build_probes
from run_engine_e import build_calc7
from run_engine_p import build_phys7

# 2-domain price-features numbers being compared against (shipped,
# cross_domain_pricefeat_results.json).
PF_POOLED_OVERALL = 0.625
PF_POOLED_MATH = 0.4375
PF_POOLED_CODE = 0.8125
PF_ZEROSHOT_MATH = 0.5
PF_ZEROSHOT_CODE = 0.8125
# Corrected chance from Claude's Nov 11 verification (20-init
# re-run, confirmed in-workspace): real chance ~0.47-0.48 overall,
# not 1/3. The runner ALSO computes the corrected chance from this
# run's own tournaments (mean 1/k); this constant is the prior
# expectation, not the bar.
CORRECTED_CHANCE_PRIOR = 0.475

STRIPS_JSON = os.path.join(HERE, "cross_domain_strips.json")


def _serialize_record(rec):
    """A per-round, per-domain record (programs/sequences rendered),
    same shape as the pricefeat serializer plus calculus/physics
    extras (complexity vectors, calc/phys scores) and the eligible
    counts (so skill is recomputable from the JSON)."""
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
        "micro_eligible_n": len(micro["eligible"]),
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
        "macro_eligible_n": (len(macro["eligible"])
                             if macro is not None else 0),
        "lean_profit": rec.get("lean_profit"),
        "fat_price_features": list(rec.get("fat_price_features") or []),
        "lean_price_features": list(rec.get("lean_price_features") or []),
    }
    if rec["domain"] == "code":
        out["fat_champ"] = render(rec["fat_champ"])
        out["lean_champ"] = render(rec["lean_champ"])
        out["fat_vector"] = list(rec["fat_eval"]["vector"])
        out["lean_vector"] = list(rec["lean_eval"]["vector"])
    else:
        out["fat_champ"] = list(rec["fat_champ"])
        out["lean_champ"] = list(rec["lean_champ"])
    if "vector" in rec["fat_eval"]:
        out["fat_vector"] = list(rec["fat_eval"]["vector"])
    if "vector" in rec["lean_eval"]:
        out["lean_vector"] = list(rec["lean_eval"]["vector"])
    if rec["domain"] == "calculus":
        out["fat_calc_score"] = round(rec["fat_eval"]["calc_score"], 3)
        out["lean_calc_score"] = round(rec["lean_eval"]["calc_score"], 3)
    if rec["domain"] == "physics":
        out["fat_phys_score"] = rec["fat_eval"]["phys_score"]
        out["lean_phys_score"] = rec["lean_eval"]["phys_score"]
    return out


def _summarize(records):
    """Per-domain + pooled accuracy, synergy, gate pass — combined
    AND per-net. Same shape as run_cross_domain_net._summarize,
    generalized from 2 domains to 4. Domains with no records get
    None accuracies and n=0."""
    def accs(rs, key):
        vals = [r[key] for r in rs if r[key] is not None]
        return (round(sum(vals) / len(vals), 4) if vals else None,
                len(vals))
    out = {}
    for domain in DOMAINS_4D:
        rs = [r for r in records if r["domain"] == domain]
        micro_acc, n_micro = accs(rs, "micro_accuracy")
        macro_acc, n_macro = accs(rs, "macro_accuracy")
        micro_net, _ = accs(rs, "micro_accuracy_micro_net")
        macro_net, _ = accs(rs, "macro_accuracy_macro_net")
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


def _corrected_chance_all(records):
    """Mean 1/k over ALL tournaments (micro + macro), where k is the
    number of eligible candidates and a k=1 tournament counts as
    1.0 (auto-correct). This is the true expected accuracy of a
    random pick over the tournaments actually run — the chance level
    the raw accuracy must be compared against. Returns
    (chance, n_tournaments) or (None, 0)."""
    ks = []
    for r in records:
        for key in ("micro", "macro"):
            t = r.get(key)
            if t is None or t.get("accuracy") is None:
                continue
            k = len(t["eligible"])
            if k >= 1:
                ks.append(1.0 / k)
    if not ks:
        return None, 0
    return round(sum(ks) / len(ks), 4), len(ks)


def _skill_summary(raw_records):
    """Chance-corrected skill (pf_metrics.skill) over the raw cycle
    records: overall, per domain, and per domain x yardstick.
    skill = accuracy - mean(1/k) over tournaments with k>=2
    eligible; 0 = chance."""
    out = {"all": skill(raw_records)}
    for d in DOMAINS_4D:
        out[d] = skill(raw_records, domain=d)
        for w in ("micro", "macro"):
            out[f"{d}_{w}"] = skill(raw_records, domain=d, which=w)
    return out


def _feature_diagnostics(records):
    """Mean price/usage features of the pooled champions — proof the
    features were live on math (nonzero) and zero on code/calculus/
    physics (no marketplace in those domains)."""
    out = {}
    for domain in DOMAINS_4D:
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


def _run_cycle(policy_micro, policy_macro, seeds, rounds, clean, family,
               label, train, train_domains):
    """Run the 4-domain cycle for each seed; return raw records."""
    all_records = []
    for seed in seeds:
        t0 = time.time()
        probes = build_probes()
        calc_probes = build_calc7()
        phys_probes, phys_expected = build_phys7()
        recs = run_cross_domain_4d_cycle(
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
    """Pooled: fresh policies, interleaved 4-domain training."""
    policy_micro = FourDomainPolicy(seed=11)
    policy_macro = FourDomainPolicy(seed=22)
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
                  f"agree={rec['micro']['agreement']}", flush=True)
    return recs


def _transfer_run(seeds, rounds, clean, family, train_domains):
    """Fresh policies; train only on train_domains; evaluate the
    other domains zero-shot (tournaments run, no training)."""
    policy_micro = FourDomainPolicy(seed=11)
    policy_macro = FourDomainPolicy(seed=22)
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


def _verdict(pooled_summary, pooled_raw, pooled_ser, singles):
    """REAL or NULL, pre-registered bar: pooled overall accuracy
    beats the CORRECTED chance (mean 1/k over all tournaments) by
    more than 0.15 AND the pooled skill (k>=2) is positive.
    Evidence reports BOTH raw accuracy vs corrected chance AND the
    skill metric, plus the comparison against the 2-domain
    price-features numbers and the per-net dissociation."""
    evidence = []
    pooled_overall = pooled_summary["pooled"]["accuracy"]
    corr_chance, n_t = _corrected_chance_all(pooled_raw)
    sk = _skill_summary(pooled_raw)["all"]
    evidence.append(
        f"pooled overall acc {pooled_overall} (n={pooled_summary['pooled']['n']}) "
        f"vs 2-domain pricefeat {PF_POOLED_OVERALL}; per-domain pooled: "
        + ", ".join(f"{d} {pooled_summary[d]['accuracy']}"
                    for d in DOMAINS_4D)
        + f" (2-domain: math {PF_POOLED_MATH}, code {PF_POOLED_CODE})")
    evidence.append(
        f"corrected chance (mean 1/k over all {n_t} pooled tournaments) "
        f"{corr_chance} vs naive chance {CHANCE_ACC} and prior "
        f"{CORRECTED_CHANCE_PRIOR}; raw margin over corrected chance "
        f"{round(pooled_overall - corr_chance, 4) if pooled_overall is not None and corr_chance is not None else None}")
    evidence.append(
        f"pooled SKILL (acc - mean 1/k, k>=2 only; 0 = chance): "
        f"{sk['skill']} (acc {sk['acc']} vs chance {sk['chance']}, "
        f"n={sk['n']}, se={sk['se']})")
    # Zero-shot combined per target domain (mean over the three
    # source configs that did not train on it).
    for target in DOMAINS_4D:
        zs_accs = []
        for src, run in singles.items():
            if src == target:
                continue
            a = run["zero_shot"][target]["accuracy"]
            if a is not None:
                zs_accs.append(a)
        zs = round(sum(zs_accs) / len(zs_accs), 4) if zs_accs else None
        pf = {("math"): PF_ZEROSHOT_MATH, ("code"): PF_ZEROSHOT_CODE}.get(target)
        evidence.append(
            f"zero-shot COMBINED -> {target}: {zs} (mean over "
            f"{len(zs_accs)} source configs: {zs_accs})"
            + (f" vs 2-domain pricefeat {pf}" if pf is not None else
               " (new domain — no 2-domain number)"))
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
            "skill is positive — the combined stays REAL with four domains")
    else:
        evidence.append(
            "pooled overall does NOT beat corrected chance by >0.15 with "
            "positive skill — the combined goes back to NULL with four "
            "domains (raw accuracy and/or skill at chance)")
    return {"verdict": "REAL" if real else "NULL", "evidence": evidence,
            "feature_diagnostics": diag,
            "corrected_chance_all": corr_chance,
            "corrected_chance_n_tournaments": n_t,
            "skill_pooled": sk}


def build_strips_4d(results):
    """Build the 4x4 (+other) strips tables from the 4-domain
    results. Cells (source -> target): the diagonal is the
    single-domain run's TRAINED summary for that domain; the
    off-diagonal is that source run's ZERO-SHOT summary for the
    target. Cells involving 'other' are None ('no data yet').
    Returns the strips dict in the cross_domain_strips.json shape."""
    singles = results["singles"]
    tables = {}
    for name, key, n_key in (
            ("combined", "accuracy", "n"),
            ("net_micro", "net_micro_on_micro", "n_micro"),
            ("net_macro", "net_macro_on_macro", "n_macro")):
        cells = {}
        for s in DOMAINS_4D:
            for t in DOMAINS_4D:
                if s == t:
                    summ = singles[s]["trained"][s]
                else:
                    summ = singles[s]["zero_shot"][t]
                acc = summ.get(key)
                if acc is None:
                    cells[f"{s}->{t}"] = None
                else:
                    cell = {"accuracy": acc, "n": summ.get(n_key)}
                    if name == "combined":
                        cell["synergy_rate"] = summ.get("synergy_rate")
                        cell["lean_gate_pass"] = summ.get("lean_gate_pass")
                    cells[f"{s}->{t}"] = cell
        # 'other' row/column: no data yet.
        for s in list(DOMAINS_4D) + ["other"]:
            for t in list(DOMAINS_4D) + ["other"]:
                if s == "other" or t == "other":
                    cells[f"{s}->{t}"] = None
        tables[name] = {
            "title": {
                "combined": "COMBINED prediction (average of both nets + synergy bonus)",
                "net_micro": "Net_micro — fat ranking (its own yardstick)",
                "net_macro": "Net_macro — lean ranking (its own yardstick)",
            }[name],
            "cells": cells,
        }
    return {
        "source": "cross_domain_4d_results.json",
        "rounds": results["rounds"],
        "seeds": results["seeds"],
        "domains": list(DOMAINS_4D) + ["other"],
        "baselines": results["baselines"],
        "verdict": results["verdict"]["verdict"],
        "corrected_chance_all": results["verdict"].get("corrected_chance_all"),
        "skill_pooled": results["verdict"].get("skill_pooled"),
        "tables": tables,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", default="11,22")
    ap.add_argument("--clean", default="C1")
    ap.add_argument("--family", default="mixed")
    ap.add_argument("--out", default="cross_domain_4d_results.json")
    ap.add_argument("--no-strips", action="store_true",
                    help="skip updating cross_domain_strips.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rounds = args.rounds

    print(f"== pooled (math+code+calculus+physics training), seeds {seeds}, {rounds} rounds ==", flush=True)
    pooled_recs = _run_pooled(seeds, rounds, args.clean, args.family)
    pooled_ser = [_serialize_record(r) for r in pooled_recs]
    pooled_summary = _summarize(pooled_ser)
    pooled_curve = _learning_curve(pooled_ser)
    pooled_skill = _skill_summary(pooled_recs)
    print("pooled summary:", json.dumps(pooled_summary), flush=True)
    print("pooled skill:", json.dumps(pooled_skill), flush=True)
    print("pooled learning curve (acc by round):", json.dumps(pooled_curve), flush=True)

    singles = {}
    for domain in DOMAINS_4D:
        print(f"== {domain}-only training, other three zero-shot ==", flush=True)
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
        "signal": "price_usage_features_4d",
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
            "pricefeat_2d": {
                "pooled_math": PF_POOLED_MATH,
                "pooled_code": PF_POOLED_CODE,
                "pooled_overall": PF_POOLED_OVERALL,
                "zeroshot_math": PF_ZEROSHOT_MATH,
                "zeroshot_code": PF_ZEROSHOT_CODE,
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
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", flush=True)

    if not args.no_strips:
        strips = build_strips_4d(out)
        with open(STRIPS_JSON, "w") as f:
            json.dump(strips, f, indent=1, default=str)
        print(f"wrote {STRIPS_JSON}", flush=True)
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
