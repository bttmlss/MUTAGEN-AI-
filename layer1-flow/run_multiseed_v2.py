#!/usr/bin/env python3
"""run_multiseed_v2: aggregate the 4-domain v2 loop runs across
FIVE seeds (11, 22, 33, 44, 55) into one multiseed result file.

Data gathering only — no loop, marketplace, gate, bounty, or
recording rule is changed here. The two input files are read-only:

  cross_domain_4d_loop_v2_results.json            (seeds 11, 22)
  cross_domain_4d_loop_v2_seeds334455_results.json (seeds 33, 44, 55)

Usage:
  PYTHONHASHSEED=0 python3 run_multiseed_v2.py
      [--inputs cross_domain_4d_loop_v2_results.json,
                  cross_domain_4d_loop_v2_seeds334455_results.json]
      [--out cross_domain_4d_loop_v2_multiseed_results.json]

Every number is RECOMPUTED FROM THE RAW RECORDS, never averaged
across the two files' headline numbers:

  - pooled accuracy: _summarize() over the concatenated serialized
    pooled records (same function the runners use).
  - corrected chance: mean 1/k over all tournaments, k from
    micro/macro_eligible_n (k=1 counts as 1.0) — same formula as
    _corrected_chance_all.
  - skill: pf_metrics.skill over raw-like records rebuilt from the
    serialized records (accuracy + eligible count are all skill
    needs), same formula the runners use.
  - zero-shot combined: per (source, target) accuracy recomputed
    from the concatenated zero-shot records, then combined per
    target as the mean of the three per-source accuracies (same
    convention as the runners), n = sum of per-source ns.
  - strips: build_strips_4d() over the aggregated singles summaries
    (same function the runners use).
  - banks: last-round loop_bank_size per (domain, seed), same logic
    as the v2 runner's _bank_fill_summary.

The 11+22 subset and the 33+44+55 subset are aggregated by the
same code path and embedded for comparison; test_multiseed_v2.py
proves the 11+22 subset reproduces the v2 headlines exactly
(pooled 0.4615, margin -0.0161, skill -0.0198) and the fresh-only
subset reproduces its headlines (pooled 0.4605, margin +0.0219,
skill +0.0249).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from cross_domain_4d import DOMAINS_4D
from cross_domain_net import (BASELINE_CODE_HEURISTIC_ACC,
                              BASELINE_MATH_MULTI_NET_ACC, CHANCE_ACC)
from pf_metrics import skill as pf_skill
from run_cross_domain_4d import (_feature_diagnostics, _summarize,
                                 build_strips_4d)
from run_cross_domain_net import _learning_curve

V2_1122_FILE = "cross_domain_4d_loop_v2_results.json"
V2_FRESH_FILE = "cross_domain_4d_loop_v2_seeds334455_results.json"
DEFAULT_OUT = "cross_domain_4d_loop_v2_multiseed_results.json"

# Published comparison numbers (same constants the v2 runner uses).
MKT = {"pooled": 0.5938, "math": 0.5625, "code": 0.8125,
       "calculus": 0.4375, "physics": 0.5625, "chance": 0.4349,
       "skill": 0.1723, "math_macro_skill": -0.2292,
       "physics_skill": 0.125, "zeroshot_pooled": 0.5677,
       "verdict": "REAL"}
LOOP_V1 = {"pooled": 0.5227, "math": 0.375, "code": 0.9167,
           "calculus": 0.25, "physics": 0.5, "chance": 0.4205,
           "skill": 0.1154, "math_macro_skill": 0.0417,
           "physics_skill": 0.1667, "zeroshot_pooled": 0.5417,
           "verdict": "NULL"}


def _raw_like(ser_records):
    """Rebuild the minimal raw-record shape pf_metrics.skill needs
    from serialized records: each tournament is (accuracy, k) and
    skill only uses those two. Macro tournaments with no champion
    (accuracy None) are skipped, exactly as the raw path skips a
    macro of None."""
    out = []
    for r in ser_records:
        raw = {"domain": r["domain"]}
        micro = r.get("micro_accuracy")
        if micro is not None:
            raw["micro"] = {"accuracy": micro,
                            "eligible": [None] * int(r["micro_eligible_n"])}
        macro = r.get("macro_accuracy")
        if macro is not None:
            raw["macro"] = {"accuracy": macro,
                            "eligible": [None] * int(r["macro_eligible_n"])}
        out.append(raw)
    return out


def _corrected_chance(ser_records):
    """Mean 1/k over ALL tournaments (micro + macro), k from the
    eligible counts, k=1 counting as 1.0. Same formula as
    _corrected_chance_all in run_cross_domain_4d."""
    ks = []
    for r in ser_records:
        for acc_key, n_key in (("micro_accuracy", "micro_eligible_n"),
                               ("macro_accuracy", "macro_eligible_n")):
            if r.get(acc_key) is None:
                continue
            k = int(r[n_key])
            if k >= 1:
                ks.append(1.0 / k)
    if not ks:
        return None, 0
    return round(sum(ks) / len(ks), 4), len(ks)


def _skill_summary_ser(ser_records):
    """Chance-corrected skill over serialized records, via the same
    pf_metrics.skill the runners use (through _raw_like)."""
    raw = _raw_like(ser_records)
    out = {"all": pf_skill(raw)}
    for d in DOMAINS_4D:
        out[d] = pf_skill(raw, domain=d)
        for w in ("micro", "macro"):
            out[f"{d}_{w}"] = pf_skill(raw, domain=d, which=w)
    return out


def _lean_profit_summary(ser_records):
    """Mean lean profit / avg_cost per domain over serialized pooled
    records. Same logic as the v2 runner's _lean_profit_summary."""
    out = {}
    for d in DOMAINS_4D:
        profits = [r["lean_profit"] for r in ser_records
                   if r["domain"] == d and r.get("lean_profit") is not None]
        costs = [r["lean_avg_cost"] for r in ser_records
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


def _bank_fill_summary(ser_records):
    """Per-domain, per-seed bank fill at the END of the pooled run
    (last round's loop_bank_size). Same logic as the v2 runner's
    _bank_fill_summary, operating on serialized records (which carry
    the 'loop' dict)."""
    out = {}
    for d in DOMAINS_4D:
        per_seed = {}
        for seed in sorted({r["seed"] for r in ser_records
                            if r["domain"] == d}):
            rs = [r for r in ser_records
                  if r["domain"] == d and r["seed"] == seed]
            last = rs[-1]
            per_seed[str(seed)] = {
                "loop_bank_size": last["loop"]["loop_bank_size"],
                "loop_bank": last["loop"]["loop_bank"],
                "simplify_banked": last["loop"].get("simplify_banked"),
            }
        vias = {}
        for r in ser_records:
            if r["domain"] == d:
                vias[r["loop"]["advanced_via"]] = \
                    vias.get(r["loop"]["advanced_via"], 0) + 1
        crunch_names = sum(
            1 for r in ser_records
            if r["domain"] == d and r["loop"]["crunch"].get("name"))
        crunch_reasons = {}
        for r in ser_records:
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


def pooled_numbers(ser_records):
    """The pooled headline numbers for one set of serialized pooled
    records: accuracy, n, corrected chance, margin vs chance, skill.
    Used for the full five-seed set, for each subset, and per seed."""
    summary = _summarize(ser_records)
    pooled = summary["pooled"]
    chance, n_t = _corrected_chance(ser_records)
    sk = _skill_summary_ser(ser_records)
    acc = pooled["accuracy"]
    return {
        "accuracy": acc,
        "n": pooled["n"],
        "corrected_chance": chance,
        "n_tournaments": n_t,
        "margin": (round(acc - chance, 4)
                   if acc is not None and chance is not None else None),
        "skill": sk["all"],
        "skill_by_domain": sk,
        "summary": summary,
        "learning_curve": _learning_curve(ser_records),
    }


def aggregate(input_paths):
    """Aggregate the v2 loop results in input_paths (each a runner
    output JSON) into one multiseed results dict, same shape as a
    runner output plus 'sources', 'per_seed', and subset blocks."""
    docs = []
    for p in input_paths:
        with open(p) as f:
            docs.append(json.load(f))
    seeds = []
    for d in docs:
        seeds.extend(d["seeds"])
    seeds = sorted(set(seeds))
    rounds = docs[0]["rounds"]

    pooled_ser = []
    for d in docs:
        pooled_ser.extend(d["pooled"]["records"])
    pooled = pooled_numbers(pooled_ser)

    singles_out = {}
    for domain in DOMAINS_4D:
        trained_ser = []
        zero_ser = []
        for d in docs:
            trained_ser.extend(d["singles"][domain]["trained_records"])
            zero_ser.extend(d["singles"][domain]["zero_shot_records"])
        trained = _summarize(trained_ser)
        zero = _summarize(zero_ser)
        singles_out[domain] = {
            "train_domains": [domain],
            "trained": trained,
            "trained_records": trained_ser,
            "zero_shot": zero,
            "zero_shot_records": zero_ser,
            "summary": {"trained": trained, "zero_shot": zero},
        }

    # Zero-shot combined per target (same convention as the runners:
    # mean of the per-source accuracies, n = sum of per-source ns).
    zero_shot_combined = {}
    for target in DOMAINS_4D:
        accs = []
        ns = []
        for src in DOMAINS_4D:
            if src == target:
                continue
            a = singles_out[src]["zero_shot"][target]["accuracy"]
            if a is not None:
                accs.append(a)
                ns.append(singles_out[src]["zero_shot"][target]["n"])
        zero_shot_combined[target] = {
            "accuracy": round(sum(accs) / len(accs), 4) if accs else None,
            "n": sum(ns),
            "per_source": {src: singles_out[src]["zero_shot"][target]["accuracy"]
                           for src in DOMAINS_4D if src != target},
        }
    zero_all = [v["accuracy"] for v in zero_shot_combined.values()
                if v["accuracy"] is not None]
    zero_shot_combined["pooled"] = {
        "accuracy": round(sum(zero_all) / len(zero_all), 4)
                    if zero_all else None,
        "n": sum(v["n"] for v in zero_shot_combined.values()
                 if isinstance(v, dict) and "n" in v),
    }

    # Per-seed breakdown: pooled numbers for each seed alone.
    per_seed = {}
    for seed in seeds:
        rs = [r for r in pooled_ser if r["seed"] == seed]
        per_seed[str(seed)] = pooled_numbers(rs)

    # Subset blocks, computed by the same code path (for comparison
    # and for the tests to prove exact reproduction of the published
    # headlines). Keyed by the seed set of each input file actually
    # passed; a subset absent from this aggregation is None, and the
    # evidence lines below tolerate that (single-file aggregation is
    # only used by the reproduction tests).
    subsets = {}
    for path in input_paths:
        with open(path) as f:
            sub_doc = json.load(f)
        sub_ser = list(sub_doc["pooled"]["records"])
        key = "seeds_" + "_".join(str(s) for s in sub_doc["seeds"])
        subsets[key] = pooled_numbers(sub_ser)

    def _sub(name):
        return subsets.get(name) or {
            "accuracy": None, "n": 0, "corrected_chance": None,
            "margin": None,
            "skill": {"skill": None, "acc": None, "chance": None,
                      "n": 0, "se": None},
            "skill_by_domain": {},
            "summary": {d: {"accuracy": None} for d in DOMAINS_4D},
        }

    s1122 = _sub("seeds_11_22")
    sfresh = _sub("seeds_33_44_55")

    profits = _lean_profit_summary(pooled_ser)
    banks = _bank_fill_summary(pooled_ser)
    diag = _feature_diagnostics(pooled_ser)

    acc = pooled["accuracy"]
    chance = pooled["corrected_chance"]
    sk = pooled["skill"]
    real = bool(acc is not None and chance is not None
                and acc > chance + 0.15
                and sk["skill"] is not None and sk["skill"] > 0)
    sk_by_domain = pooled["skill_by_domain"]

    def _sk(sub, key):
        """Skill value from a (possibly placeholder) subset, None-safe."""
        try:
            return sub["skill_by_domain"][key]["skill"]
        except (KeyError, TypeError):
            return None

    evidence = []
    evidence.append(
        f"pooled overall acc {acc} (n={pooled['n']}, seeds {seeds}) vs "
        f"11+22 subset {s1122['accuracy']} (n={s1122['n']}), fresh-only "
        f"{sfresh['accuracy']} (n={sfresh['n']}), v1 loop "
        f"{LOOP_V1['pooled']}, market {MKT['pooled']}; per-domain pooled: "
        + ", ".join(f"{d} {pooled['summary'][d]['accuracy']}"
                    for d in DOMAINS_4D))
    evidence.append(
        f"corrected chance (mean 1/k over all {pooled['n_tournaments']} "
        f"pooled tournaments) {chance} vs 11+22 subset "
        f"{s1122['corrected_chance']}, fresh-only "
        f"{sfresh['corrected_chance']}, v1 loop {LOOP_V1['chance']}, "
        f"market {MKT['chance']}; raw margin over corrected chance "
        f"{pooled['margin']} (bar: +0.15; 11+22 margin "
        f"{s1122['margin']}, fresh-only margin {sfresh['margin']}, "
        f"v1 loop margin "
        f"{round(LOOP_V1['pooled'] - LOOP_V1['chance'], 4)}, market margin "
        f"{round(MKT['pooled'] - MKT['chance'], 4)})")
    evidence.append(
        f"pooled SKILL (acc - mean 1/k, k>=2 only; 0 = chance): "
        f"{sk['skill']} (acc {sk['acc']} vs chance {sk['chance']}, "
        f"n={sk['n']}, se={sk['se']}) vs 11+22 subset "
        f"{s1122['skill']['skill']}, fresh-only "
        f"{sfresh['skill']['skill']}, v1 loop skill {LOOP_V1['skill']}, "
        f"market skill {MKT['skill']}")
    evidence.append(
        f"math macro skill (the lean direction conflict): "
        f"{sk_by_domain['math_macro']['skill']} "
        f"(acc {sk_by_domain['math_macro']['acc']} vs chance "
        f"{sk_by_domain['math_macro']['chance']}, "
        f"n={sk_by_domain['math_macro']['n']}) vs 11+22 subset "
        f"{_sk(s1122, 'math_macro')}, fresh-only "
        f"{_sk(sfresh, 'math_macro')}, v1 loop "
        f"{LOOP_V1['math_macro_skill']}, market "
        f"{MKT['math_macro_skill']}; math skill "
        f"{sk_by_domain['math']['skill']}; physics skill "
        f"{sk_by_domain['physics']['skill']} vs 11+22 subset "
        f"{_sk(s1122, 'physics')}, fresh-only "
        f"{_sk(sfresh, 'physics')}, v1 loop "
        f"{LOOP_V1['physics_skill']}, market {MKT['physics_skill']}; "
        f"physics micro skill "
        f"{sk_by_domain['physics_micro']['skill']}; physics macro skill "
        f"{sk_by_domain['physics_macro']['skill']}; calculus micro skill "
        f"{sk_by_domain['calculus_micro']['skill']}")
    evidence.append(
        # NOTE: serialized records carry lean_profit but NOT
        # lean_avg_cost (the serializer never stored it), so avg_cost
        # is honestly None here — the profit itself is the diagnostic.
        f"lean profits (diagnostic; avg_cost not stored in serialized "
        f"records): "
        + "; ".join(f"{d} mean {profits[d]['mean_lean_profit']} "
                    f"(n={profits[d]['n']}, "
                    f"all_negative={profits[d]['all_negative']})"
                    for d in DOMAINS_4D))
    evidence.append(
        "bank fill (loop banks, cap 8, end of pooled run): "
        + "; ".join(f"{d} max {banks[d]['max_bank_size']}/8 "
                    f"(filled={banks[d]['bank_filled']}, "
                    f"crunch-banked {banks[d]['crunch_banked_rounds']} rounds)"
                    for d in DOMAINS_4D))
    for target in DOMAINS_4D:
        zs = zero_shot_combined[target]
        evidence.append(
            f"zero-shot COMBINED -> {target}: {zs['accuracy']} "
            f"(n={zs['n']}, per source {zs['per_source']})")
    evidence.append(
        f"zero-shot pooled: {zero_shot_combined['pooled']['accuracy']} "
        f"(n={zero_shot_combined['pooled']['n']}) vs 11+22 subset and "
        f"fresh-only (see subsets) and v1 loop "
        f"{LOOP_V1['zeroshot_pooled']} and market {MKT['zeroshot_pooled']}")
    evidence.append(
        "per-seed pooled overall: "
        + "; ".join(f"s{seed} {per_seed[seed]['accuracy']} "
                    f"(n={per_seed[seed]['n']}, margin "
                    f"{per_seed[seed]['margin']}, skill "
                    f"{per_seed[seed]['skill']['skill']})"
                    for seed in per_seed))
    evidence.append(
        f"learning curve (acc by round, pooled): "
        f"{json.dumps(pooled['learning_curve'])}")
    if real:
        evidence.append(
            "pooled overall beats corrected chance by >0.15 AND pooled "
            "skill is positive on FIVE seeds — the v2 NULL does NOT hold "
            "with ~2.5x the data")
    else:
        evidence.append(
            "pooled overall does NOT beat corrected chance by >0.15 with "
            "positive skill on FIVE seeds — the v2 NULL HOLDS with ~2.5x "
            "the data (neither the v1 loop run nor the v2 fixes flip it; "
            "the market run's REAL-by-one does not survive the shipped "
            "loops)")

    verdict = {"verdict": "REAL" if real else "NULL",
               "evidence": evidence,
               "feature_diagnostics": diag,
               "corrected_chance_all": chance,
               "corrected_chance_n_tournaments": pooled["n_tournaments"],
               "skill_pooled": sk,
               "skill_by_domain": sk_by_domain,
               "lean_profit_summary": profits,
               "bank_fill_summary": banks}

    out = {
        "signal": "shipped_loops_4d_v2_multiseed",
        "rounds": rounds,
        "seeds": seeds,
        "clean": docs[0]["clean"],
        "family": docs[0]["family"],
        "domains": list(DOMAINS_4D),
        "sources": list(input_paths),
        "baselines": docs[0]["baselines"],
        "comparison": {
            "loop_4d_v2_seeds_11_22": {
                "pooled_overall": s1122["accuracy"],
                "pooled_n": s1122["n"],
                "corrected_chance": s1122["corrected_chance"],
                "margin": s1122["margin"],
                "skill_pooled": s1122["skill"]["skill"],
                "skill_by_domain": {k: v["skill"] for k, v in
                                    s1122["skill_by_domain"].items()},
                "per_domain": {d: s1122["summary"][d]["accuracy"]
                               for d in DOMAINS_4D},
                "verdict": (docs[0]["verdict"]["verdict"]
                            if "seeds_11_22" in subsets else None),
            },
            "loop_4d_v2_seeds_33_44_55": {
                "pooled_overall": sfresh["accuracy"],
                "pooled_n": sfresh["n"],
                "corrected_chance": sfresh["corrected_chance"],
                "margin": sfresh["margin"],
                "skill_pooled": sfresh["skill"]["skill"],
                "skill_by_domain": {k: v["skill"] for k, v in
                                    sfresh["skill_by_domain"].items()},
                "per_domain": {d: sfresh["summary"][d]["accuracy"]
                               for d in DOMAINS_4D},
                "verdict": (next((d["verdict"]["verdict"] for d in docs
                                 if d["seeds"] == [33, 44, 55]), None)
                            if "seeds_33_44_55" in subsets else None),
            },
            "loop_4d_v1": LOOP_V1,
            "market_4d": MKT,
        },
        "pooled": {"records": pooled_ser,
                   "summary": pooled["summary"],
                   "learning_curve": pooled["learning_curve"],
                   "skill": pooled["skill_by_domain"],
                   "corrected_chance_all": chance,
                   "feature_diagnostics": diag},
        "per_seed": per_seed,
        "singles": singles_out,
        "zero_shot_combined": zero_shot_combined,
        "verdict": verdict,
    }
    strips = build_strips_4d(out)
    strips["source"] = DEFAULT_OUT
    out["strips"] = strips
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=f"{V2_1122_FILE},{V2_FRESH_FILE}")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    inputs = [p.strip() for p in args.inputs.split(",") if p.strip()]
    out = aggregate(inputs)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out} from {inputs}", flush=True)
    print("VERDICT:", out["verdict"]["verdict"], flush=True)
    for line in out["verdict"]["evidence"]:
        print("  -", line, flush=True)
    print("== per-seed pooled ==", flush=True)
    for seed, nums in out["per_seed"].items():
        print(f"  s{seed}: acc {nums['accuracy']} (n={nums['n']}) "
              f"margin {nums['margin']} skill {nums['skill']['skill']}",
              flush=True)
    print("== strips combined ==", flush=True)
    t = out["strips"]["tables"]["combined"]["cells"]
    for s in list(DOMAINS_4D) + ["other"]:
        row = []
        for c in list(DOMAINS_4D) + ["other"]:
            cell = t[f"{s}->{c}"]
            row.append("no data" if cell is None else f"{cell['accuracy']:.3f}")
        print(f"  {s} -> {row}", flush=True)
    return out


if __name__ == "__main__":
    main()
