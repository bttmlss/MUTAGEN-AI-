#!/usr/bin/env python3
"""Issue 3: initialization-confound replication of the price/usage-features
result. Same protocol as run_cross_domain_pricefeat.py (data seeds 11,22,
4 rounds, pooled / math-only->code zero-shot / code-only->math zero-shot),
repeated over many policy-init seed pairs, for BOTH the 17-dim price-feature
net and the original 11-dim binary net (control). NEW FILE.

usage: python3 run_issue3_replication.py [--pairs N] [--data-seeds 11,22] [--out FILE]
"""
import argparse, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pf_protocol import run_protocol, headline
from pf_metrics import skill
from cross_domain_net import CrossDomainPolicy, run_cross_domain_cycle, CHANCE_ACC
from cross_domain_pricefeat import PriceFeatCrossDomainPolicy, run_cross_domain_pricefeat_cycle

KEYS = ["pooled_overall", "pooled_math", "pooled_code", "zs_math", "zs_code",
        "pooled_math_macro", "zs_math_macro", "skill_pooled", "skill_pooled_math", "skill_pooled_code",
        "skill_pooled_math_macro", "skill_zs_math", "skill_zs_code", "skill_zs_math_macro"]

def pairs(n):
    out = [(11, 22)]                     # the shipped pair first
    k = 100
    while len(out) < n:
        out.append((k, k + 1)); k += 7
    return out

def agg(rows, key):
    v = [r[key] for r in rows if r[key] is not None]
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5
    return {"mean": round(m, 4), "sd": round(sd, 4), "min": round(min(v), 4),
            "max": round(max(v), 4), "n_runs": len(v)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--data-seeds", default="11,22")
    ap.add_argument("--out", default="issue3_replication_results.json")
    a = ap.parse_args()
    ds = tuple(int(s) for s in a.data_seeds.split(","))
    conds = {
        "pricefeat_17dim": (PriceFeatCrossDomainPolicy, run_cross_domain_pricefeat_cycle),
        "binary_11dim_control": (CrossDomainPolicy, run_cross_domain_cycle),
    }
    out = {"data_seeds": ds, "rounds": 4, "chance": CHANCE_ACC, "pairs": pairs(a.pairs), "conditions": {}}
    for name, (pol, cyc) in conds.items():
        rows = []
        for pp in pairs(a.pairs):
            res = run_protocol(pol, cyc, pol_seeds=pp, data_seeds=ds)
            h = headline(res)
            # chance-corrected skill (see pf_metrics): pooled overall, zero-shot math / code
            h["skill_pooled"] = skill(res["records"]["pooled"])["skill"]
            h["skill_pooled_math"] = skill(res["records"]["pooled"], domain="math")["skill"]
            h["skill_pooled_code"] = skill(res["records"]["pooled"], domain="code")["skill"]
            h["skill_pooled_math_macro"] = skill(res["records"]["pooled"], domain="math", which="macro")["skill"]
            h["skill_zs_math"] = skill(res["records"]["code_only"]["zero_shot"])["skill"]
            h["skill_zs_code"] = skill(res["records"]["math_only"]["zero_shot"])["skill"]
            h["skill_zs_math_macro"] = skill(res["records"]["code_only"]["zero_shot"], which="macro")["skill"]
            h["pol_seeds"] = pp
            rows.append(h)
            print(name, pp, {k: h[k] for k in ("pooled_overall","skill_pooled","zs_math","zs_code","skill_zs_math","skill_zs_code")}, flush=True)
        out["conditions"][name] = {"rows": rows, "agg": {k: agg(rows, k) for k in KEYS}}
    thr = CHANCE_ACC + 0.15
    for name, c in out["conditions"].items():
        rows = c["rows"]
        c["frac_pooled_overall_above_chance+0.15"] = round(sum(r["pooled_overall"] > thr for r in rows) / len(rows), 3)
        c["frac_zs_code_above_chance+0.15"] = round(sum(r["zs_code"] > thr for r in rows) / len(rows), 3)
        c["frac_zs_math_above_chance+0.15"] = round(sum(r["zs_math"] > thr for r in rows) / len(rows), 3)
        c["frac_skill_pooled_positive"] = round(sum(r["skill_pooled"] > 0 for r in rows) / len(rows), 3)
        c["frac_skill_zs_code_positive"] = round(sum(r["skill_zs_code"] > 0 for r in rows) / len(rows), 3)
        c["frac_skill_zs_math_positive"] = round(sum(r["skill_zs_math"] > 0 for r in rows) / len(rows), 3)
        c["frac_pooled_overall_above_chance"] = round(sum(r["pooled_overall"] > CHANCE_ACC for r in rows) / len(rows), 3)
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print("\nAGG")
    for name, c in out["conditions"].items():
        print(name)
        for k in KEYS:
            print("  ", k, c["agg"][k])
        print("   frac pooled_overall>chance:", c["frac_pooled_overall_above_chance"],
              " >chance+.15:", c["frac_pooled_overall_above_chance+0.15"],
              " zs_code>chance+.15:", c["frac_zs_code_above_chance+0.15"],
              " zs_math>chance+.15:", c["frac_zs_math_above_chance+0.15"])
        print("   frac skill>0: pooled", c["frac_skill_pooled_positive"], " zs_code", c["frac_skill_zs_code_positive"], " zs_math", c["frac_skill_zs_math_positive"])

if __name__ == "__main__":
    main()
