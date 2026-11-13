#!/usr/bin/env python3
"""Issue 6 / Issue 2 what-if (NOT a yardstick rebuild; the shipped yardstick is
untouched). Question: if math 'lean' meant what code 'lean' means (the smaller
equation wins among gate-passers; ties -> higher profit), would (a) the lean
sign agree across domains and (b) the lean head transfer zero-shot? Uses the
Issue-1 learner (CE, own-net routing) on held-out seeds. NEW FILE.
"""
import functools, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from pf_metrics import skill
from pf_fix import AblationPolicy, run_pf2_cycle
from pf_lab import probes
from run_issue2_diagnosis import HO_PAIRS, HO_DS, ROUNDS

def aligned_math_target(evals, eligible, yardstick):
    """fat: unchanged (largest size). lean: smallest size; ties higher profit."""
    if not eligible:
        return None
    if yardstick == "fat":
        return max(eligible, key=lambda i: (evals[i]["size"], -i))
    return min(eligible, key=lambda i: (evals[i]["size"], -evals[i].get("profit", 0.0), i))

def ms(x):
    x = [v for v in x if v is not None]; return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))

def run(math_target, label):
    pol = lambda s: AblationPolicy(seed=s, learner="ce", features="full17", epochs=3)
    cyc = functools.partial(run_pf2_cycle, route="own", math_target=math_target)
    out = {"pooled_math_lean": [], "zs_math_lean": [], "zs_math_all": [], "zs_code_lean": [], "pooled_all": []}
    sizes = []
    for pp in HO_PAIRS:
        pm, pM = pol(pp[0]), pol(pp[1]); P = []
        for s in HO_DS:
            P += cyc(pm, pM, probes(), random.Random(s), random.Random(s), rounds=ROUNDS, label="w", seed=s, train=True)
        out["pooled_math_lean"].append(skill(P, domain="math", which="macro")["skill"]); out["pooled_all"].append(skill(P)["skill"])
        sizes += [r["fat_eval"]["size"] - r["lean_eval"]["size"] for r in P if r["domain"] == "math"]
        for tr, other in (("code", "math"), ("math", "code")):
            pm, pM = pol(pp[0]), pol(pp[1])
            for s in HO_DS:
                cyc(pm, pM, probes(), random.Random(s), random.Random(s), rounds=ROUNDS, label="w", seed=s, train=True, train_domains={tr})
            Z = []
            for s in HO_DS:
                Z += [r for r in cyc(pm, pM, probes(), random.Random(s), random.Random(s), rounds=ROUNDS, label="z", seed=s, train=False) if r["domain"] == other]
            if other == "math":
                out["zs_math_lean"].append(skill(Z, which="macro")["skill"]); out["zs_math_all"].append(skill(Z)["skill"])
            else:
                out["zs_code_lean"].append(skill(Z, which="macro")["skill"])
    print(f"{label:34s} pooled all {ms(out['pooled_all'])[0]:+.3f} | pooled math lean {ms(out['pooled_math_lean'])[0]:+.3f}±{ms(out['pooled_math_lean'])[1]:.3f}"
          f" | ZERO-SHOT math lean (code-trained) {ms(out['zs_math_lean'])[0]:+.3f}±{ms(out['zs_math_lean'])[1]:.3f}, math all {ms(out['zs_math_all'])[0]:+.3f}"
          f" | zero-shot code lean (math-trained) {ms(out['zs_code_lean'])[0]:+.3f}±{ms(out['zs_code_lean'])[1]:.3f}"
          f" | mean math size removed by lean phase {np.mean(sizes):+.1f}")
    return out

if __name__ == "__main__":
    run(None, "shipped math lean (profit)")
    run(aligned_math_target, "WHAT-IF: smaller-wins math lean")
