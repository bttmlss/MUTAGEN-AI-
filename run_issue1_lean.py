#!/usr/bin/env python3
"""Issue 1: math lean combined. NEW FILE. Compares the shipped price-feature net
(REINFORCE on the greedy pick, averaged heads) against the fix (listwise
cross-entropy on the measured-best label, 3 epochs/record, own-net routing).
Part A: the shipped protocol exactly (policy init 11/22, data seeds 11/22,
        4 rounds): pooled, math-only(->code zero-shot), code-only(->math zero-shot).
Part B: held-out: 20 init pairs x 6 data seeds, chance-corrected skill, paired.
Part C: single-knob ablation on the held-out set (route / learner / features).
"""
import functools, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from pf_protocol import run_protocol, headline
from pf_metrics import skill
from pf_fix import AblationPolicy, run_pf2_cycle
from run_issue2_diagnosis import HO_PAIRS, HO_DS

def cfg(learner, route, features="full17", epochs=3):
    return (lambda s: AblationPolicy(seed=s, learner=learner, features=features, epochs=epochs),
            functools.partial(run_pf2_cycle, route=route))

SHIPPED = cfg("reinforce", "avg", epochs=1)
FIX = cfg("ce", "own", epochs=3)

def partA():
    print("PART A -- shipped protocol (init 11/22, data seeds 11/22, 4 rounds); accuracy as shipped (n=8 per cell)")
    for name, (pol, cyc) in (("before (shipped)", SHIPPED), ("after (CE + own-net)", FIX)):
        r = run_protocol(pol, cyc)
        h = headline(r); co = r["code_only"]["zero_shot"]["math"]; mo = r["math_only"]["trained"]["math"]
        print(f"  {name:22s} pooled math {h['pooled_math']} (micro {h['pooled_math_micro']}, LEAN {h['pooled_math_macro']}) | pooled code {h['pooled_code']} | pooled overall {h['pooled_overall']}"
              f" | math-only: math lean {mo['macro_accuracy']}, zero-shot code {h['zs_code']} | code-only: zero-shot math {h['zs_math']} (lean {h['zs_math_macro']})")

def skills(pol, cyc, pairs, ds):
    rows = []
    for pp in pairs:
        r = run_protocol(pol, cyc, pol_seeds=pp, data_seeds=ds); P = r["records"]["pooled"]
        rows.append(dict(pooled_math_lean=skill(P, domain="math", which="macro")["skill"],
                         pooled_math=skill(P, domain="math")["skill"], pooled_code=skill(P, domain="code")["skill"],
                         pooled_all=skill(P)["skill"],
                         mathonly_math_lean=skill(r["records"]["math_only"]["trained"], domain="math", which="macro")["skill"],
                         zs_math=skill(r["records"]["code_only"]["zero_shot"])["skill"],
                         zs_code=skill(r["records"]["math_only"]["zero_shot"])["skill"]))
    return rows

def ms(x): x = np.asarray(x, float); return x.mean(), x.std(ddof=1) / np.sqrt(len(x))

def partB():
    print(f"\nPART B -- held-out: {len(HO_PAIRS)} init pairs x {len(HO_DS)} data seeds; chance-corrected skill (0 = chance)")
    res = {n: skills(*c, HO_PAIRS, HO_DS) for n, c in (("before", SHIPPED), ("after", FIX))}
    for k in res["before"][0]:
        b = [r[k] for r in res["before"]]; a = [r[k] for r in res["after"]]; d = np.array(a) - np.array(b)
        print(f"  {k:20s} before {ms(b)[0]:+.3f}±{ms(b)[1]:.3f}   after {ms(a)[0]:+.3f}±{ms(a)[1]:.3f}   paired diff {d.mean():+.3f}±{d.std(ddof=1)/np.sqrt(len(d)):.3f} (after better in {int((d>0).sum())}/{len(d)})")

def partC():
    print("\nPART C -- one knob at a time (held-out), skill: pooled math LEAN combined | pooled all | zero-shot math")
    for tag, c in (("shipped: reinforce, avg, 17-dim", cfg("reinforce", "avg", epochs=1)),
                   ("route only: reinforce, own", cfg("reinforce", "own", epochs=1)),
                   ("learner only: ce, avg", cfg("ce", "avg")),
                   ("ce + own (the fix)", cfg("ce", "own")),
                   ("fix without price features (11-dim)", cfg("ce", "own", features="base11"))):
        rows = skills(*c, HO_PAIRS, HO_DS)
        print(f"  {tag:38s} {ms([r['pooled_math_lean'] for r in rows])[0]:+.3f}±{ms([r['pooled_math_lean'] for r in rows])[1]:.3f} | {ms([r['pooled_all'] for r in rows])[0]:+.3f} | {ms([r['zs_math'] for r in rows])[0]:+.3f}")

if __name__ == "__main__":
    partA(); partB(); partC()
