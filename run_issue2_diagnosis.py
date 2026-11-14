#!/usr/bin/env python3
"""Issue 2 diagnosis: why does the code-trained net transfer to math worse than
the math-trained net transfers to code? NEW FILE.

Held-out seeds (not used while tuning): 20 policy-init pairs x 6 data seeds.
Prints, for the shipped learner and the Issue-1 fix (CE learner, own-net routing):
  A. zero-shot skill by direction x yardstick (fat/lean) -- where does it fail?
  B. what a bare size-sign rule scores on each lean yardstick (oracle rules):
     is the lean sign the same in the two domains?
  C. feature-asymmetry test: code-trained nets, price block zeroed at test time.
  D. share of informative tournaments per domain/yardstick (why the headline
     zero-shot numbers look so different between directions).
"""
import functools, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from pf_metrics import skill
from pf_fix import AblationPolicy, run_pf2_cycle, BASE11_MASK, FULL17_MASK
from pf_lab import probes

HO_PAIRS = [(1000 + 13 * i, 1001 + 13 * i) for i in range(20)]
HO_DS = (701, 712, 723, 734, 745, 756)
ROUNDS = 4

def make(learner, route, epochs=3):
    pol = lambda seed: AblationPolicy(seed=seed, learner=learner, features="full17", epochs=epochs)
    cyc = functools.partial(run_pf2_cycle, route=route)
    return pol, cyc

def transfer(pol, cyc, pp, train_dom, zero_mask=None):
    pm, pM = pol(pp[0]), pol(pp[1])
    for s in HO_DS:
        cyc(pm, pM, probes(), random.Random(s), random.Random(s), rounds=ROUNDS, label="d", seed=s,
            train=True, train_domains={train_dom})
    other = "code" if train_dom == "math" else "math"
    if zero_mask is not None:
        for p in (pm, pM):
            p.mask = zero_mask.copy()
    zs = []
    for s in HO_DS:
        recs = cyc(pm, pM, probes(), random.Random(s), random.Random(s), rounds=ROUNDS, label="z", seed=s, train=False)
        zs += [r for r in recs if r["domain"] == other]
    return zs, (pm, pM)

def mean_se(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)), float(np.std(xs, ddof=1) / np.sqrt(len(xs)))

def main():
    out = {}
    cfgs = {"shipped(reinforce,avg)": make("reinforce", "avg", 1), "fix(ce,own,ep3)": make("ce", "own", 3)}
    for name, (pol, cyc) in cfgs.items():
        print(f"\n=== {name} ===")
        res = {}
        for direction, train_dom in (("math->code", "math"), ("code->math", "code")):
            cells = {k: [] for k in ("fat", "lean", "all")}
            nets = {k: [] for k in ("lean_ownnet", "lean_otherheadnet")}
            zero = {k: [] for k in ("all", "lean")}
            for pp in HO_PAIRS:
                zs, (pm, pM) = transfer(pol, cyc, pp, train_dom)
                cells["fat"].append(skill(zs, which="micro")["skill"]); cells["lean"].append(skill(zs, which="macro")["skill"])
                cells["all"].append(skill(zs)["skill"])
                nets["lean_ownnet"].append(skill(zs, which="macro", combined_key="accuracy_macro")["skill"])
                nets["lean_otherheadnet"].append(skill(zs, which="macro", combined_key="accuracy_micro")["skill"])
                if direction == "code->math":
                    zs0, _ = transfer(pol, cyc, pp, train_dom, zero_mask=BASE11_MASK)
                    zero["all"].append(skill(zs0)["skill"]); zero["lean"].append(skill(zs0, which="macro")["skill"])
            print(f" {direction}: skill fat {mean_se(cells['fat'])[0]:+.3f}±{mean_se(cells['fat'])[1]:.3f}  lean {mean_se(cells['lean'])[0]:+.3f}±{mean_se(cells['lean'])[1]:.3f}"
                  f"  all {mean_se(cells['all'])[0]:+.3f}±{mean_se(cells['all'])[1]:.3f} | lean head of macro-net {mean_se(nets['lean_ownnet'])[0]:+.3f}, of micro-net {mean_se(nets['lean_otherheadnet'])[0]:+.3f}")
            if direction == "code->math":
                print(f"   price block ZEROED at test (code-trained nets): all {mean_se(zero['all'])[0]:+.3f}±{mean_se(zero['all'])[1]:.3f}  lean {mean_se(zero['lean'])[0]:+.3f}±{mean_se(zero['lean'])[1]:.3f}")
            res[direction] = {"cells": {k: mean_se(v) for k, v in cells.items()}, "nets": {k: mean_se(v) for k, v in nets.items()},
                              "zeroed": {k: mean_se(v) for k, v in zero.items()} if zero["all"] else None}
        out[name] = res
    # B + D from one big collection of shipped-cycle tournaments
    print("\n=== B/D: oracle size-sign rules and informativeness (shipped cycle, 80 data seeds x 4 rounds) ===")
    pol, cyc = make("reinforce", "avg", 1)
    pm, pM = pol(11), pol(22); recs = []
    for s in range(900, 980):
        recs += cyc(pm, pM, probes(), random.Random(s), random.Random(s), rounds=ROUNDS, label="b", seed=s, train=True)
    def rule(dom, which, sign):
        c, k_ = 0, 0.0; n = 0
        for r in recs:
            t = r.get(which)
            if r["domain"] != dom or not t or len(t["eligible"]) < 2: continue
            el = t["eligible"]; ev = t["evals"]
            pick = max(el, key=lambda i: (sign * ev[i]["size"], -i))
            c += pick == t["measured_best_idx"]; k_ += 1.0 / len(el); n += 1
        return (c - k_) / n, n
    for dom, which in (("math", "macro"), ("code", "macro"), ("math", "micro"), ("code", "micro")):
        up, n = rule(dom, which, +1); dn, _ = rule(dom, which, -1)
        print(f"  {dom:4s} {which:5s} n_informative={n:3d}  'larger wins' skill {up:+.3f}   'smaller wins' skill {dn:+.3f}")
        out.setdefault("size_rules", {})[f"{dom}_{which}"] = {"n": n, "larger_wins": up, "smaller_wins": dn}
    import collections
    for dom in ("math", "code"):
        for which in ("micro", "macro"):
            ks = [len(r[which]["eligible"]) for r in recs if r["domain"] == dom and r.get(which)]
            c = collections.Counter(ks)
            print(f"  {dom:4s} {which:5s} eligible-count dist {dict(sorted(c.items()))}  -> share informative {sum(v for k,v in c.items() if k>=2)/len(ks):.2f}")
    json.dump(out, open(os.path.join(HERE, "..", "issue2_diagnosis_results.json") if os.path.isdir(os.path.join(HERE, "..")) else "issue2_diagnosis_results.json", "w"), indent=1, default=str)

if __name__ == "__main__":
    main()
