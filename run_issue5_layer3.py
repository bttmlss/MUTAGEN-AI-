#!/usr/bin/env python3
"""Issue 5: separate layer-3 MUTATION SELECTION from ACCUMULATED TRAINING. NEW FILE.

Three arms start from the same base brain and run the same 2 layer-3 rounds
(4 variants, scoring trains each variant exactly as shipped):
  L3     best-of-4 by strip score each round (the shipped layer 3)
  RAND   a RANDOM one of the 4 variants each round (same mutation noise, same
         training, NO selection)
  CLONE  no mutation: the brain is just trained by the same two scorings
         (== "re-train the base for the same number of scoring rounds")
Every arm's final brain is then scored on HELD-OUT seeds (33,44) on a copy
(scoring trains the copy equally in every arm), so the winner's curse
(selecting the max of 4 noisy scores) cannot flatter L3.
  selection effect   = L3 - RAND   (does picking the best help, given mutation+training)
  mutation+selection = L3 - CLONE  (does layer 3 beat just training the base)
Paired across base seeds. Also reproduces the shipped across-round numbers.
usage: python3 run_issue5_layer3.py [--base-seeds 0..29] [--out FILE]
"""
import argparse, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from net_picks_move import MovePickerPolicy
from supermacro import copy_policy, score_variant, spawn_variants, rank_variants
from run_design_b import build_probes

HELD = (33, 44)

def chain(base0, arm, seed, rounds=2, n=4, rng=None):
    base = copy_policy(base0)
    trace = []
    for r in range(1, rounds + 1):
        if arm == "CLONE":
            pol = copy_policy(base)
            s = score_variant(pol)             # trains pol in place, as in shipped scoring
            trace.append(s["mean"]); base = pol
            continue
        spawned = spawn_variants(base, n=n, seed=seed * 100 + r)
        scored = [dict(v, scores=score_variant(v["policy"])) for v in spawned]
        if arm == "L3":
            win = rank_variants(scored)[0]
            # rank_variants copies dicts; policy object is shared (trained in place)
        else:
            win = scored[rng.randrange(len(scored))]
        trace.append(win["scores"]["mean"] if "scores" in win else None)
        base = win["policy"]
    return base, trace

def heldout(policy):
    return score_variant(copy_policy(policy), seeds=HELD)["mean"]

def ms(x):
    x = np.asarray(x, float); return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-seeds", default=",".join(str(i) for i in range(30)))
    ap.add_argument("--out", default="issue5_layer3_results.json")
    a = ap.parse_args()
    seeds = [int(s) for s in a.base_seeds.split(",")]
    rows = []
    for bs in seeds:
        base0 = MovePickerPolicy(seed=bs)
        rng = random.Random(bs + 777)
        row = {"base_seed": bs, "base_heldout": heldout(base0)}
        for arm in ("L3", "RAND", "CLONE"):
            pol, tr = chain(base0, arm, bs, rng=rng)
            row[arm] = {"trace_selection_time": tr, "heldout": heldout(pol)}
        rows.append(row)
        print(bs, {k: (round(v["heldout"], 3) if isinstance(v, dict) else round(v, 3)) for k, v in row.items() if k != "base_seed"}, flush=True)
    print(f"\n{len(seeds)} base seeds, held-out strip-score mean (seeds {HELD}):")
    for k in ("base", "L3", "RAND", "CLONE"):
        v = [r["base_heldout"] if k == "base" else r[k]["heldout"] for r in rows]; m, se = ms(v)
        print(f"  {k:6s} {m:.4f} ± {se:.4f}")
    def pd(x, y):
        d = [(r[x]["heldout"] if x != "base" else r["base_heldout"]) - (r[y]["heldout"] if y != "base" else r["base_heldout"]) for r in rows]
        m, se = ms(d); return m, se, sum(v > 0 for v in d), len(d)
    for x, y, nm in (("L3", "RAND", "selection effect (L3 - RAND)"), ("L3", "CLONE", "L3 - CLONE (training only)"),
                     ("RAND", "CLONE", "RAND - CLONE (mutation noise alone)"), ("CLONE", "base", "CLONE - base (accumulated training alone)"),
                     ("L3", "base", "L3 - base (total improvement)")):
        m, se, w, n = pd(x, y)
        print(f"  {nm:44s} {m:+.4f} ± {se:.4f}  (t={m/se:+.2f}; first arm higher in {w}/{n})")
    print("  selection-time (in-sample) round-2 winner score, L3:", round(ms([r['L3']['trace_selection_time'][1] for r in rows])[0], 4),
          " round-1:", round(ms([r['L3']['trace_selection_time'][0] for r in rows])[0], 4),
          "| CLONE round-1/2 in-sample:", round(ms([r['CLONE']['trace_selection_time'][0] for r in rows])[0], 4), round(ms([r['CLONE']['trace_selection_time'][1] for r in rows])[0], 4),
          "| RAND:", round(ms([r['RAND']['trace_selection_time'][0] for r in rows])[0], 4), round(ms([r['RAND']['trace_selection_time'][1] for r in rows])[0], 4))
    json.dump(rows, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
