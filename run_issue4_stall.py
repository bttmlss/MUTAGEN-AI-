#!/usr/bin/env python3
"""Issue 4: stall regime of the net-picks-the-move system. NEW FILE.
For each variant and each seed (policy seed = rng seed = seed, as in the
shipped runner): train 20 rounds (rounds60: 60), report training-phase
stalls/win, then freeze the policy and evaluate 20 rounds FROM SCRATCH (no
curriculum, no learning, fresh rng) -- the real test of 'escaped the stall
regime'. Paired differences are against the shipped cycle on the same seed.

usage: python3 run_issue4_stall.py [--seeds 11,12,...] [--out FILE]
"""
import argparse, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from mutation import SEED_M0
from net_picks_move import MovePickerPolicy
from net_picks_move_v2 import run_net_move_cycle_v2, summarize
from run_design_b import build_probes

VARIANTS = {
    "shipped (20 rounds)": dict(rounds=20),
    "more rounds (60)": dict(rounds=60),
    "shaped partial credit": dict(rounds=20, shaped=True),
    "M0-prefix curriculum": dict(rounds=20, curr_rounds=10),
    "shaped + curriculum": dict(rounds=20, shaped=True, curr_rounds=10),
    "shaped + 40 rounds": dict(rounds=40, shaped=True),
}

def one(seed, kw, probes):
    kw = dict(kw); rounds = kw.pop("rounds")
    pol = MovePickerPolicy(seed=seed); rng = random.Random(seed)
    tr = run_net_move_cycle_v2(SEED_M0, pol, probes, rng, rounds=rounds, label=f"s{seed}", **kw)
    first20 = summarize(tr[:20])
    ev = summarize(run_net_move_cycle_v2(SEED_M0, pol, probes, random.Random(seed + 9999), rounds=20,
                                         label=f"e{seed}", learn=False))
    full = summarize(tr)
    return {"train20": first20, "train_all": full, "eval": ev}

def ms(xs):
    xs = np.asarray(xs, float)
    return float(xs.mean()), float(xs.std(ddof=1) / np.sqrt(len(xs)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(str(s) for s in range(11, 51)))
    ap.add_argument("--out", default="issue4_stall_results.json")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    probes = build_probes()
    res = {}
    for name, kw in VARIANTS.items():
        res[name] = {s: one(s, kw, probes) for s in seeds}
    base = res["shipped (20 rounds)"]
    print(f"{len(seeds)} seeds. Training-phase = first 20 rounds (40 tournaments). Eval = frozen policy, 20 rounds from scratch (40 tournaments).")
    print(f"{'variant':24s} {'train stalls/40':>16s} {'train win':>11s} | {'EVAL stalls/40':>15s} {'EVAL win':>10s} {'EVAL gate m/M':>14s} | seed11: train stalls, win | eval stalls, win")
    for name in VARIANTS:
        r = res[name]
        ts = ms([r[s]["train20"]["stalls"] for s in seeds]); tw = ms([r[s]["train20"]["win"] for s in seeds])
        es = ms([r[s]["eval"]["stalls"] for s in seeds]); ew = ms([r[s]["eval"]["win"] for s in seeds])
        gm = np.mean([r[s]["eval"]["micro_gate_pass"] for s in seeds]); gM = np.mean([r[s]["eval"]["macro_gate_pass"] for s in seeds])
        s11 = r[11] if 11 in r else None
        extra = f"{s11['train20']['stalls']}/40, {s11['train20']['win']:.3f} | {s11['eval']['stalls']}/40, {s11['eval']['win']:.3f}" if s11 else ""
        print(f"{name:24s} {ts[0]:7.1f}±{ts[1]:4.1f}   {tw[0]:.3f}±{tw[1]:.3f} | {es[0]:6.1f}±{es[1]:4.1f}   {ew[0]:.3f}±{ew[1]:.3f}  {gm:.2f}/{gM:.2f}  | {extra}")
        if name != "shipped (20 rounds)":
            d_ts = ms([r[s]["train20"]["stalls"] - base[s]["train20"]["stalls"] for s in seeds])
            d_es = ms([r[s]["eval"]["stalls"] - base[s]["eval"]["stalls"] for s in seeds])
            d_ew = ms([r[s]["eval"]["win"] - base[s]["eval"]["win"] for s in seeds])
            d_tw = ms([r[s]["train20"]["win"] - base[s]["train20"]["win"] for s in seeds])
            print(f"{'   paired vs shipped':24s} {d_ts[0]:+7.1f}±{d_ts[1]:4.1f}   {d_tw[0]:+.3f}±{d_tw[1]:.3f} | {d_es[0]:+6.1f}±{d_es[1]:4.1f}   {d_ew[0]:+.3f}±{d_ew[1]:.3f}")
    r60 = res["more rounds (60)"]
    late = ms([r60[s]["train_all"]["stalls"] - r60[s]["train20"]["stalls"] for s in seeds])
    print(f"more-rounds: stalls in rounds 21-60 (80 tournaments): {late[0]:.1f}±{late[1]:.1f};  all-seed win over 60 rounds {ms([r60[s]['train_all']['win'] for s in seeds])[0]:.3f}")
    json.dump(res, open(a.out, "w"), indent=1, default=str)

if __name__ == "__main__":
    main()
