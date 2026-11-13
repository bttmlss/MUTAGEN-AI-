#!/usr/bin/env python3
"""Candidates come from the net, built off the base equation.

Same rate as inception_rate.py. The only change: the equations being
tested are base + the net's picks, not random draws.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from inception_rate import SANDBOX_SEED, compare, sandbox_rate
from mutation import SEED_M0
from net_picks_move import MovePickerPolicy, build_sequence, base_stats_of
from run_design_b import build_probes
import random

PROPOSER_SEEDS = (11, 22)
N_CANDIDATES = 3


def proposed(base, probes, seed):
    policy = MovePickerPolicy(seed=seed)
    rng = random.Random(seed)
    stats = base_stats_of(base, probes)
    out, seen = [], set()
    for _ in range(N_CANDIDATES):
        picks, _ = build_sequence(policy, stats, "fat", max_len=5, rng=rng)
        full = tuple(base) + tuple(picks)
        if full not in seen:
            seen.add(full)
            out.append(full)
    return out


def main():
    probes = build_probes()
    current = tuple(SEED_M0)
    ra, _ = sandbox_rate(current, probes)
    print(f"current rate {ra}  sandbox seed {SANDBOX_SEED}")
    replaced = 0
    tested = 0
    for seed in PROPOSER_SEEDS:
        print(f"net seed {seed}")
        for cand in proposed(current, probes, seed):
            tested += 1
            a, b, verdict, _, db = compare(current, cand, probes)
            passed = sum(1 for x in db if x["gate_pass"])
            replaced += verdict == "REPLACES"
            print(f"  len {len(cand)}  A {a}  B {b}  gate {passed}/3  {verdict}")
            print(f"    {cand}")
    print(f"{replaced} of {tested} net-built equations replaced the current one")
    return 0


if __name__ == "__main__":
    sys.exit(main())
