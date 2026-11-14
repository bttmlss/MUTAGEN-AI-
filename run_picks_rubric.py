#!/usr/bin/env python3
"""The mind picks the moves. The reward is the rubric grade.

Same actor as net_picks_move: the net builds three sequences by
choosing moves. Each sequence is graded on the six-cell rubric
(math, calculus, code, first and second layer). The highest grade
is the champion. The net is trained on the log of that grade, so a
near miss still teaches. A random picker builds three on the same
base for the comparison.

Usage: PYTHONHASHSEED=0 python3 run_picks_rubric.py
"""
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from mutation import SEED_M0
from net_picks_move import (
    MovePickerPolicy, UniformMovePolicy, build_sequence, base_stats_of,
)
from rubric_exam import _bundles, grade_sequence
from run_design_b import build_probes

RESULTS = os.path.join(HERE, "picks_rubric_results.json")
ROUNDS = 8


def _grade(seq, bundles):
    _, product = grade_sequence(seq, bundles)
    return product


def _train(policy, built, grades):
    rewards = [math.log(max(g, 1)) for g in grades]
    baseline = sum(rewards) / len(rewards)
    steps = []
    for (_, st), r in zip(built, rewards):
        adv = r - baseline
        for state, action in st:
            steps.append((state, action, adv))
    if steps:
        policy.reinforce(steps)


def run(seed, rounds=ROUNDS):
    rng = random.Random(seed)
    probes = build_probes()
    bundles = _bundles()
    policy = MovePickerPolicy(seed=seed)
    rand_policy = UniformMovePolicy()
    base = tuple(SEED_M0)
    history = []
    for rno in range(1, rounds + 1):
        bstats = base_stats_of(base, probes)
        built = [build_sequence(policy, bstats, "fat", rng=rng) for _ in range(3)]
        grades = [_grade(s, bundles) for s, _ in built]
        _train(policy, built, grades)
        best_i = max(range(3), key=lambda i: (grades[i], -i))
        rand_built = [build_sequence(rand_policy, bstats, "fat", rng=rng) for _ in range(3)]
        rand_grades = [_grade(s, bundles) for s, _ in rand_built]
        rand_best = max(rand_grades)
        net_best = grades[best_i]
        base = built[best_i][0]
        history.append({
            "round": rno,
            "net": grades,
            "net_best": net_best,
            "rand_best": rand_best,
            "beat": net_best > rand_best,
        })
        print(f"  r{rno:02d} net {net_best:8.0f}  rand {rand_best:8.0f}  "
              f"{'win' if net_best > rand_best else 'lose'}", flush=True)
    first = sum(h["net_best"] for h in history[:rounds // 2]) / (rounds // 2)
    second = sum(h["net_best"] for h in history[rounds // 2:]) / (rounds - rounds // 2)
    wins = sum(h["beat"] for h in history)
    return {"seed": seed, "first_half": round(first, 1),
            "second_half": round(second, 1), "wins": wins, "rounds": rounds,
            "history": history}


def main():
    out = []
    for seed in (11, 22):
        print(f"seed {seed}", flush=True)
        out.append(run(seed))
        print(f"  first half {out[-1]['first_half']}  "
              f"second half {out[-1]['second_half']}  "
              f"beat random {out[-1]['wins']}/{out[-1]['rounds']}")
    json.dump(out, open(RESULTS, "w"), indent=1)
    print("wrote", RESULTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
