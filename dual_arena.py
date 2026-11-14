#!/usr/bin/env python3
"""Two arenas, then one face-off at the end.

Each arena runs on its own. Population, micro, macro, and a champion
is written into its selector only when it beats chance. They do not
meet during those laps.

At the end the two champions sit the same exam.

  A higher score is a win. The win is a reward.
  A lower score is a loss. The loss is a penalty, and the loser goes
  through the mutagen until its score beats the rival.
  An equal score is a tie. Only the reigning champion takes a loss
  for it. The other side is not penalized. The reigning champion
  goes through the mutagen until it beats the score they tied at.
"""
import numpy as np

import net_arena as na
import rivalry as rv
import rubric_exam as rub

REWARD = 1.0
MACHINE_TRIES = 40


def run_one(exam, seed, gens=20, pop=6, scale=0.15, width=None):
    """One arena, left alone until it has a champion."""
    width = na.N_FEATURES if width is None else width
    rng = np.random.default_rng(seed)
    base = na.Net(np.zeros(width))
    selector = na.Net(np.zeros(width))
    last = None
    for _ in range(gens):
        last, base = na.run_generation(base, selector, exam, rng, pop=pop, scale=scale)
    return {
        "champ": base,
        "selector": selector,
        "score": na.crossexam(base, exam),
        "lifts": sum(1 for _ in [last] if last and last["lifted"]),
        "committed_last": bool(last and last["committed"]),
    }


def face_off(score_a, score_b, reigning="a"):
    """Reward for a win, penalty for a loss.

    A tie is a loss for the reigning champion only. The other side
    is left alone.
    """
    if reigning not in ("a", "b"):
        raise ValueError(reigning)
    if score_a > score_b + 1e-9:
        return "a", REWARD, -rv.LOSS_PENALTY
    if score_b > score_a + 1e-9:
        return "b", -rv.LOSS_PENALTY, REWARD
    if reigning == "a":
        return "tie", -rv.LOSS_PENALTY, 0.0
    return "tie", 0.0, -rv.LOSS_PENALTY


def through_machine(loser, bar, exam, rng, tries=MACHINE_TRIES, scale=0.15, score_fn=None):
    """Mutate the loser until its score beats the bar. A step that does
    not raise the score is thrown out. Stops early once it is ahead."""
    current = loser.copy()

    def measure(net):
        if score_fn is None:
            return na.crossexam(net, exam)
        return score_fn(net)

    score = measure(current)
    steps = 0
    for _ in range(tries):
        if score > bar + 1e-9:
            break
        steps += 1
        child = na.mutate(current, current, rng, scale=scale)
        child_score = measure(child)
        if child_score > score + 1e-9:
            current = child
            score = child_score
    return {
        "score": score,
        "steps": steps,
        "out": score > bar + 1e-9,
        "net": current,
    }


def run_dual(gens=12, pop=6, seed=11, scale=0.15, tries=MACHINE_TRIES, reigning="a"):
    """Both arenas train on the rubric exam. The face-off number is the
    average rubric grade of the sequences each champion picks."""
    exam = rub.build_exam(n_items=6, seed=seed)
    width = len(exam[0]["cands"][0])
    arena_a = run_one(exam, seed, gens=gens, pop=pop, scale=scale, width=width)
    arena_b = run_one(exam, seed + 10007, gens=gens, pop=pop, scale=scale, width=width)
    score_a = rub.rubric_score(arena_a["champ"], exam)
    score_b = rub.rubric_score(arena_b["champ"], exam)
    who, pay_a, pay_b = face_off(score_a, score_b, reigning=reigning)
    rng = np.random.default_rng(seed + 7)

    def measure(net):
        return rub.rubric_score(net, exam)

    machine = {}
    if who == "a":
        machine["b"] = through_machine(
            arena_b["champ"], score_a, exam, rng, tries=tries, score_fn=measure)
    elif who == "b":
        machine["a"] = through_machine(
            arena_a["champ"], score_b, exam, rng, tries=tries, score_fn=measure)
    elif reigning == "a":
        machine["a"] = through_machine(
            arena_a["champ"], score_b, exam, rng, tries=tries, score_fn=measure)
    else:
        machine["b"] = through_machine(
            arena_b["champ"], score_a, exam, rng, tries=tries, score_fn=measure)
    return {
        "seed": seed,
        "gens": gens,
        "reigning": reigning,
        "a": round(score_a, 2),
        "b": round(score_b, 2),
        "ceiling": round(rub.ceiling(exam), 2),
        "result": who,
        "pay_a": pay_a,
        "pay_b": pay_b,
        "machine": {k: {"score": round(v["score"], 2), "steps": v["steps"], "out": v["out"]}
                    for k, v in machine.items()},
    }
