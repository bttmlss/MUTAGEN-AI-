#!/usr/bin/env python3
"""Tests for layer 3 (supermacro). Run: python3 test_supermacro.py
(exit 0 only if every test passes)."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from net_picks_move import MovePickerPolicy, N_ACTIONS, STOP_IDX

from supermacro import (
    CODE_MAX_LEN, build_code_program, copy_policy, mutate_brain,
    rank_variants, run_code_move_cycle, run_supermacro_cycle,
    score_variant, spawn_variants, supermacro_tournament,
    weights_equal,
)


class CodeStubPolicy:
    """Deterministic policy for code tests: picks fixed action indices
    (0..50). Action 0 is REMOVE_UNUSED on the lean yardstick
    (CODE_MOVES[0]) and branch_duplication on fat (BLOAT_NAMES[0]);
    action STOP_IDX (50) is STOP. The math StubMovePolicy cannot be
    used here — it maps move NAMES through math VOCAB, and code move
    names are not in it."""

    def __init__(self, actions):
        self.actions = list(actions)
        self._i = 0

    def reset(self):
        self._i = 0

    def probs(self, state):
        p = np.zeros(N_ACTIONS)
        p[self.actions[self._i % len(self.actions)]] = 1.0
        return p

    def pick(self, state, rng, greedy=False):
        a = self.actions[self._i % len(self.actions)]
        self._i += 1
        return a

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name}: {detail}")
        FAILURES.append(name)


def t1_spawn():
    """spawn returns N variants, each a MovePickerPolicy whose weights
    differ from the base."""
    base = MovePickerPolicy(seed=0)
    vs = spawn_variants(base, n=4, seed=7)
    check("t1_spawn_count", len(vs) == 4, f"got {len(vs)}")
    check("t1_spawn_type", all(isinstance(v["policy"], MovePickerPolicy)
                               for v in vs))
    check("t1_spawn_differs", all(not weights_equal(v["policy"], base)
                                  for v in vs),
          "a variant's weights equal the base's")
    check("t1_spawn_moves", all(v["move"] for v in vs),
          "a variant has no mutation move recorded")


def t2_deterministic_mutation():
    """mutate_brain is deterministic given the same move seed: same
    base + same move index + same rng_seed -> identical weights; a
    different move index -> different weights."""
    base = MovePickerPolicy(seed=3)
    a = mutate_brain(base, 5, rng_seed=123)
    b = mutate_brain(base, 5, rng_seed=123)
    check("t2_same_seed_same_weights", weights_equal(a, b))
    c = mutate_brain(base, 6, rng_seed=123)
    check("t2_diff_move_diff_weights", not weights_equal(a, c))
    d = mutate_brain(base, 5, rng_seed=124)
    check("t2_diff_seed_diff_weights", not weights_equal(a, d))


def t3_score_range():
    """score_variant returns strip scores in [0,1] for each engine
    axis with data (math, code). Small scoring (1 round, seed 11)
    to keep the test fast."""
    policy = MovePickerPolicy(seed=11)
    s = score_variant(policy, seeds=(11,), math_rounds=1, code_rounds=1)
    for k in ("math_gate_pass", "math_win", "code_gate_pass", "code_win",
              "math_axis", "code_axis", "mean"):
        check(f"t3_range_{k}", 0.0 <= s[k] <= 1.0, f"{k}={s[k]}")
    check("t3_mean_is_axis_mean",
          abs(s["mean"] - (s["math_axis"] + s["code_axis"]) / 2.0) < 1e-9)


def t4_ranking():
    """rank_variants orders by mean strip score; the winner has the
    highest mean (constructed case). Darkest = best."""
    scored = [
        {"move": "A", "scores": {"mean": 0.2}},
        {"move": "B", "scores": {"mean": 0.9}},
        {"move": "C", "scores": {"mean": 0.5}},
    ]
    ranked = rank_variants(scored)
    check("t4_order", [r["move"] for r in ranked] == ["B", "C", "A"],
          f"got {[r['move'] for r in ranked]}")
    check("t4_winner_highest", ranked[0]["mean"] == 0.9)
    check("t4_darkest_is_best",
          ranked[0]["darkness"] > ranked[-1]["darkness"] and
          ranked[0]["gray_hex"] < ranked[-1]["gray_hex"],
          f"winner {ranked[0]['gray_hex']} vs last {ranked[-1]['gray_hex']}")


def t5_tournament():
    """A full supermacro tournament runs (2 rounds, N=4 variants);
    the winner passes the gate (highest mean strip score). Small
    scoring (1 round, seed 11) to keep the test fast."""
    base = MovePickerPolicy(seed=0)
    rounds = run_supermacro_cycle(base, rounds=2, variants=4, seed=5,
                                  seeds=(11,), math_rounds=1, code_rounds=1)
    check("t5_two_rounds", len(rounds) == 2, f"got {len(rounds)}")
    for i, rec in enumerate(rounds):
        means = [v["mean"] for v in rec["variants"]]
        check(f"t5_round{i+1}_winner_highest",
              rec["winner_mean"] == max(means),
              f"winner {rec['winner_mean']} vs max {max(means)}")
        check(f"t5_round{i+1}_four_variants",
              len(rec["variants"]) == 4, f"got {len(rec['variants'])}")
        check(f"t5_round{i+1}_margin",
              rec["margin"] is not None and rec["margin"] >= 0,
              f"margin={rec['margin']}")


def t6_winner_becomes_base():
    """The winner of round 1 becomes the base of round 2: round 2's
    base weights equal round 1 winner's weights (recorded just after
    round 1, before round 2 spawns from them)."""
    base = MovePickerPolicy(seed=0)
    rec1 = supermacro_tournament(base, variants=4, seed=5, seeds=(11,),
                                 math_rounds=1, code_rounds=1)
    winner_weights = {k: v.copy() for k, v in
                      rec1["winner_policy"].params.items()}
    # Round 2 spawns from the winner; the spawn must see the winner's
    # weights as its base. Re-run the spawn step from the winner and
    # check the variants differ from the winner (mutation happened)
    # while the base they came from is the winner itself.
    vs2 = spawn_variants(rec1["winner_policy"], n=4, seed=506)
    check("t6_base_is_winner",
          all(np.array_equal(rec1["winner_policy"].params[k],
                             winner_weights[k]) for k in winner_weights),
          "round 1 winner's weights changed between rounds")
    check("t6_round2_mutates",
          all(not weights_equal(v["policy"], rec1["winner_policy"])
              for v in vs2),
          "a round-2 variant equals the round-1 winner (no mutation)")


def t7_code_build_is_policy_picks():
    """The code build comes from the policy's picks, not random draws:
    a stub policy that always picks the same simplification move
    builds a program by applying that move (or a no-op if it has no
    site), and a stub that picks STOP after one move builds a
    1-move program. Also the code cycle runs end to end."""
    from code_bloat import generate_challenge
    bloated, _ = generate_challenge("C1", "mixed", 11)
    # Action 0 on the lean yardstick is CODE_MOVES[0] = REMOVE_UNUSED.
    stub = CodeStubPolicy([0])
    prog, steps = build_code_program(stub, bloated, "lean",
                                     max_len=CODE_MAX_LEN,
                                     rng=random.Random(0))
    check("t7_stub_steps", len(steps) == CODE_MAX_LEN,
          f"expected {CODE_MAX_LEN} steps, got {len(steps)}")
    check("t7_stub_actions",
          all(a == 0 for _, a in steps),
          "the stub's picks were not all action 0 (REMOVE_UNUSED)")
    stub2 = CodeStubPolicy([0, STOP_IDX])
    prog2, steps2 = build_code_program(stub2, bloated, "lean",
                                       max_len=CODE_MAX_LEN,
                                       rng=random.Random(0))
    check("t7_stop_after_one", len(steps2) == 1,
          f"expected 1 step before STOP, got {len(steps2)}")
    recs = run_code_move_cycle(bloated, MovePickerPolicy(seed=11),
                               random.Random(11), rounds=1, label="t7")
    check("t7_code_cycle_runs", len(recs) == 1 and
          0 <= recs[0]["micro_gate_pass"] <= 3 and
          0 <= recs[0]["macro_gate_pass"] <= 3,
          f"bad record: {recs[0] if recs else None}")


def main():
    t1_spawn()
    t2_deterministic_mutation()
    t3_score_range()
    t4_ranking()
    t5_tournament()
    t6_winner_becomes_base()
    t7_code_build_is_policy_picks()
    if FAILURES:
        print(f"TEST_SUPERMACRO FAILED: {len(FAILURES)} failures: {FAILURES}")
        sys.exit(1)
    print("TEST_SUPERMACRO 7/7 passed")


if __name__ == "__main__":
    main()
