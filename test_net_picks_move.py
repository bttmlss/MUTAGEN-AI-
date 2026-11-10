#!/usr/bin/env python3
"""Tests for the net-picks-the-move system (Adrian's design, 2026-11-10).

The net PICKS THE MOVE: its policy's picks build the sequence, and
the tournament measures the outcome of its picks. These tests prove
the moves are the net's picks (not random draws), the policy is a
valid distribution, REINFORCE moves probability toward winning
moves, the tournament picks the measured-best among gate-passers,
and a full fat-then-lean cycle runs with the lean champion passing
the gate every round.
"""
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from abc_tournament import evaluate_candidate
from marketplace import Marketplace
from moves import VOCAB
from mutation import SEED_M0
from net_picks_move import (MAX_LEN, N_ACTIONS, STOP_IDX,
                            MovePickerPolicy, NetMoveTournament,
                            StubMovePolicy, UniformMovePolicy,
                            base_stats_of, build_sequence,
                            run_net_move_cycle, state_features)
from run_design_b import build_probes

PROBES = build_probes()
M0 = SEED_M0
M0_LONG = ("EXPAND_POW", "DISTRIBUTE", "COLLECT", "DISTRIBUTE")  # passes, size 174
FAIL_SEQ = ("DERIV_EXPAND",)  # fails the gate (no Deriv nodes on SYNTH probes)


def check(name, cond, info=""):
    if not cond:
        raise AssertionError(f"{name}: {info}")
    print(f"PASS {name}: {info}")


def t1_policy_distribution():
    """The net's policy outputs a valid distribution over the 41
    actions (40 VOCAB moves + STOP): sums to 1, all non-negative."""
    pol = MovePickerPolicy(seed=11)
    bstats = base_stats_of(M0, PROBES)
    state = state_features((), "fat", bstats)
    assert len(state) == 47, f"state dim {len(state)} != 47"
    p = pol.probs(state)
    check("t1_policy_distribution",
          len(p) == N_ACTIONS and abs(float(p.sum()) - 1.0) < 1e-9
          and bool(np.all(p >= 0)),
          f"n_actions={len(p)} sum={float(p.sum()):.6f} min={float(p.min()):.4f}")


def t2_build_sequence_is_net_picks():
    """build_sequence returns a sequence built from VOCAB moves only,
    of the requested length, and the moves ARE the net's picks (not
    random draws). A stub policy that always picks DISTRIBUTE builds
    an all-DISTRIBUTE sequence; a stub that picks DISTRIBUTE then
    STOP builds a length-1 sequence."""
    bstats = base_stats_of(M0, PROBES)
    rng = random.Random(11)
    stub = StubMovePolicy("DISTRIBUTE")
    seq, steps = build_sequence(stub, bstats, "fat", max_len=MAX_LEN, rng=rng)
    check("t2_build_all_distribute",
          seq == ("DISTRIBUTE",) * MAX_LEN and len(steps) == MAX_LEN,
          f"seq={seq}")
    check("t2_build_vocab_only",
          all(m in VOCAB for m in seq),
          "all moves in VOCAB")
    stub2 = StubMovePolicy(["DISTRIBUTE", "STOP"])
    seq2, steps2 = build_sequence(stub2, bstats, "fat", max_len=MAX_LEN,
                                  rng=random.Random(11))
    check("t2_build_stop_short",
          seq2 == ("DISTRIBUTE",) and len(steps2) == 1,
          f"STOP ends the build: seq={seq2}")
    # Determinism: the same uniform policy + same rng seed builds the
    # same sequence twice (the picks are the policy's, reproducibly).
    uni = UniformMovePolicy()
    s1, _ = build_sequence(uni, bstats, "fat", max_len=MAX_LEN,
                           rng=random.Random(7))
    s2, _ = build_sequence(uni, bstats, "fat", max_len=MAX_LEN,
                           rng=random.Random(7))
    check("t2_build_deterministic", s1 == s2, f"seq={s1}")


def t3_tournament_picks_measured_best():
    """A tournament over 3 net-built sequences picks the measured-best
    among gate-passers, and a gate-failing sequence is never eligible.
    Fat: biggest size wins. Lean: highest profit wins."""
    market = Marketplace()
    tourney = NetMoveTournament(PROBES, market=market)
    # Fat: M0 (168), M0+DISTRIBUTE (174), DERIV_EXPAND (fails).
    res = tourney.run(M0, [M0, M0_LONG, FAIL_SEQ], "fat", label="t3-fat")
    check("t3_fat_winner_is_biggest",
          res["winner_seq"] == M0_LONG and res["winner_idx"] == 1,
          f"winner={res['winner_seq']} size={res['evals'][1]['size']}")
    check("t3_fat_fail_not_eligible",
          2 not in res["eligible"] and res["evals"][2]["gate_pass"] is False,
          f"eligible={res['eligible']}")
    # Lean: the winner is the highest-profit gate-passer, computed
    # independently from the evals (same rule as the tournament).
    res2 = tourney.run(M0, [M0, M0_LONG, FAIL_SEQ], "lean", label="t3-lean")
    elig = [i for i, e in enumerate(res2["evals"]) if e["gate_pass"]]
    exp = max(elig, key=lambda i: (res2["evals"][i]["profit"],
                                   -res2["evals"][i]["size"],
                                   -len(res2["evals"][i]["seq"]), -i))
    check("t3_lean_winner_is_profit_best",
          res2["winner_idx"] == exp,
          f"winner={res2['winner_idx']} expected={exp} "
          f"profits={[round(e.get('profit', 0), 2) for e in res2['evals']]}")
    # Rewards: winner +1, pass-not-win 0, fail -1.
    check("t3_rewards", res["rewards"] == [0.0, 1.0, -1.0],
          f"rewards={res['rewards']}")


def t4_reinforce_increases_win_prob():
    """REINFORCE increases the probability of a move that led to a
    win. Train on (state, DISTRIBUTE, advantage +1) repeatedly; the
    policy's probability of DISTRIBUTE at that state must go up."""
    pol = MovePickerPolicy(seed=11)
    bstats = base_stats_of(M0, PROBES)
    state = state_features(("EXPAND_POW",), "fat", bstats)
    idx = VOCAB.index("DISTRIBUTE")
    before = float(pol.probs(state)[idx])
    for _ in range(20):
        pol.reinforce([(state, idx, 1.0)])
    after = float(pol.probs(state)[idx])
    check("t4_reinforce_raises_win_move",
          after > before + 0.01,
          f"P(DISTRIBUTE) {before:.4f} -> {after:.4f}")
    # And a losing move's probability goes down.
    pol2 = MovePickerPolicy(seed=11)
    idx2 = VOCAB.index("COLLECT")
    before2 = float(pol2.probs(state)[idx2])
    for _ in range(20):
        pol2.reinforce([(state, idx2, -1.0)])
    after2 = float(pol2.probs(state)[idx2])
    check("t4_reinforce_lowers_lose_move",
          after2 < before2,
          f"P(COLLECT) {before2:.4f} -> {after2:.4f}")


def t5_cycle_runs_lean_passes():
    """A full fat-then-lean cycle runs (4 rounds, seeds 11 and 22)
    and the lean champion passes the gate every round. The lean
    champion is either a gate-passing macro winner or the fat
    champion (which passed), so this holds by construction — the
    test proves the cycle completes and the invariant holds."""
    for seed in (11, 22):
        pol = MovePickerPolicy(seed=seed)
        rng = random.Random(seed)
        records = run_net_move_cycle(M0, pol, PROBES, rng, rounds=4,
                                     label=f"s{seed}")
        check(f"t5_cycle_seed{seed}_lean_gate",
              all(r["lean_gate"] for r in records),
              f"lean gate {sum(1 for r in records if r['lean_gate'])}/4, "
              f"fat sizes={[r['fat_size'] for r in records]}, "
              f"lean sizes={[r['lean_size'] for r in records]}")
        check(f"t5_cycle_seed{seed}_fat_gate",
              all(r["fat_gate"] for r in records),
              "fat champion passes the gate every round")


def t6_state_features():
    """State features are the documented 47 dims and change with the
    build: position grows, the last-move one-hot tracks the last
    pick, the yardstick flag differs between fat and lean."""
    bstats = base_stats_of(M0, PROBES)
    s0 = state_features((), "fat", bstats)
    s1 = state_features(("EXPAND_POW",), "fat", bstats)
    s1_lean = state_features(("EXPAND_POW",), "lean", bstats)
    check("t6_state_dim", len(s0) == 47, f"dim={len(s0)}")
    check("t6_state_position_grows", s1[0] > s0[0],
          f"pos {s0[0]:.2f} -> {s1[0]:.2f}")
    check("t6_state_last_move_onehot",
          s1[1 + VOCAB.index("EXPAND_POW")] == 1.0
          and float(s1[1:1 + len(VOCAB)].sum()) == 1.0,
          "last-move one-hot set")
    check("t6_state_yardstick_flag",
          s1[43] == 0.0 and s1_lean[43] == 1.0,
          f"fat flag={s1[43]} lean flag={s1_lean[43]}")


TESTS = [t1_policy_distribution, t2_build_sequence_is_net_picks,
         t3_tournament_picks_measured_best, t4_reinforce_increases_win_prob,
         t5_cycle_runs_lean_passes, t6_state_features]


def main():
    passed = 0
    for t in TESTS:
        t()
        passed += 1
    print(f"TEST_NET_PICKS_MOVE {passed}/{len(TESTS)} passed")


if __name__ == "__main__":
    main()
