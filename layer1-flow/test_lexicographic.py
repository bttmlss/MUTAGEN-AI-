#!/usr/bin/env python3
"""Tests for the quality ranking in stage_arena under the
mutation-rate gate (Adrian's call, 2026-11-13): repeats are a PASS,
not the ranking. Ranking among gate-passers is by the quality key
(-len(seq), even, -n_noop) -- shortest pick first, then most even
color spread, then fewest no-ops. The no-op is the last key element
(Adrian's call, 2026-11-13): a move that runs but never CHANGES the
tree is a ranking penalty, not a block. This file used to test Grok's
(repeats, -length) ranking; that ranking is superseded -- under the
gate design a shorter pick wins even with far fewer repeats, so the
old "higher repeats longer still wins" rule is now reversed (see
test_higher_repeats_longer_now_loses).

_stage_ones and _fitback_check are scripted (monkeypatched) so each
scenario is deterministic: the gate and the ranking are what is
under test here, not the sandbox or fit-back. Scripted repeat counts
are >= 50 so the variants pass the mutation-rate bar (slope 0.50
at budget 100); below-bar variants are covered in
test_mutation_rate_gate.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import net_arena as na
from net_picks_move import MovePickerPolicy

FIVE = ['EXPAND_POW', 'DISTRIBUTE', 'COLLECT', 'EXPAND_POW', 'DISTRIBUTE']
TWO = ['EXPAND_POW', 'DISTRIBUTE']


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


class Scripted:
    """Stand-in for net_arena._stage_ones: returns the scripted
    (best, scores, seq) per call, in call order: live, floor, then
    variants 1..16."""

    def __init__(self, returns):
        self.returns = list(returns)
        self.calls = 0

    def __call__(self, policy, parent, probes, trials, seed):
        i = self.calls
        self.calls += 1
        return self.returns[i]


def run_arena(scripted):
    """Run stage_arena with scripted _stage_ones and a fit-back that
    always passes, so only the ranking decides the outcome."""
    orig_stage_ones = na._stage_ones
    orig_fitback = na._fitback_check
    na._stage_ones = scripted
    na._fitback_check = lambda seq, probes: ("PASS", "mock pass", {})
    try:
        live = MovePickerPolicy(seed=11)
        return na.stage_arena(variants=16, trials=3, seed=11, scale=1.0,
                              live_net=live,
                              live_path="/tmp/test_lexi_live_net.npz")
    finally:
        na._stage_ones = orig_stage_ones
        na._fitback_check = orig_fitback
        if os.path.exists("/tmp/test_lexi_live_net.npz"):
            os.remove("/tmp/test_lexi_live_net.npz")


def test_tie_on_repeats_shorter_wins():
    """Same repeats (60), different lengths: the 2-move pick beats
    the 5-move pick outright -- unique winner, no race. (Under the
    gate design this is the quality key at work: the 5-move pick
    ties the live net's 5-move pick on quality, so it is not even
    eligible; the 2-move pick beats the live net on quality.)"""
    scripted = Scripted(
        [(0, [0, 0, 0], FIVE),          # live net
         (0, [0, 0, 0], FIVE)] +        # random floor
        [(60, [60, 60, 60], FIVE),  # variant 1: 60 reps, 5 moves
         (60, [60, 60, 60], TWO)] + # variant 2: 60 reps, 2 moves
        [(0, [0, 0, 0], FIVE)] * 14)    # variants 3-16: 0 reps
    arena = run_arena(scripted)
    check(arena["written"] == 2,
          f"shorter pick should win the repeat tie, written={arena['written']}")
    check(arena["race"] is None, "no race should run on a length-decided tie")
    check(arena["live_updated"] is True, "live net should update")
    print("PASS tie_on_repeats_shorter_wins: written variant 2 (60 reps, 2 moves)")


def test_higher_repeats_longer_now_loses():
    """REVERSED by the gate design (Adrian's call, 2026-11-13): the
    higher-repeat longer pick (99 reps, 5 moves) LOSES to the
    shorter pick (60 reps, 2 moves). Repeats do not rank -- the
    99-repeat pick ties the live net's 5-move pick on quality, so
    it is not eligible; the short pick beats the live net on
    quality and wins outright. This is the design change that CAN
    dethrone the bloated 199 winner."""
    scripted = Scripted(
        [(0, [0, 0, 0], FIVE),
         (0, [0, 0, 0], FIVE)] +
        [(99, [99, 99, 99], FIVE),  # variant 1: 99 reps, 5 moves
         (60, [60, 60, 60], TWO)] + # variant 2: 60 reps, 2 moves
        [(0, [0, 0, 0], FIVE)] * 14)
    arena = run_arena(scripted)
    check(arena["written"] == 2,
          f"shorter pick should beat the higher-repeat longer pick, "
          f"written={arena['written']}")
    check(arena["race"] is None, "no race should run on a unique winner")
    check(arena["live_updated"] is True, "live net should update")
    print("PASS higher_repeats_longer_now_loses: written variant 2 (60 reps, 2 moves)")


def test_full_tuple_tie_goes_to_race():
    """Same repeats AND same length AND same evenness AND same no-op
    count: a tie on the full quality key goes to the race, as before.
    A race win names a sequence, not a net, so no weights move."""
    scripted = Scripted(
        [(0, [0, 0, 0], FIVE),
         (0, [0, 0, 0], FIVE)] +
        [(60, [60, 60, 60], TWO),   # variant 1: 60 reps, 2 moves
         (60, [60, 60, 60], TWO)] + # variant 2: 60 reps, 2 moves
        [(0, [0, 0, 0], FIVE)] * 14)
    arena = run_arena(scripted)
    check(arena["race"] is not None, "a full quality-key tie should race")
    check(arena["live_updated"] is False,
          "a race win must not move weights")
    print("PASS full_tuple_tie_goes_to_race: race path",
          arena["race"].get("path"), "written", arena["written"])


if __name__ == "__main__":
    test_tie_on_repeats_shorter_wins()
    test_higher_repeats_longer_now_loses()
    test_full_tuple_tie_goes_to_race()
    print("LEXICOGRAPHIC 3/3 passed")
