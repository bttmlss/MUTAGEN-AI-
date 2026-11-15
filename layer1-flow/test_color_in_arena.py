#!/usr/bin/env python3
"""Tests for the color (distribution) tie-break in stage_arena
(Adrian's call, 2026-11-13): under the mutation-rate gate, ranking
among gate-passers is by the quality key (efficiency, -total, even,
-n_noop), where even is color_evenness(seq)[0]. A tie on efficiency
and total goes to the more even color spread. This is a TIE-BREAKER
within quality, not a minimum threshold -- no minimum evenness is
required to be eligible. The no-op count is the last key element
(Adrian's call, 2026-11-13); the picks here are no-op-free, so the
color tie-break is what decides.

_stage_ones and _fitback_check are scripted (monkeypatched) so each
scenario is deterministic: the ranking is what is under test here,
not the sandbox or fit-back. color_evenness runs for real on the
scripted seqs (the color code is part of the ranking under test).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import net_arena as na
from net_picks_move import MovePickerPolicy

# Two 2-move picks with different real evenness (verified against
# layer1_repeat_round.color_evenness): EXPAND_POW and EXPAND_PRODUCT
# are both class EXPAND, so UNEVEN is one color (even 0.0);
# DISTRIBUTE is class EXPAND and FACTOR is a different class, so
# EVEN is a balanced two-color mix (even 0.5). Under the
# efficiency+Marketplace key the pair must also tie on efficiency
# (same scripted repeats and length) and on total: both have total
# 2.35 in the test's market order (live FIVE, floor FIVE, then
# variant 1, then variant 2). Same efficiency, same total -- only
# the evenness separates them.
UNEVEN = ['EXPAND_POW', 'EXPAND_PRODUCT']  # even 0.0
EVEN = ['DISTRIBUTE', 'FACTOR']            # even 0.5
FIVE = ['EXPAND_POW', 'DISTRIBUTE', 'COLLECT', 'EXPAND_POW', 'DISTRIBUTE']
# Disjoint fresh-move pair for the full-tie race test: identical
# sequences no longer tie under the Marketplace (the second copy of
# a sequence is charged more for its moves, so its total is higher).
# These two share no moves, so each is priced from a fresh usage
# count: both have bounty 0.0, avg_cost 1.2, total 1.2, even 0.5,
# n_noop 0 -- identical quality keys, so the race fires.
TIE_A = ['FACTOR', 'COMBINE_POW']
TIE_B = ['SUM_CUBES', 'EXPAND_SQUARE']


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
                              live_path="/tmp/test_color_live_net.npz")
    finally:
        na._stage_ones = orig_stage_ones
        na._fitback_check = orig_fitback
        if os.path.exists("/tmp/test_color_live_net.npz"):
            os.remove("/tmp/test_color_live_net.npz")


def test_tie_on_repeats_and_length_more_even_wins():
    """Same efficiency (30.0) AND same total (2.35), different
    evenness: the more even pick wins outright -- unique winner, no
    race."""
    scripted = Scripted(
        [(0, [0, 0, 0], FIVE),          # live net
         (0, [0, 0, 0], FIVE)] +        # random floor
        [(60, [60, 60, 60], UNEVEN),  # variant 1: 60 reps, 2 moves, even 0.0
         (60, [60, 60, 60], EVEN)] +  # variant 2: 60 reps, 2 moves, even 0.5
        [(0, [0, 0, 0], FIVE)] * 14)    # variants 3-16: 0 reps
    arena = run_arena(scripted)
    check(arena["written"] == 2,
          f"more even pick should win the repeat+length tie, "
          f"written={arena['written']}")
    check(arena["race"] is None,
          "no race should run on a color-decided tie")
    check(arena["live_updated"] is True, "live net should update")
    check(arena["winner_even"] == 0.5,
          f"winner evenness should be 0.5, got {arena['winner_even']}")
    print("PASS tie_on_repeats_and_length_more_even_wins: "
          "written variant 2 (60 reps, 2 moves, even 0.5)")


def test_full_triple_tie_goes_to_race():
    """Same efficiency AND same total AND same evenness AND same
    no-op count: a tie on the full quality key goes to the race, as
    before. A race win names a sequence, not a net, so no weights
    move. TIE_A and TIE_B are disjoint fresh-move sequences with
    identical keys (see the constants above); identical sequences
    no longer tie, because the Marketplace charges the second copy
    of a sequence more for its moves."""
    scripted = Scripted(
        [(0, [0, 0, 0], FIVE),
         (0, [0, 0, 0], FIVE)] +
        [(60, [60, 60, 60], TIE_A),  # variant 1: 60 reps, 2 moves, even 0.5
         (60, [60, 60, 60], TIE_B)] +  # variant 2: same quality key, disjoint moves
        [(0, [0, 0, 0], FIVE)] * 14)
    arena = run_arena(scripted)
    check(arena["race"] is not None, "a full quality-key tie should race")
    check(arena["live_updated"] is False,
          "a race win must not move weights")
    print("PASS full_triple_tie_goes_to_race: race path",
          arena["race"].get("path"), "written", arena["written"])


if __name__ == "__main__":
    test_tie_on_repeats_and_length_more_even_wins()
    test_full_triple_tie_goes_to_race()
    print("COLOR_IN_ARENA 2/2 passed")
