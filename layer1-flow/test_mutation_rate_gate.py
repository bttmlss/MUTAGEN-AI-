#!/usr/bin/env python3
"""Tests for the mutation-rate-as-a-PASS (gate) design in stage_arena
(Adrian's call, 2026-11-13): repeats are a GATE, not the ranking.
A variant is eligible only when ALL hold: (1) it passes the
mutation-rate bar (repeat slope >= 0.50, i.e. repeats >= 100 at
budget 200); (2) it beats the random floor on REPEATS; (3) it beats
the live net on QUALITY (quality key strictly greater than the live
net's); (4) it passes fit-back. Ranking among eligible variants is
by the QUALITY key (-len(seq), even) -- shortest pick first, then
most even color spread. Repeats do NOT appear in the ranking key.

_stage_ones and _fitback_check are scripted (monkeypatched) so each
scenario is deterministic: the gate and the ranking are what is
under test here, not the sandbox or fit-back. color_evenness runs
for real on the scripted seqs (the color code is part of the quality
key under test).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import net_arena as na
from net_picks_move import MovePickerPolicy

# Picks with real evenness (verified against
# layer1_repeat_round.color_evenness): EXPAND_POW and DISTRIBUTE are
# both class EXPAND; COLLECT is a different class. EVEN is a balanced
# two-color mix (even 0.5); FIVE is 4 EXPAND + 1 COLLECT (even 0.32);
# ONE is a single move (even 0.0).
ONE = ['EXPAND_POW']                                        # len 1, even 0.0
EVEN = ['EXPAND_POW', 'COLLECT']                            # len 2, even 0.5
FIVE = ['EXPAND_POW', 'DISTRIBUTE', 'COLLECT',
        'EXPAND_POW', 'DISTRIBUTE']                         # len 5, even 0.32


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
    always passes, so only the gate and the ranking decide the
    outcome."""
    orig_stage_ones = na._stage_ones
    orig_fitback = na._fitback_check
    na._stage_ones = scripted
    na._fitback_check = lambda seq, probes: ("PASS", "mock pass", {})
    try:
        live = MovePickerPolicy(seed=11)
        return na.stage_arena(variants=16, trials=3, seed=11, scale=1.0,
                              live_net=live,
                              live_path="/tmp/test_gate_live_net.npz")
    finally:
        na._stage_ones = orig_stage_ones
        na._fitback_check = orig_fitback
        if os.path.exists("/tmp/test_gate_live_net.npz"):
            os.remove("/tmp/test_gate_live_net.npz")


def test_short_pick_beats_bloated_pick():
    """The headline case: a 2-move 120-repeat pick beats a 5-move
    199-repeat pick outright. Repeats do NOT rank -- the 199-repeat
    pick cannot beat the live net (also 199 repeats, 5 moves) on
    quality, so it is not even eligible; the short pick passes the
    bar, beats the floor on repeats, beats the live net on quality,
    and wins alone."""
    scripted = Scripted(
        [(199, [199, 199, 199], FIVE),   # live net: 199 reps, 5 moves
         (0, [0, 0, 0], FIVE)] +         # random floor: 0 reps
        [(199, [199, 199, 199], FIVE),   # variant 1: 199 reps, 5 moves
         (120, [120, 120, 120], EVEN)] + # variant 2: 120 reps, 2 moves
        [(0, [0, 0, 0], FIVE)] * 14)     # variants 3-16: 0 reps
    arena = run_arena(scripted)
    check(arena["written"] == 2,
          f"short 120-repeat pick should beat the bloated 199-repeat "
          f"pick outright, written={arena['written']}")
    check(arena["race"] is None,
          "no race should run when the short pick wins outright")
    check(arena["live_updated"] is True, "live net should update")
    v1 = arena["variants"][0]
    check(v1["bar_pass"] is True, "199 repeats pass the bar")
    check(v1["above_floor"] is True, "199 repeats beat the 0 floor")
    check(v1["above_live"] is False,
          "a 5-move pick cannot beat the live net's 5-move pick "
          "on quality, so it is not eligible")
    v2 = arena["variants"][1]
    check(v2["bar_pass"] is True, "120 repeats pass the bar")
    check(v2["above_live"] is True,
          "a 2-move pick beats the live net's 5-move pick on quality")
    print("PASS short_pick_beats_bloated_pick: written variant 2 "
          "(120 reps, 2 moves) over variant 1 (199 reps, 5 moves)")


def test_below_bar_shortest_not_eligible():
    """A below-bar variant (90 repeats, slope 0.45) is NOT eligible
    even though it is the shortest pick (1 move). The gate is a
    pass, not a ranking -- short does not save it."""
    scripted = Scripted(
        [(199, [199, 199, 199], FIVE),
         (0, [0, 0, 0], FIVE)] +
        [(90, [90, 90, 90], ONE),         # variant 1: 90 reps, 1 move
         (120, [120, 120, 120], EVEN)] +  # variant 2: 120 reps, 2 moves
        [(0, [0, 0, 0], FIVE)] * 14)
    arena = run_arena(scripted)
    check(arena["written"] == 2,
          f"the eligible 2-move pick should win, not the below-bar "
          f"1-move pick, written={arena['written']}")
    check(arena["live_updated"] is True, "live net should update")
    v1 = arena["variants"][0]
    check(v1["bar_pass"] is False,
          f"90 repeats (slope 0.45) must fail the bar, "
          f"slope={v1['slope']}")
    print("PASS below_bar_shortest_not_eligible: variant 1 (90 reps, "
          "1 move) barred; variant 2 (120 reps, 2 moves) wins")


def test_does_not_beat_floor_not_eligible():
    """A variant that does not beat the random floor on repeats is
    NOT eligible, even though it passes the bar and beats the live
    net on quality. The floor gate is repeat-based."""
    scripted = Scripted(
        [(199, [199, 199, 199], FIVE),
         (150, [150, 150, 150], FIVE)] +  # random floor: 150 reps
        [(120, [120, 120, 120], EVEN)] +  # variant 1: 120 reps, 2 moves
        [(0, [0, 0, 0], FIVE)] * 15)      # variants 2-16: 0 reps
    arena = run_arena(scripted)
    check(arena["written"] is None,
          f"nothing should be written when no variant beats the "
          f"floor on repeats, written={arena['written']}")
    check(arena["live_updated"] is False, "live net must not update")
    check(arena["race"] is None, "no race should run with no eligible")
    v1 = arena["variants"][0]
    check(v1["bar_pass"] is True, "120 repeats pass the bar")
    check(v1["above_floor"] is False,
          "120 repeats do not beat the 150-repeat floor")
    check(v1["above_live"] is True,
          "it DOES beat the live net on quality -- the floor gate "
          "is what blocks it")
    print("PASS does_not_beat_floor_not_eligible: variant 1 (120 "
          "reps) blocked by the 150-repeat floor; nothing written")


if __name__ == "__main__":
    test_short_pick_beats_bloated_pick()
    test_below_bar_shortest_not_eligible()
    test_does_not_beat_floor_not_eligible()
    print("MUTATION_RATE_GATE 3/3 passed")
