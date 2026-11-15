#!/usr/bin/env python3
"""Tests for the mutation-rate-as-a-PASS (gate) design in stage_arena
(Adrian's call, 2026-11-13): repeats are a GATE, not the ranking.
A variant is eligible only when ALL hold: (1) it passes the
mutation-rate bar (repeat slope >= 0.50, i.e. repeats >= 50 at
budget 100); (2) it beats the random floor on REPEATS; (3) it beats
the live net on QUALITY (quality key strictly greater than the live
net's); (4) it passes fit-back. Ranking among eligible variants is
by the QUALITY key (efficiency, -total, even, -n_noop) -- most
repeats per move first, then least Marketplace total (bounty +
avg_cost), then most even color spread, then fewest no-ops. The
no-op is the last key element (Adrian's call, 2026-11-13): a move
that runs but never CHANGES the tree is a ranking penalty, not a
block -- a pick with a no-op can still win outright if it is more
efficient, cheaper, or more even. Repeats appear in the ranking
key only as efficiency (repeats per move).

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
# CLEAN2 and NOOP2 are the no-op pair (verified against
# color_evenness and fitback_pick.count_noops): both are len 2 at
# even 0.5 (two classes, one each), but CLEAN2 is no-op-free
# while NOOP2 carries COMMUTE_ADD, a Batch 5 no-op. Under the
# efficiency+Marketplace key the pair must also tie on efficiency
# (same scripted repeats and length) and on total: both have bounty
# 0.0 and avg_cost 1.6 (total 1.6) in the test's market order (live
# FIVE, floor FIVE, then variant 1, then variant 2). Same efficiency,
# same total, same evenness -- only the no-op count separates them.
ONE = ['EXPAND_POW']                                        # len 1, even 0.0
EVEN = ['EXPAND_POW', 'COLLECT']                            # len 2, even 0.5
CLEAN2 = ['DISTRIBUTE', 'COMBINE_POW']                      # len 2, even 0.5, n_noop 0
NOOP2 = ['EXPAND_POW', 'COMMUTE_ADD']                       # len 2, even 0.5, n_noop 1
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
    """The headline case: a 2-move 60-repeat pick beats a 5-move
    99-repeat pick outright. Repeats do NOT rank -- the 99-repeat
    pick cannot beat the live net (also 99 repeats, 5 moves) on
    quality, so it is not even eligible; the short pick passes the
    bar, beats the floor on repeats, beats the live net on quality,
    and wins alone."""
    scripted = Scripted(
        [(99, [99, 99, 99], FIVE),   # live net: 99 reps, 5 moves
         (0, [0, 0, 0], FIVE)] +         # random floor: 0 reps
        [(99, [99, 99, 99], FIVE),   # variant 1: 99 reps, 5 moves
         (60, [60, 60, 60], EVEN)] + # variant 2: 60 reps, 2 moves
        [(0, [0, 0, 0], FIVE)] * 14)     # variants 3-16: 0 reps
    arena = run_arena(scripted)
    check(arena["written"] == 2,
          f"short 60-repeat pick should beat the bloated 99-repeat "
          f"pick outright, written={arena['written']}")
    check(arena["race"] is None,
          "no race should run when the short pick wins outright")
    check(arena["live_updated"] is True, "live net should update")
    v1 = arena["variants"][0]
    check(v1["bar_pass"] is True, "99 repeats pass the bar")
    check(v1["above_floor"] is True, "99 repeats beat the 0 floor")
    check(v1["above_live"] is False,
          "a 5-move pick cannot beat the live net's 5-move pick "
          "on quality, so it is not eligible")
    v2 = arena["variants"][1]
    check(v2["bar_pass"] is True, "60 repeats pass the bar")
    check(v2["above_live"] is True,
          "a 2-move pick beats the live net's 5-move pick on quality")
    print("PASS short_pick_beats_bloated_pick: written variant 2 "
          "(60 reps, 2 moves) over variant 1 (99 reps, 5 moves)")


def test_below_bar_shortest_not_eligible():
    """A below-bar variant (45 repeats, slope 0.45) is NOT eligible
    even though it is the shortest pick (1 move). The gate is a
    pass, not a ranking -- short does not save it."""
    scripted = Scripted(
        [(99, [99, 99, 99], FIVE),
         (0, [0, 0, 0], FIVE)] +
        [(45, [45, 45, 45], ONE),         # variant 1: 45 reps, 1 move
         (60, [60, 60, 60], EVEN)] +  # variant 2: 60 reps, 2 moves
        [(0, [0, 0, 0], FIVE)] * 14)
    arena = run_arena(scripted)
    check(arena["written"] == 2,
          f"the eligible 2-move pick should win, not the below-bar "
          f"1-move pick, written={arena['written']}")
    check(arena["live_updated"] is True, "live net should update")
    v1 = arena["variants"][0]
    check(v1["bar_pass"] is False,
          f"45 repeats (slope 0.45) must fail the bar, "
          f"slope={v1['slope']}")
    print("PASS below_bar_shortest_not_eligible: variant 1 (45 reps, "
          "1 move) barred; variant 2 (60 reps, 2 moves) wins")


def test_does_not_beat_floor_not_eligible():
    """A variant that does not beat the random floor on repeats is
    NOT eligible, even though it passes the bar and beats the live
    net on quality. The floor gate is repeat-based."""
    scripted = Scripted(
        [(99, [99, 99, 99], FIVE),
         (75, [75, 75, 75], FIVE)] +  # random floor: 75 reps
        [(60, [60, 60, 60], EVEN)] +  # variant 1: 60 reps, 2 moves
        [(0, [0, 0, 0], FIVE)] * 15)      # variants 2-16: 0 reps
    arena = run_arena(scripted)
    check(arena["written"] is None,
          f"nothing should be written when no variant beats the "
          f"floor on repeats, written={arena['written']}")
    check(arena["live_updated"] is False, "live net must not update")
    check(arena["race"] is None, "no race should run with no eligible")
    v1 = arena["variants"][0]
    check(v1["bar_pass"] is True, "60 repeats pass the bar")
    check(v1["above_floor"] is False,
          "60 repeats do not beat the 75-repeat floor")
    check(v1["above_live"] is True,
          "it DOES beat the live net on quality -- the floor gate "
          "is what blocks it")
    print("PASS does_not_beat_floor_not_eligible: variant 1 (60 "
          "reps) blocked by the 75-repeat floor; nothing written")


def test_noop_loses_to_clean_same_length_evenness():
    """Same efficiency (30.0) AND same total (1.6) AND same evenness
    (0.5): the pick with a no-op loses to the clean pick on the last
    quality-key element. CLEAN2 has quality (30.0, -1.6, 0.5, 0);
    NOOP2 has (30.0, -1.6, 0.5, -1). Both pass the bar, beat the
    floor on repeats, and beat the live net (5 moves) on quality --
    so both are eligible, and the clean one wins outright. The no-op
    is a ranking penalty, not a block, but it does cost an
    efficiency-total-evenness tie."""
    scripted = Scripted(
        [(99, [99, 99, 99], FIVE),
         (0, [0, 0, 0], FIVE)] +
        [(60, [60, 60, 60], NOOP2),   # variant 1: 60 reps, 2 moves, n_noop 1
         (60, [60, 60, 60], CLEAN2)] +  # variant 2: 60 reps, 2 moves, n_noop 0
        [(0, [0, 0, 0], FIVE)] * 14)
    arena = run_arena(scripted)
    check(arena["written"] == 2,
          f"clean pick should beat the no-op pick on the same "
          f"length and evenness, written={arena['written']}")
    check(arena["race"] is None,
          "no race should run when the no-op count decides it")
    check(arena["live_updated"] is True, "live net should update")
    v1 = arena["variants"][0]
    v2 = arena["variants"][1]
    check(v1["n_noop"] == 1, f"NOOP2 should record n_noop 1, got {v1['n_noop']}")
    check(v2["n_noop"] == 0, f"CLEAN2 should record n_noop 0, got {v2['n_noop']}")
    check(v2["qkey"] > v1["qkey"],
          f"clean qkey {v2['qkey']} should beat no-op qkey {v1['qkey']}")
    print("PASS noop_loses_to_clean_same_length_evenness: written "
          "variant 2 (clean, (30.0, -1.6, 0.5, 0)) over variant 1 "
          "(no-op, (30.0, -1.6, 0.5, -1))")


def test_noop_can_still_win_when_shorter():
    """A pick with a no-op can still win outright when it is more
    efficient. NOOP2 (2 moves, 60 reps, efficiency 30.0, n_noop 1)
    beats FIVE (5 moves, 99 reps, efficiency 19.8, n_noop 0):
    efficiency dominates the quality key, so the no-op's
    fourth-element penalty never gets reached. The 5-move pick
    cannot beat the live net's identical 5-move pick on quality --
    same efficiency, but the Marketplace charges the later duplicate
    more, so its total is higher -- so it is not even eligible."""
    scripted = Scripted(
        [(99, [99, 99, 99], FIVE),
         (0, [0, 0, 0], FIVE)] +
        [(60, [60, 60, 60], NOOP2),   # variant 1: 60 reps, 2 moves, n_noop 1
         (99, [99, 99, 99], FIVE)] +  # variant 2: 99 reps, 5 moves, n_noop 0
        [(0, [0, 0, 0], FIVE)] * 14)
    arena = run_arena(scripted)
    check(arena["written"] == 1,
          f"short no-op pick should beat the longer clean pick, "
          f"written={arena['written']}")
    check(arena["race"] is None,
          "no race should run when the short pick wins outright")
    check(arena["live_updated"] is True, "live net should update")
    v1 = arena["variants"][0]
    v2 = arena["variants"][1]
    check(v1["n_noop"] == 1, f"NOOP2 should record n_noop 1, got {v1['n_noop']}")
    check(v2["above_live"] is False,
          "a 5-move pick cannot beat the live net's 5-move pick "
          "on quality, so it is not eligible")
    print("PASS noop_can_still_win_when_shorter: written variant 1 "
          "(2 moves, n_noop 1) over variant 2 (5 moves, n_noop 0)")


if __name__ == "__main__":
    test_short_pick_beats_bloated_pick()
    test_below_bar_shortest_not_eligible()
    test_does_not_beat_floor_not_eligible()
    test_noop_loses_to_clean_same_length_evenness()
    test_noop_can_still_win_when_shorter()
    print("MUTATION_RATE_GATE 5/5 passed")
