#!/usr/bin/env python3
"""Tests for the macro prune at stage_arena write-back (Adrian,
2026-11-13, "can we add a macro to the arena"): after a winner is
chosen AND passes fit-back, its pick is pruned by one move with
macro_leave, and the pruned pick is what gets recorded.

_stage_ones and _fitback_check are scripted (monkeypatched) so each
scenario is deterministic; the prune itself runs for real on the real
math probes, so the picks must be real sequences. macro_leave only
accepts a "cut" -- on failure it returns (seed, "scorched"), which
must NOT be recorded as the pick.

Note: for the unique-winner path "written" stays the variant number
(as before, and as test_lexicographic.py asserts); the pruned pick is
recorded as "written_seq" and in "macro_prune". For the race path
"written" IS the pick, so it becomes the pruned pick directly.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import net_arena as na
from net_picks_move import MovePickerPolicy

# Real sequences, checked against macro_leave with the real probes:
# FIVE cuts to 4 moves; TWO cannot be cut (macro_leave returns
# (SEED_M0, "scorched")).
FIVE = ['EXPAND_POW', 'DISTRIBUTE', 'COLLECT', 'EXPAND_POW', 'DISTRIBUTE']
FOUR = ['EXPAND_POW', 'DISTRIBUTE', 'COLLECT', 'EXPAND_POW']
TWO = ['EXPAND_POW', 'DISTRIBUTE']
# Disjoint fresh-move pair for the race test: identical sequences
# no longer tie under the Marketplace (the second copy of a sequence
# is charged more for its moves, so its total is higher). These two
# share no moves, so each is priced from a fresh usage count: both
# have bounty 0.0, avg_cost 1.2, total 1.2, even 0.5, n_noop 0 --
# identical quality keys, so the race fires.
TIE_A = ['FACTOR', 'COMBINE_POW']
TIE_B = ['SUM_CUBES', 'EXPAND_SQUARE']
# Picks for the scripted LIVE net only. Under the mutation-rate gate
# (Adrian's call, 2026-11-13) a variant must beat the live net on
# QUALITY, so the live pick must be worse on quality than the
# winning variant's pick: FIVE_UNEVEN is 5 moves at even 0.0
# (quality (-5, 0.0, 0)) vs FIVE at even 0.32 (quality (-5, 0.32, 0));
# THREE is 3 moves at even 0.0 (quality (-3, 0.0, 0)) vs TWO at
# quality (-2, 0.0, 0). Scripted repeats are 60 so the variants pass
# the mutation-rate bar (slope 0.50 at budget 100). All picks here
# are no-op-free, so the no-op key element is 0 throughout.
FIVE_UNEVEN = ['EXPAND_POW', 'DISTRIBUTE', 'EXPAND_POW',
               'DISTRIBUTE', 'EXPAND_POW']
THREE = ['EXPAND_POW', 'DISTRIBUTE', 'EXPAND_POW']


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


def run_arena(scripted, race_winner=None):
    """Run stage_arena with scripted _stage_ones and a fit-back that
    always passes. If race_winner is given, race_after_tie is also
    scripted to return it (used for the full-tuple tie path)."""
    orig_stage_ones = na._stage_ones
    orig_fitback = na._fitback_check
    na._stage_ones = scripted
    na._fitback_check = lambda seq, probes: ("PASS", "mock pass", {})
    orig_race = None
    if race_winner is not None:
        import layer1_repeat_round as lrr
        orig_race = lrr.race_after_tie
        lrr.race_after_tie = lambda parent, tied, probes: (
            tuple(race_winner),
            {"path": "checkpoint", "checkpoint_s": 0.1,
             "checkpoint_steps": 1, "scorched_s": 0.2,
             "scorched_rounds": 1})
    try:
        live = MovePickerPolicy(seed=11)
        return na.stage_arena(variants=16, trials=3, seed=11, scale=0.05,
                              live_net=live,
                              live_path="/tmp/test_macro_live_net.npz")
    finally:
        na._stage_ones = orig_stage_ones
        na._fitback_check = orig_fitback
        if orig_race is not None:
            import layer1_repeat_round as lrr
            lrr.race_after_tie = orig_race
        if os.path.exists("/tmp/test_macro_live_net.npz"):
            os.remove("/tmp/test_macro_live_net.npz")


def test_unique_winner_pruned():
    """Unique winner, prunable pick: FIVE (5 moves) comes back as a
    4-move recorded pick with a macro_prune record. Weights still move."""
    scripted = Scripted(
        [(0, [0, 0, 0], FIVE_UNEVEN),   # live net (worse on quality)
         (0, [0, 0, 0], FIVE)] +        # random floor
        [(60, [60, 60, 60], FIVE)] +  # variant 1: 60 reps, 5 moves
        [(0, [0, 0, 0], FIVE)] * 15)    # variants 2-16: 0 reps
    arena = run_arena(scripted)
    check(arena["written"] == 1,
          f"written should stay the variant number, got {arena['written']}")
    check(arena["written_seq"] == FOUR,
          f"recorded pick should be pruned to 4 moves, got {arena['written_seq']}")
    check(arena["macro_prune"] is not None, "macro_prune should be recorded")
    check(arena["macro_prune"]["from"] == FIVE, "macro_prune from should be FIVE")
    check(arena["macro_prune"]["to"] == FOUR, "macro_prune to should be FOUR")
    check(arena["macro_prune"]["path"] == "cut", "macro_prune path should be cut")
    check(arena["live_updated"] is True, "live net should update")
    print("PASS unique_winner_pruned: FIVE -> FOUR, written_seq 4 moves")


def test_unique_winner_uncuttable():
    """Unique winner, uncuttable pick: TWO cannot be cut (macro_leave
    returns scorched), so the pick comes back unchanged and
    macro_prune is None -- the seed must NOT be recorded as the pick."""
    scripted = Scripted(
        [(0, [0, 0, 0], THREE),         # live net (worse on quality)
         (0, [0, 0, 0], TWO)] +         # random floor
        [(60, [60, 60, 60], TWO)] + # variant 1: 60 reps, 2 moves
        [(0, [0, 0, 0], TWO)] * 15)     # variants 2-16: 0 reps
    arena = run_arena(scripted)
    check(arena["written"] == 1,
          f"written should stay the variant number, got {arena['written']}")
    check(arena["written_seq"] == TWO,
          f"uncuttable pick should come back unchanged, got {arena['written_seq']}")
    check(arena["macro_prune"] is None,
          f"macro_prune should be None, got {arena['macro_prune']}")
    check(arena["live_updated"] is True, "live net should update")
    print("PASS unique_winner_uncuttable: TWO unchanged, macro_prune None")


def test_race_winner_pruned():
    """Full quality-key tie -> race winner FIVE (5 moves) comes back
    pruned to 4 moves. Here "written" IS the pick, so it becomes the
    pruned pick directly. No weights move on a race win. The tie is
    built from the disjoint TIE_A/TIE_B pair (identical quality
    keys); identical sequences no longer tie, because the Marketplace
    charges the second copy of a sequence more for its moves."""
    scripted = Scripted(
        [(0, [0, 0, 0], FIVE_UNEVEN),   # live net (worse on quality)
         (0, [0, 0, 0], FIVE)] +        # random floor
        [(60, [60, 60, 60], TIE_A),  # variant 1: 60 reps, 2 moves
         (60, [60, 60, 60], TIE_B)] +  # variant 2: same key -> tie
        [(0, [0, 0, 0], FIVE)] * 14)    # variants 3-16: 0 reps
    arena = run_arena(scripted, race_winner=FIVE)
    check(arena["written"] == FOUR,
          f"race written pick should be pruned to 4 moves, got {arena['written']}")
    check(arena["written_seq"] == FOUR,
          f"written_seq should match the pruned pick, got {arena['written_seq']}")
    check(arena["macro_prune"] is not None, "macro_prune should be recorded")
    check(arena["macro_prune"]["to"] == FOUR, "macro_prune to should be FOUR")
    check(arena["live_updated"] is False, "no weights move on a race win")
    print("PASS race_winner_pruned: FIVE -> FOUR, written is the pruned pick")


if __name__ == "__main__":
    test_unique_winner_pruned()
    test_unique_winner_uncuttable()
    test_race_winner_pruned()
    print("MACRO_IN_ARENA 3/3 passed")
