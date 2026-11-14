#!/usr/bin/env python3
"""Tests for the layer-1-native fit-back check (fitback_pick.py) and
its wiring into stage_arena as the fourth write-back condition.

Fit-back only asks whether a pick plugs in and the model still runs.
Bloat is NOT a fit-back concern (Adrian's correction, 2026-11-13):
how well a pick plays -- including how compact it is -- is the
tournament's job, scored by the yardstick, not gated here. The no-op
is NOT a fit-back concern either (Adrian's call, 2026-11-13): a move
that runs but never CHANGES the tree is a tournament ranking penalty
(the last quality-key element, -n_noop), not a fit-back fail.
Fit-back's DEAD_MOVE is feasibility only -- a move with no legal site
on any probe. So a pick carrying a Batch 5 no-op now PASSES fit-back,
while a pick carrying a move with no legal site still FAILs. SEED_M0
is the passing control.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from fitback_pick import fitback_pick
from run_design_b import build_probes

PROBES = build_probes()
WINNER_199 = ['MACRO3', 'EXPAND_POW', 'MACRO3', 'EXPAND_POW', 'MACRO3']


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_winner_199_passes():
    """The 199 winner's pick passes all five checks (VOCAB, GATE,
    DEAD_MOVE, VALUE, MINI_RUN). It is bloated (it grows SYNTH4 21 ->
    35 nodes, 1.67x), but bloat is NOT a fit-back concern (Adrian's
    correction, 2026-11-13): fit-back only asks whether the pick
    plugs in and the model still runs. Compactness is the
    tournament's job."""
    v, reason, rep = fitback_pick(WINNER_199, PROBES)
    check(v == "PASS", f"winner pick should PASS, got {v}: {reason}")
    check(("VOCAB", "pass") in rep["checks"], "VOCAB should pass")
    check(("GATE", "pass") in rep["checks"], "GATE should pass")
    check(("DEAD_MOVE", "pass") in rep["checks"], "DEAD_MOVE should pass")
    check(("VALUE", "pass") in rep["checks"], "VALUE should pass")
    check(("MINI_RUN", "pass") in rep["checks"], "MINI_RUN should pass")
    print("PASS winner_199_passes: mini-run champion",
          rep["mini_run_champion"], "via", rep["mini_run_via"])


def test_noop_passes_fitback():
    """A pick that runs forward but carries a Batch 5 no-op now
    PASSES fit-back (Adrian's call, 2026-11-13): the no-op moved
    from fit-back into the tournament, where it is a ranking penalty
    (the last quality-key element), not a block. Both no-ops pin the
    same way. The pick must clear all five checks, including the
    mini-run."""
    for dead in ("COMMUTE_ADD", "ASSOCIATE_ADD"):
        seq = ['EXPAND_POW', 'DISTRIBUTE', dead]
        v, reason, rep = fitback_pick(seq, PROBES)
        check(v == "PASS", f"{dead} pick should PASS, got {v}: {reason}")
        check(("GATE", "pass") in rep["checks"],
              f"{dead} pick should clear the GATE first")
        check(("DEAD_MOVE", "pass") in rep["checks"],
              f"{dead} pick should clear the feasibility-only "
              f"DEAD_MOVE check")
        check(rep.get("n_noop") == 1,
              f"{dead} pick should record n_noop 1, got {rep.get('n_noop')}")
        print(f"PASS noop_passes_fitback ({dead}): n_noop "
              f"{rep['n_noop']}, mini-run champion "
              f"{rep['mini_run_champion']}")


def test_infeasible_move_fails():
    """A pick that runs forward but carries a move with no legal site
    on any probe still FAILs on DEAD_MOVE (feasibility). ADD_FRAC
    has no legal site after SEED_M0 on any of the 8 gate probes --
    the trace stops at it -- so the pick does not plug in. The pick
    clears the GATE first (SEED_M0's work already gives forward), so
    the failure is the feasibility check itself, not the gate."""
    seq = ['EXPAND_POW', 'DISTRIBUTE', 'COLLECT', 'ADD_FRAC']
    v, reason, rep = fitback_pick(seq, PROBES)
    check(v == "FAIL", f"infeasible pick should FAIL, got {v}")
    check(reason == "DEAD_MOVE: ADD_FRAC",
          f"reason should be DEAD_MOVE: ADD_FRAC, got {reason}")
    check(("GATE", "pass") in rep["checks"],
          "infeasible pick should clear the GATE first")
    print("PASS infeasible_move_fails:", reason)


def test_unknown_move_fails():
    v, reason, _rep = fitback_pick(['EXPAND_POW', 'NOT_A_MOVE'], PROBES)
    check(v == "FAIL", f"unknown-move pick should FAIL, got {v}")
    check(reason.startswith("UNKNOWN_MOVE"),
          f"reason should be UNKNOWN_MOVE, got {reason}")
    print("PASS unknown_move_fails:", reason)


def test_never_runs_fails_gate():
    v, reason, _rep = fitback_pick(['COMMUTE_ADD'], PROBES)
    check(v == "FAIL", f"never-runs pick should FAIL, got {v}")
    check(reason.startswith("GATE"), f"reason should be GATE, got {reason}")
    print("PASS never_runs_fails_gate:", reason)


def test_seed_m0_passes():
    """SEED_M0 clears all six checks, including the mini-run. The
    check is satisfiable; it is the winner's pick that is bloated,
    not the check that is impossible."""
    v, reason, rep = fitback_pick(['EXPAND_POW', 'DISTRIBUTE', 'COLLECT'],
                                  PROBES)
    check(v == "PASS", f"SEED_M0 should PASS, got {v}: {reason}")
    check(("MINI_RUN", "pass") in rep["checks"], "MINI_RUN should pass")
    check(rep["mini_run_champion"] is not None, "mini-run named a champion")
    print("PASS seed_m0_passes: mini-run champion",
          rep["mini_run_champion"], "via", rep["mini_run_via"])


def test_mini_run_leaves_no_trace():
    """The mini-run snapshots and restores the global WON list, so
    checking a pick does not pollute the main loop's history."""
    from layer1_repeat_round import WON
    before = list(WON)
    fitback_pick(['EXPAND_POW', 'DISTRIBUTE', 'COLLECT'], PROBES)
    check(list(WON) == before, "WON changed by the mini-run")
    print("PASS mini_run_leaves_no_trace")


def test_arena_writes_back_winner():
    """Integration: when the arena names a unique 199 winner whose
    pick passes fit-back, the write-back goes through: the winner is
    written, the live net updates and saves, and the fit-back reason
    recorded is PASS.

    _stage_ones is scripted (as in test_lexicographic.py) so the arena
    names WINNER_199. That is deliberate: since the nudge became
    relative (2026-11-13, Adrian's call), a fresh net's arena no
    longer names a fit-back-passing 199 winner on its own — at the
    0.05 default nothing scores, and at 0.27 the 199 winners carry
    ADD_FRAC (no legal site after the earlier moves -- infeasible,
    still blocked by fit-back) or a no-op (now a tournament ranking
    penalty, not a block). What this test covers is the write-back
    path, not the nudge.
    """
    import net_arena as na
    from net_arena import stage_arena
    from net_picks_move import MovePickerPolicy

    DEAD = ['EXP_MERGE', 'MACRO6', 'MACRO12', 'SPLIT_DENOM', 'SPLIT_DENOM']
    # LIVE_PICK is the scripted live net's pick. Under the
    # mutation-rate gate (Adrian's call, 2026-11-13) a variant must
    # beat the live net on QUALITY, not repeats -- so the live pick
    # must be worse on quality than WINNER_199 or nothing is
    # eligible. WINNER_199 has quality (-5, 0.48); LIVE_PICK is 5
    # moves at even 0.32, quality (-5, 0.32), so variant 14 beats
    # it on quality. (DEAD is even 0.64 -- it would beat WINNER_199
    # on quality, which is why the live entry cannot be DEAD.)
    LIVE_PICK = ['EXPAND_POW', 'DISTRIBUTE', 'COLLECT',
                 'EXPAND_POW', 'DISTRIBUTE']
    # Call order in stage_arena: live, floor, then variants 1..16.
    returns = [(0, [0, 0, 0], LIVE_PICK), (0, [0, 0, 0], DEAD)]
    returns += [(0, [0, 0, 0], DEAD)] * 16
    returns[2 + 13] = (199, [199, 199, 199], WINNER_199)  # variant 14
    calls = [0]

    def scripted(policy, parent, probes, trials, seed):
        i = calls[0]
        calls[0] += 1
        return returns[i]

    orig = na._stage_ones
    na._stage_ones = scripted
    try:
        live = MovePickerPolicy(seed=11)
        before = {k: v.copy() for k, v in live.params.items()}
        arena = stage_arena(variants=16, trials=3, seed=11,
                            live_net=live,
                            live_path="/tmp/test_fitback_live_net.npz")
    finally:
        na._stage_ones = orig
    bests = [r["best"] for r in arena["variants"]]
    check(max(bests) == 199, f"expected a 199 winner, bests {bests}")
    check(arena["written"] == 14,
          f"winner should be variant 14, written={arena['written']}")
    check(arena["live_updated"] is True, "live net should update")
    fb = arena.get("fitback")
    check(fb is not None, "fitback reason should be recorded")
    check(fb["verdict"] == "PASS", f"fitback should PASS, got {fb}")
    check(fb["seq"] == WINNER_199, f"checked pick should be the winner, got {fb['seq']}")
    changed = any(not (live.params[k] == before[k]).all() for k in before)
    check(changed, "live net weights did not change after the write-back")
    check(os.path.exists("/tmp/test_fitback_live_net.npz"),
          "write-back should save the net")
    os.remove("/tmp/test_fitback_live_net.npz")
    print("PASS arena_writes_back_winner:", fb["reason"])


if __name__ == "__main__":
    test_winner_199_passes()
    test_noop_passes_fitback()
    test_infeasible_move_fails()
    test_unknown_move_fails()
    test_never_runs_fails_gate()
    test_seed_m0_passes()
    test_mini_run_leaves_no_trace()
    test_arena_writes_back_winner()
    print("FITBACK_PICK 8/8 passed")
