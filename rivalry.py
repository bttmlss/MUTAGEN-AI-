#!/usr/bin/env python3
"""Rivalry between two arenas.

Each arena still runs on its own: a population, a micro pass, a macro
pass. Then the two champions face each other.

A loss pays the loss penalty. A tie pays the tie penalty, and the tie
penalty is larger. Only a win that is also above chance is written
into that arena's selector. A loss does not get written. A tie writes
neither side.
"""
LOSS_PENALTY = 1.0
TIE_PENALTY = 2.0


def _tied(a, b):
    return abs(a - b) <= 1e-9


def penalties(score_a, score_b):
    """Return (penalty_a, penalty_b)."""
    if _tied(score_a, score_b):
        return TIE_PENALTY, TIE_PENALTY
    if score_a < score_b:
        return LOSS_PENALTY, 0.0
    return 0.0, LOSS_PENALTY


def adjusted(score, penalty):
    return score - penalty


def judge(score_a, score_b):
    """Who came out ahead after the penalty.

    Returns 'a', 'b', or 'tie'. A raw tie stays a tie: both paid the
    same greater penalty, so neither is ahead.
    """
    pa, pb = penalties(score_a, score_b)
    aa, ab = adjusted(score_a, pa), adjusted(score_b, pb)
    if _tied(aa, ab):
        return "tie", pa, pb
    if aa > ab:
        return "a", pa, pb
    return "b", pa, pb
