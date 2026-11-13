#!/usr/bin/env python3
"""Market-attention router: attention as sparring, paying attention to
the MARKET (Adrian's call, 2026-11-05).

The router is attention as sparring (his Nov 4 idea): lines compete for
the router's attention, attention is the prize, being ignored is the
cut. The market is the marketplace price system — each macro has a
price, inflating by PRICE_STEP as it is used.

RULE (one sentence): on each gate probe, the router attends to the
CHEAPEST macro that FIRES on that probe (lowest price; ties broken by
lowest macro name), and a macro's attention score is the number of
gate probes where it is the cheapest firing macro — a macro with
score 0 got no attention (ignored).

FIRES reuses macro_bank.macro_fires (a macro fires on a probe when ALL
of its singles execute in that trace and each one changes the
equation); this module does not re-implement firing. Traces are run
with the same per-probe test seeds evaluate() uses, so the router's
firing determination matches the loop's.
"""
import random
from fastmoves import apply_sequence_fast
from macro_bank import macro_fires
from run_design_b import PROBE_ORDER_6 as PROBE_ORDER, PROBE_TEST_SEEDS

BASE_PRICE = 1.0   # price of a macro never used in this run (marketplace base)


def _equation(probe):
    """A probe is a Clone (has .equation) or a bare expr."""
    return probe.equation if hasattr(probe, "equation") else probe


def _fires(name, equation, seed):
    """True if the single macro `name` fully fires on this equation."""
    tr = apply_sequence_fast(equation, [name], random.Random(seed),
                             track_idx=True, hard_stop=True, render_states=False)
    return macro_fires(tr, (name,)) >= 1


def attention_scores(candidates, prices, probes):
    """Attention scores for the candidate macros on the gate probes.

    candidates: list of macro names (stock + banked).
    prices: dict macro_name -> price (float); a missing entry means the
        macro was never used, i.e. the base price.
    probes: gate probes, as build_probes() returns ({label: Clone}) or
        as a {label: expr} dict.
    Returns (scores, attended): scores is a dict macro_name -> int =
        number of gate probes where that macro is the cheapest firing
        macro (0 = ignored); attended is a dict probe_name -> the
        attended macro name, or None if no candidate fired there.
    Deterministic: same inputs -> same outputs (fixed per-probe seeds,
    ties broken by lowest macro name).
    """
    scores = {name: 0 for name in candidates}
    attended = {}
    for p in PROBE_ORDER:
        if p not in probes:
            attended[p] = None
            continue
        seed = PROBE_TEST_SEEDS.get(p, 0)
        eq = _equation(probes[p])
        firing = [name for name in candidates if _fires(name, eq, seed)]
        if not firing:
            attended[p] = None
            continue
        # Cheapest firing macro; ties by lowest macro name.
        winner = min(firing, key=lambda n: (prices.get(n, BASE_PRICE), n))
        scores[winner] += 1
        attended[p] = winner
    return scores, attended


def pick_winner(scores, totals):
    """The macro-phase winner under market attention.

    scores: dict macro_name -> attention score (int).
    totals: dict macro_name -> total (bounty + avg_cost).
    Winner is the macro with the HIGHEST attention score; ties broken
    by LOWEST total; further ties by lowest macro name. If every score
    is 0, fall back to the lowest total (same as the current
    marketplace ranking). Returns None if there are no candidates.
    """
    if not scores:
        return None
    best = max(scores.values())
    if best == 0:
        return min(scores, key=lambda n: (totals.get(n, float("inf")), n))
    top = [n for n, s in scores.items() if s == best]
    return min(top, key=lambda n: (totals.get(n, float("inf")), n))
