#!/usr/bin/env python3
"""calc_marketplace: the CALCULUS marketplace (Adrian's go, 2026-11-11:
each engine gets its own marketplace; only math had one).

This mirrors marketplace.py (math) exactly, by subclassing it rather
than re-implementing it, so the mechanics cannot drift:

  - Every move starts at BASE_PRICE 1.0; each use adds PRICE_STEP 0.2.
  - A variant's cost is the AVERAGE price of the moves in its original
    sequence (average, not total, so length alone does not dominate).
  - profit = bounty - avg_cost. Ranking (in calc_abc_marketplace.py)
    is by HIGHEST profit; ties -> smaller size, then fewer moves.
  - total = bounty + avg_cost is kept for reporting only, as in math.

The "moves" are the calculus moves. The calculus-native set is the
DERIV_* singles (DERIV_EXPAND, DERIV_MERGE, DERIV_LIFT, reused from
calc_abc_tournament.py via import — not redefined here) plus the
calculus macros MACRO13 (DERIV_MERGE, DERIV_EXPAND) and MACRO14
(DERIV_LIFT, DERIV_MERGE, DERIV_EXPAND), the two macros whose
expansions are DERIV-only. In practice calculus sequences also carry
shared algebra moves/macros (CHAMP22, the cycle's starting base, uses
MACRO2/3/6/9/10/11, EXPAND_POW, SPLIT_COEFF, COLLECT), and the
market prices ANY item by name — Marketplace.price() works for any
item, starting at 1.0 — so no calculus sequence can carry an
unpriced move. CALC_MOVES names the calculus-native set; it is not
a restriction on what can be priced.

The bounty is the calculus bounty (calc_abc_tournament.calc_bounty):
1.0 for passing the strict calculus gate, +0.5 for improving on the
base (Pareto-dominating it for lean, strictly more nodes for micro).
Max 1.5.

PRICE FEATURES — the six price/usage features (avg_cost, max_price,
min_price, log_mean_usage, log_max_usage, n_banked) are now live for
calculus too, via calc_price_features(). They are PURE READS
(market.price / .avg_cost / .usage only): reading them never records
into the market and never moves a price. Only tournament evaluation
moves the market — see calc_abc_marketplace.py for which evaluation
does (lean) and which does not (micro). One CalcMarketplace per
cycle; it does not persist across runs.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from marketplace import BASE_PRICE, PRICE_STEP, Marketplace
from calc_abc_tournament import DERIV_MOVES

# Calculus-native moves: the DERIV_* singles plus the two DERIV-only
# macros (expansions from moves.MACROS, via calc_abc_tournament's
# DERIV_MOVES — the macro names themselves are the market items, as
# in math where a banked macro is priced by its own name).
CALC_MACROS = ("MACRO13", "MACRO14")
CALC_MOVES = DERIV_MOVES + CALC_MACROS

PRICE_FEATURE_NAMES = (
    "avg_cost", "max_price", "min_price",
    "log_mean_usage", "log_max_usage", "n_banked",
)
N_PRICE_FEATURES = 6


class CalcMarketplace(Marketplace):
    """A Marketplace for calculus moves. Identical mechanics to the
    math Marketplace (same base price, same step, same profit/total
    formulas — all inherited, not re-implemented); only the
    vocabulary it documents differs (CALC_MOVES)."""

    def __init__(self, base=BASE_PRICE, step=PRICE_STEP):
        super().__init__(base=base, step=step)


def calc_price_features(seq, market, bank=None):
    """The six price/usage features for one calculus candidate, in
    the same order as math's price_usage_features
    (cross_domain_pricefeat.py). PURE READS — market.price /
    .avg_cost / .usage.get() only; nothing here calls market.record,
    so calling this never moves a price. n_banked counts candidate
    items in the live bank (bank.entries keys). An empty candidate
    yields all zeros rather than a division by zero."""
    seq = tuple(seq)
    if market is None or not seq:
        return [0.0] * N_PRICE_FEATURES
    prices = [market.price(item) for item in seq]
    usages = [market.usage.get(item, 0) for item in seq]
    banked_names = set()
    if bank is not None:
        banked_names |= set(getattr(bank, "entries", {}).keys())
    n_banked = sum(1 for item in seq if item in banked_names)
    return [
        market.avg_cost(seq),
        max(prices),
        min(prices),
        math.log1p(sum(usages) / len(usages)),
        math.log1p(max(usages)),
        float(n_banked),
    ]
