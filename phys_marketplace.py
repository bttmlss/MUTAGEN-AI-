#!/usr/bin/env python3
"""phys_marketplace: a Marketplace for physics moves.

This mirrors marketplace.py (math) exactly, method for method:
same profit formula, same PRICE_STEP 0.2, same starting price 1.0.
It is a SEPARATE market, not a shared one: physics prices move only
when physics candidates are evaluated, and math prices never enter
here (Adrian's go, 2026-11-11: each engine gets its own
marketplace; only math had one).

Mechanics (identical to math)
-----------------------------
- Every physics move starts at BASE price (1.0). The moves are the
  physics vocabulary, reused via import from phys_abc_tournament
  (VOCAB: the PEMDAS singles + DERIV_EXPAND / DERIV_MERGE /
  DERIV_LIFT + MACRO1..14) — NOT redefined here. Any item name can
  be priced; the market does not validate membership, same as math.
- Each time a move is used in an evaluated variant, its usage count
  rises by 1 and its price rises by STEP (0.2). A move that is
  spammed gets expensive; a rarely touched move stays cheap.
- A variant's cost is the AVERAGE price of the moves in its
  original sequence (average, not total, so length alone does not
  dominate — the cost measures the MIX).
- Profit = bounty - avg_cost. The bounty is the PHYSICS tournament
  bounty (phys_abc_tournament.phys_bounty: 1.0 for passing the
  strict all-7 gate, +0.5 for improving on the base, max 1.5) —
  NOT the per-probe physics bounty (0..7, reported separately as
  phys_bounty in evaluations). This matches math, where the market
  prices the tournament bounty (total_bounty_6), not a per-probe
  sum. Ranking is by HIGHEST profit (the 2026-11-07 profit flip);
  total = bounty + avg_cost is kept for reporting parity with math.
- Prices are derived from usage, so they move continuously as
  variants are evaluated — no separate update step. One
  PhysMarketplace per cycle; it does not persist across runs.

Record vs read (which moves the market)
---------------------------------------
- market.record(seq) MOVES the market: every item's usage +1.
  Tournament evaluation calls record (see phys_abc_marketplace.py:
  the lean tournament records each macro candidate, in order, then
  prices it — the Engine A record-then-price pattern). The micro
  (fat) tournament never records.
- market.price / .avg_cost / .usage and phys_price_features() are
  pure READS: they never call record and never move the market.
  Price/usage features are the record=False path — the same
  distinction as cross_domain_pricefeat.py, where feature reads use
  Marketplace.price/.avg_cost/.usage and evaluation uses
  record=False only for re-evaluations that must not be charged.
  In the physics cycle, the fat/lean champion re-evaluations are
  reads (they do not record); only the 3 macro candidates in each
  lean tournament are recorded.
"""
import math

from phys_abc_tournament import VOCAB as PHYS_VOCAB
from phys_abc_tournament import phys_bounty  # noqa: F401  (re-exported:
# the bounty this market prices; see module docstring)

BASE_PRICE = 1.0
PRICE_STEP = 0.2   # same as math (raised 2026-11-05, was 0.05)


class PhysMarketplace:
    def __init__(self, base=BASE_PRICE, step=PRICE_STEP):
        self.base = base
        self.step = step
        self.usage = {}   # item name -> total uses in this run

    def record(self, seq):
        """Record one evaluated variant's original-sequence items.
        This MOVES the market (usage +1 per item)."""
        for item in seq:
            self.usage[item] = self.usage.get(item, 0) + 1

    def price(self, item):
        """Pure read: current price of one item (never moves market)."""
        return self.base + self.usage.get(item, 0) * self.step

    def avg_cost(self, seq):
        """Pure read: average price of the sequence's items."""
        if not seq:
            return 0.0
        return sum(self.price(item) for item in seq) / len(seq)

    def profit(self, bounty, seq):
        """Profit = bounty - avg_cost. Highest profit wins."""
        return bounty - self.avg_cost(seq)

    def total(self, bounty, seq):
        """Total price: bounty + avg_cost. Reporting only; the
        ranking uses profit (highest wins), not total."""
        return bounty + self.avg_cost(seq)

    def snapshot(self):
        """Price table, most expensive first."""
        return {item: round(self.price(item), 2)
                for item in sorted(self.usage, key=lambda i: -self.price(i))}

    def most_expensive(self, n=5):
        return [(item, round(self.price(item), 2))
                for item in sorted(self.usage, key=lambda i: -self.price(i))[:n]]

    def cheapest(self, n=5):
        return [(item, round(self.price(item), 2))
                for item in sorted(self.usage, key=lambda i: self.price(i))[:n]]


# ------------------------------------------------------------------ price features


PRICE_FEATURE_NAMES = (
    "avg_cost", "max_price", "min_price",
    "log_mean_usage", "log_max_usage", "n_banked",
)


def phys_price_features(candidate, market, bank=None, stock_macros=None):
    """The six price/usage features for one physics candidate, in
    the same order as math's price_usage_features
    (cross_domain_pricefeat.py). Pure READS — nothing here records
    into the market (PhysMarketplace.price / .avg_cost / .usage are
    all read-only), so calling this never moves the market. This is
    the record=False path: use it for diagnostics and feature reads;
    tournament evaluation is the path that DOES record.

    n_banked counts candidate items in the live bank (bank.entries
    keys) or an optional stock-macro pool. An empty candidate yields
    all zeros rather than a division by zero."""
    seq = tuple(candidate)
    if not seq:
        return [0.0] * len(PRICE_FEATURE_NAMES)
    prices = [market.price(item) for item in seq]
    usages = [market.usage.get(item, 0) for item in seq]
    banked_names = set()
    if bank is not None:
        banked_names |= set(getattr(bank, "entries", {}).keys())
    if stock_macros is not None:
        banked_names |= set(stock_macros)
    n_banked = sum(1 for item in seq if item in banked_names)
    return [
        market.avg_cost(seq),
        max(prices),
        min(prices),
        math.log1p(sum(usages) / len(usages)),
        math.log1p(max(usages)),
        float(n_banked),
    ]
