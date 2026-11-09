#!/usr/bin/env python3
"""Marketplace: moving prices for moves. Adrian's rule (2026-11-05):
the moves he spams cost MORE. Prices move as variants are evaluated.

Mechanics
---------
- Every move (single or macro, by its original-sequence item name)
  starts at BASE price.
- Each time a move is used in an evaluated variant, its usage count
  rises by 1 and its price rises by STEP. So a move he spams gets
  expensive; a move he rarely touches stays cheap.
- A variant's cost is the AVERAGE price of the moves in its original
  sequence (average, not total, so length alone does not dominate —
  the cost measures the MIX: spammed/expensive moves vs rare/cheap
  ones).
- Total = bounty + avg_cost. Ranking is by LEAST total (Adrian's
  correction, 2026-11-05: the program optimizes for LEAST bounty,
  like design B — more bounty is NOT good). A low total means a
  cheap way to get the job done: low bounty AND cheap moves. A
  single macro is the cheapest shape (one item, and under the graded
  bounty it earns 0.5 per probe it passes, so 3.0 across 6 probes).
  Profit = bounty - avg_cost is kept for reporting only; the ranking
  uses total ASC.

Prices are derived from usage, so they move continuously as variants
are evaluated — no separate update step. One Marketplace per run;
it does not persist across runs.
"""
BASE_PRICE = 1.0
PRICE_STEP = 0.2   # raised 2026-11-05 (was 0.05): Adrian's call, make
                   # the prices rise faster so spamming actually hurts


class Marketplace:
    def __init__(self, base=BASE_PRICE, step=PRICE_STEP):
        self.base = base
        self.step = step
        self.usage = {}   # item name -> total uses in this run

    def record(self, seq):
        """Record one evaluated variant's original-sequence items."""
        for item in seq:
            self.usage[item] = self.usage.get(item, 0) + 1

    def price(self, item):
        return self.base + self.usage.get(item, 0) * self.step

    def avg_cost(self, seq):
        if not seq:
            return 0.0
        return sum(self.price(item) for item in seq) / len(seq)

    def profit(self, bounty, seq):
        return bounty - self.avg_cost(seq)

    def total(self, bounty, seq):
        """Total price: bounty + avg_cost. Least total wins."""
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
