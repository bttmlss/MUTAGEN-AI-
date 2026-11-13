#!/usr/bin/env python3
"""code_marketplace: a Marketplace for CODE moves, mirroring
marketplace.py (math) exactly.

Mechanics — identical to the math Marketplace, only the vocabulary
and the bounty change:
- Every code move starts at BASE price 1.0; each use adds PRICE_STEP
  0.2 (same constants as marketplace.py, imported and asserted
  equal in test_code_marketplace.py).
- A variant's cost is the AVERAGE price of the moves in its move
  sequence (average, not total, so length alone does not dominate).
- profit = bounty - avg_cost. Ranking is by HIGHEST profit (the
  2026-11-07 profit flip, Adrian's go); ties -> smaller size
  (node count N), then fewer moves (see lean_rank_key in
  code_abc_marketplace.py).
- total = bounty + avg_cost is kept for reporting parity with math;
  the ranking uses profit, not total.

The "moves" are the code move vocabulary, reused via import from
code_simplify_moves.py — NOT redefined here:
  CODE_MOVE_NAMES = ALL_MOVE_NAMES (8 distinct names):
    the 4 new Coding D moves (REMOVE_UNUSED, DEDUP_LET,
    CONSTANT_FOLD, IDENTITY_REDUCE) + the 4 Engine G moves
    (INLINE_LET, EXTRACT_CSE, BRANCH_HOIST, BRANCH_FOLD).
  BRANCH_FOLD appears in both lists in the brief (it is the 5th
  Coding D move AND a G move — the same rewrite); it is counted
  once. EXTRACT_CSE is priced like any other move even though it
  is the expander, not a simplifier: it can produce a lean
  candidate (see the seed-22 round-1 macro batch) and its price
  is therefore real.
  BANKABLE_MOVE_NAMES = the 5 moves the SimplifyBank can bank
  (the 4 new moves + BRANCH_FOLD); the G moves INLINE_LET,
  EXTRACT_CSE, BRANCH_HOIST are not bank entries.

The bounty is the code bounty (code_abc_tournament.code_bounty):
1.0 for passing the gate, +0.5 for improving on the base (max 1.5).
Code has one "probe" (the base program), so the scale is 1.5, not
the math 4.0/7.0. Consequence, stated plainly: a real
simplification's profit is at most 1.5 - 1.2 = 0.3 on first use
(record-then-price, see below) and falls as the move is reused,
while the no-simplification pad (the fat program itself, empty move
sequence) costs 0.0 and earns profit = bounty = 1.0 — so whenever
the pad is among the lean candidates it wins on profit. That is
the faithful mirror of the math rule on the code bounty scale, not
a special case: the pad is only present when fewer than 3
simplification results pass the gate.

RECORD-THEN-PRICE (mirrors run_marketplace.evaluate_mp): a
candidate's move is recorded FIRST (usage +1, price +0.2) and its
avg_cost / profit are computed from the post-record prices — the
candidate pays for its own use. The market therefore moves during
tournament evaluation, in candidate order.

READS NEVER MOVE THE MARKET: price(), avg_cost(), profit(),
total(), price_usage_features() and features_for_candidate() are
pure reads. Only record() moves the market. test_code_marketplace.py
proves the market state is identical before and after a feature
read, and that tournament evaluation DOES move it.

PRICE FEATURES (the six features from cross_domain_pricefeat.py,
now live for code instead of 0.0): avg_cost, max_price, min_price,
log_mean_usage, log_max_usage, n_banked — computed from a move
sequence and the market's current price table alone, before
evaluation. n_banked counts moves in the live SimplifyBank
(banked_names) or an explicit banked-names set. An empty sequence
yields all zeros, never a division by zero.

One CodeMarketplace per run; it does not persist across runs.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from code_simplify_moves import ALL_MOVE_NAMES

# Same constants as marketplace.py (math). Do not change one without
# the other; test_code_marketplace.py asserts equality.
BASE_PRICE = 1.0
PRICE_STEP = 0.2

# The code move vocabulary, reused via import (do not redefine).
CODE_MOVE_NAMES = tuple(ALL_MOVE_NAMES)

# The moves the SimplifyBank can bank (code_simplify_bank.MOVE_RULES).
BANKABLE_MOVE_NAMES = ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                       "IDENTITY_REDUCE", "BRANCH_FOLD")

# The six price/usage feature names (cross_domain_pricefeat.py order).
PRICE_FEATURE_NAMES = ("avg_cost", "max_price", "min_price",
                       "log_mean_usage", "log_max_usage", "n_banked")
N_PRICE_FEATURES = len(PRICE_FEATURE_NAMES)


class CodeMarketplace:
    """Moving prices for code moves. Same API as marketplace.Marketplace."""

    def __init__(self, base=BASE_PRICE, step=PRICE_STEP):
        self.base = base
        self.step = step
        self.usage = {}   # move name -> total uses in this run

    def record(self, seq):
        """Record one evaluated variant's move sequence. This is the
        ONLY method that moves the market."""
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
        """Total price: bounty + avg_cost. Reporting only; the code
        lean ranking uses profit (highest wins), not total."""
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


# Alias: the math module calls its class Marketplace; code that
# imports this module generically can use either name.
Marketplace = CodeMarketplace


def move_sequence_for(parent, cand):
    """The move sequence that produced candidate program `cand` from
    `parent`: [move] for a single-move simplification, [] for the
    unchanged pad (candidate == parent — no move applied, cost 0.0).
    Reuses code_abc_tournament._move_that_produced (matched by
    render); imported lazily so this module stays importable
    standalone. Returns None only if no move produces the candidate
    AND it differs from the parent (should not happen for macro
    candidates); callers treat None as [] (unattributed)."""
    from code_abc_tournament import _move_that_produced
    move = _move_that_produced(parent, cand)
    if move is None:
        return []
    return [move]


def _banked_names(bank=None, banked_names=None):
    """The set of banked move names, from a SimplifyBank (its
    banked_names()), a bank snapshot dict ({name: {"banked": bool}}),
    an explicit iterable, or any combination. Empty set if none."""
    out = set()
    if bank is not None:
        if hasattr(bank, "banked_names"):
            out |= set(bank.banked_names())
        elif isinstance(bank, dict):
            out |= {k for k, v in bank.items()
                    if isinstance(v, dict) and v.get("banked")}
    if banked_names is not None:
        out |= set(banked_names)
    return out


def price_usage_features(seq, market, bank=None, banked_names=None):
    """The six price/usage features for one candidate's move sequence.
    Pure reads — nothing here records into the market (Marketplace
    .price / .avg_cost / .usage are all read-only). An empty sequence
    yields all zeros. Mirrors cross_domain_pricefeat.
    price_usage_features for the math domain, with the code bank
    (SimplifyBank) in place of the math bank / STOCK_MACROS pool."""
    seq = tuple(seq)
    if not seq or market is None:
        return [0.0] * N_PRICE_FEATURES
    prices = [market.price(item) for item in seq]
    usages = [market.usage.get(item, 0) for item in seq]
    banked = _banked_names(bank=bank, banked_names=banked_names)
    n_banked = sum(1 for item in seq if item in banked)
    return [
        market.avg_cost(seq),
        max(prices),
        min(prices),
        math.log1p(sum(usages) / len(usages)),
        math.log1p(max(usages)),
        float(n_banked),
    ]


def features_for_candidate(parent, cand, market, bank=None,
                           banked_names=None):
    """The six price/usage features for one candidate program: its
    producing move (move_sequence_for) priced from the market's
    current table. Pure read — never moves the market."""
    return price_usage_features(
        move_sequence_for(parent, cand), market,
        bank=bank, banked_names=banked_names)
