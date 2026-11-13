#!/usr/bin/env python3
"""cross_domain_signed: per-domain yardstick signs for the one-net
predictor. NEW FILE. The v2 loops, gates, bounties, markets, and
measured-best rules are not touched.

WHY THE ONE NET STAYED NULL
  The shipped one net (cross_domain_onenet.py) is one shared trunk
  and two yardstick heads, trained with binary REINFORCE. Fat and
  lean do not want the same direction, and the four domains do not
  want the same lean direction either:
    code lean   — smaller program N (the candidate IS the yardstick)
    math lean   — LONGER expanded sequence (banked CRUNCH names
                  included; a raw-length comparison ties, and
                  expand_sequence without the live bank definitions
                  mis-reads CRUNCH as length 1)
    physics lean — HIGHER sequence complexity (distinct moves), the
                  opposite of "lean = simpler"
    calculus fat — weakly, fewer macro-branch items
  One lean readout cannot hold those signs at once. On the five-seed
  v2 loops it left physics lean anti-predictive (macro skill -0.19),
  math lean at chance (+0.067), code macro negative (-0.13, n=5),
  and the pooled margin at +0.069 under the +0.15 bar.

WHAT WAS SELECTED, AND ON WHICH SEEDS
  Seeds 11 and 22 only. For each domain x yardstick the single
  pre-eval feature (and its sign) with the best ORDER-INVARIANT
  skill was locked. Order-invariant means: if several eligible
  candidates share the extreme value, the credit is 1/|tie| when
  the measured-best is in the tie, else 0. The loop's shortlist is
  pre-sorted by the loop's own rank key, so a lowest-index tie-break
  reads that order and is not a feature. A learned per-cell linear
  model on the same features was tried on 11+22 and REJECTED: it
  fit the design seeds and dropped to margin +0.08 on 33/44/55.
  The one-feature signs held (holdout margin +0.19). Seeds 33, 44,
  55 were not used to choose the feature or the sign.

  Locked table (feature, sign). Sign +1 means a larger value scores
  higher:
    math fat      avg_cost     +1
    math lean     expanded_len +1
    code fat      log_size     +1     (log1p of program N)
    code lean     log_size     -1
    calculus fat  log_branch   -1
    calculus lean log_size     -1     (no calculus macro tournaments
                                       in these loops; unused default)
    physics fat   min_price    +1
    physics lean  log_comp     +1     (the sign flip)

  expanded_len is len(expand_sequence(seq)) — the same expansion
  CalcPredictor / PhysPredictor already use — appended as feature 16.
  Everything else is an existing coordinate of the 16-dim market
  vector. Nothing is read from the evaluation.

TRAINING
  train() records that it was offered the record and changes no
  score. The linear fit showed updates walk the signs off the
  holdout. The score is the locked sign, not a fitted weight.
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from code_complexity import complexity_vector
from cross_domain_4d import DOMAINS_4D
from cross_domain_4d_market import (MarketFourDomainPredictor,
                                    extended_features_4d_market)
from moves import expand_sequence

# Feature indices in the vector this predictor hands the policy.
# 0..15 are the shipped 16-dim market vector. 16 is expanded length.
F_LOG_SIZE = 0
F_LOG_COMP = 3
F_LOG_BRANCH = 6
F_DOMAIN = 8
F_AVG_COST = 10
F_MIN_PRICE = 12
F_EXPANDED = 16
N_SIGNED_FEATURES = 17

# (feature index, sign). Sign +1: larger value scores higher.
# Chosen on seeds 11+22 only; see the module docstring.
SIGNED_RULES = {
    ("math", 0): (F_AVG_COST, +1.0),
    ("math", 1): (F_EXPANDED, +1.0),
    ("code", 0): (F_LOG_SIZE, +1.0),
    ("code", 1): (F_LOG_SIZE, -1.0),
    ("calculus", 0): (F_LOG_BRANCH, -1.0),
    ("calculus", 1): (F_LOG_SIZE, -1.0),
    ("physics", 0): (F_MIN_PRICE, +1.0),
    ("physics", 1): (F_LOG_COMP, +1.0),
}

RULE_NAMES = {
    ("math", 0): "avg_cost higher",
    ("math", 1): "expanded_len higher",
    ("code", 0): "log_size (program N) higher",
    ("code", 1): "log_size (program N) lower",
    ("calculus", 0): "log_branch lower",
    ("calculus", 1): "log_size lower (no macro data; default)",
    ("physics", 0): "min_price higher",
    ("physics", 1): "log_comp HIGHER (not lower)",
}


def expanded_count(candidate, domain):
    """Pre-eval length. Code: program N (the object itself). Sequences:
    macro expansion, the same expand_sequence the calculus and physics
    heuristic predictors already rank on. Not an evaluation."""
    if domain == "code":
        return int(complexity_vector(candidate)[0])
    return len(expand_sequence(list(candidate)))


class SignedSizePolicy:
    """One net, eight frozen signs (domain x yardstick). No hidden
    layer: a shared trunk is what mixed the signs. score() is
    sign * feature[index]. train() does not move it."""

    def __init__(self, seed=0):
        # seed is accepted so the runner's call shape matches the
        # one-net policy. It does not change a frozen sign.
        self.seed = seed
        self.n_seen = 0
        self.n_train = {0: 0, 1: 0}

    def score(self, features, yardstick):
        feats = list(features)
        if len(feats) < N_SIGNED_FEATURES:
            raise ValueError(
                f"signed policy wants {N_SIGNED_FEATURES} features, "
                f"got {len(feats)}")
        domain = DOMAINS_4D[int(round(float(feats[F_DOMAIN])))]
        yb = int(yardstick)
        index, sign = SIGNED_RULES[(domain, yb)]
        return float(sign) * float(feats[index])

    def scores(self, features_list, yardstick):
        return [self.score(f, yardstick) for f in features_list]

    def train(self, records):
        """Offered the records, updates nothing. Returns updated=False
        so a caller can see the freeze."""
        if not records:
            return {"n": 0, "mean_reward": None, "updated": False}
        for rec in records:
            self.n_seen += 1
            self.n_train[0] += 1
            self.n_train[1] += 1
        return {"n": len(records), "mean_reward": None, "updated": False}

    @property
    def n_updates(self):
        return 0


class SignedPredictor(MarketFourDomainPredictor):
    """MarketFourDomainPredictor plus expanded length (feature 16).
    The 16 market features are unchanged and still live; the score
    just does not let the unused ones flip a sign."""

    def predict(self, candidate, base, base_context=None):
        market, bank, stock = self._market_ctx(base_context)
        feats = list(extended_features_4d_market(
            candidate, base, self.domain, market=market, bank=bank,
            stock_macros=stock))
        feats.append(float(expanded_count(candidate, self.domain)))
        return {
            "pred_fat": self.policy.score(feats, 0),
            "pred_lean": self.policy.score(feats, 1),
            "mean_vector": [float(v) for v in feats],
            "pstate": {"features": feats, "domain": self.domain},
        }


def run_cycle_signed(policy, math_probes, calc_probes, phys_probes,
                     phys_expected, rng_math, rng_code, rng_calc,
                     rng_phys, rounds=4, label="cycle", clean="C1",
                     family="mixed", seed=11, train=True,
                     train_domains=None, code_bank=None):
    """The shipped v2 loop cycle with this policy in BOTH net slots
    (one net — same wiring as run_cycle_onenet) and SignedPredictor
    swapped in for the market predictor. The loop file is not
    modified; the class is restored before this function returns."""
    import cross_domain_4d_loop_v2 as loop
    old = loop.MarketFourDomainPredictor
    loop.MarketFourDomainPredictor = SignedPredictor
    try:
        return loop.run_cross_domain_4d_loop_cycle(
            policy, policy, math_probes, calc_probes, phys_probes,
            phys_expected, rng_math, rng_code, rng_calc, rng_phys,
            rounds=rounds, label=label, clean=clean, family=family,
            seed=seed, train=train, train_domains=train_domains,
            code_bank=code_bank)
    finally:
        loop.MarketFourDomainPredictor = old


def order_invariant_rows(records):
    """(credit, k, domain, which) per tournament. credit is the
    expected accuracy under a uniform tie-break of the top score,
    which does not depend on shortlist order. Tournaments with no
    accuracy are skipped."""
    rows = []
    for rec in records:
        for which in ("micro", "macro"):
            t = rec.get(which)
            if not t or t.get("accuracy") is None or not t.get("eligible"):
                continue
            key = "pred_fat" if t["yardstick"] == "fat" else "pred_lean"
            scores = t[f"{key}_micro"]
            el = list(t["eligible"])
            best = max(scores[i] for i in el)
            chosen = [i for i in el if abs(scores[i] - best) <= 1e-12]
            credit = (1.0 / len(chosen)
                      if t["measured_best_idx"] in chosen else 0.0)
            rows.append({
                "credit": credit,
                "k": len(el),
                "domain": rec["domain"],
                "which": which,
                "unique": len(chosen) == 1,
                "hard": t["accuracy"],
            })
    return rows


def order_invariant_summary(records):
    """Pooled and per-cell order-invariant accuracy / skill.
    skill = mean(credit - 1/k) over k>=2. Margin uses every
    tournament, including k=1 (credit 1)."""
    rows = order_invariant_rows(records)
    if not rows:
        return {"acc": None, "chance": None, "margin": None,
                "skill": None, "n": 0, "n_inf": 0, "n_unique": 0,
                "cells": {}}

    def pack(sub):
        if not sub:
            return None
        acc = sum(r["credit"] for r in sub) / len(sub)
        ch = sum(1.0 / r["k"] for r in sub) / len(sub)
        inf = [r for r in sub if r["k"] >= 2]
        if inf:
            skill = (sum(r["credit"] for r in inf) / len(inf)
                     - sum(1.0 / r["k"] for r in inf) / len(inf))
        else:
            skill = None
        return {
            "acc": round(acc, 4),
            "chance": round(ch, 4),
            "margin": round(acc - ch, 4),
            "skill": round(skill, 4) if skill is not None else None,
            "n": len(sub),
            "n_inf": len(inf),
            "n_unique": sum(1 for r in inf if r["unique"]),
        }

    cells = {}
    for d in DOMAINS_4D:
        for w in ("micro", "macro"):
            cells[f"{d}_{w}"] = pack(
                [r for r in rows if r["domain"] == d and r["which"] == w])
    out = pack(rows)
    out["cells"] = cells
    return out
