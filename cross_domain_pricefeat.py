#!/usr/bin/env python3
"""cross_domain_pricefeat: the PRICE/USAGE-FEATURES cross-domain net
test (Adrian's directive, 2026-11-10: "lead the way soldier" — he
delegated the direction to Muse, and the next candidate is the one
Muse named: adding price and usage features so the net can learn
the profit mapping).

WHY (the hypothesis this tests): the normalized-improvement (NI)
test landed null AND worse than rank (pooled overall 0.25, below
chance 0.333; rank was 0.3125). The hypothesis for why NI did
worse: the graded NI reward injects magnitude noise the binary 1/0
reward does not have — math lean NI depends on profit, which
depends on marketplace prices NOT in the features, so the lean head
gets rewarded/penalized on something it cannot predict from its
inputs. That noise flows through the shared hidden layer and may be
dragging the fat head down too (Net_micro fat math->code fell
0.875 -> 0.625, which the binary/rank versions never showed). The
fix: give the net the price/usage features so it CAN learn the
profit mapping (profit = bounty - avg_cost, and avg_cost depends on
marketplace prices).

THE CHANGE: the shared feature vector grows from 10 dims to 16,
with six PRICE/USAGE features appended (indices 10-15):
  10  avg_cost    the candidate's average move price, read from the
                  marketplace (market.avg_cost — a pure read, never
                  records). The direct input to profit.
  11  max_price   the highest move price in the candidate.
  12  min_price   the lowest move price in the candidate.
  13  log_mean_usage  log1p(mean usage count of the candidate's
                  moves) — usage is what drives price (price =
                  base + usage * step), so usage is the cause and
                  price is the effect; the net gets both.
  14  log_max_usage   log1p(highest usage count in the candidate).
  15  n_banked    the number of moves in the candidate that are
                  banked macros — items in the live bank or the
                  STOCK_MACROS pool. This is the specific mechanism
                  behind the math lean direction conflict: a
                  much-used banked macro (e.g. ("MACRO2",)) has the
                  lowest profit, so a small candidate that IS a
                  banked macro loses on lean while a small code
                  candidate wins on lean. The net needs a flag that
                  says "this small candidate is a banked macro".

All six are computable PRE-EVALUATION (from the candidate and the
market's current price table alone, before the candidate is run),
so the net still predicts before measurement, as the tournament
requires. The vector stays the SAME length for math and code.

READS NEVER MOVE THE MARKET: every price/usage read goes through
Marketplace.price() / .avg_cost() / .usage.get() — pure reads. The
market only moves on Scorer.evaluate(..., record=True). The cycle
reads the base's and the candidates' features from the market of
the scorer that will price that tournament's candidates (micro
market for micro, macro market for macro — the two markets are
independent, same plumbing as the NI build's base yardsticks), and
the test suite proves the market state is identical before and
after a feature read.

CODE DOMAIN (no marketplace): code candidates are expression
trees, not move sequences, and there is no code marketplace — so
all six price/usage features are 0.0 for code. The domain bit
(feature 8 = 1.0 for code) is the flag that tells the net these
are zero because it is code, not because the moves are free. This
is a documented limitation, not a bug: the price features can only
help the MATH side learn the profit mapping; the code side
contributes the same 16-dim shape so the shared vector stays
fixed-length. If the code axis still cannot be told apart on lean,
that is the same direction conflict, now with the math side given
the information it was missing.

SCALES: avg_cost / max_price / min_price are raw prices (base 1.0,
step 0.2 — typically 1.0-3.0, comparable to the log-scale base
features). Usages are log1p (usage counts grow into the tens;
log1p keeps them on the same scale as the other log features).
n_banked is a raw small count (0, 1, 2 in practice — bounded by
sequence length).

PREDICTION TARGET: the BINARY win (1/0, the original test), NOT
rank and NOT NI. The point is to test whether the FEATURES fix
the problem, holding the target fixed at the original binary
version. Rank and NI are already known null; the question is
whether price/usage features flip the BINARY combined from null
to real. The policy is the parent CrossDomainPolicy's binary
REINFORCE (reward 1 if the pick is the measured-best else 0,
baseline FIXED at chance 1/3) — only the input dimension changes
(11 -> 17: 16 features + yardstick bit).

REUSE: the shared 10-dim feature vector, the tournament
machinery, and the binary REINFORCE rule are imported from
cross_domain_net.py — not duplicated. The cycle is a copy of
run_cross_domain_normimp_cycle with the price-feat tournament
inputs substituted (the unified/NI modules document the same copy
pattern). The tournament itself is the parent
CrossDomainTournament unchanged (binary accuracy, combined
average, synergy bonus) — only the predictors and the policy
change.
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import math

import numpy as np

from cross_domain_net import (CHANCE_ACC, CrossDomainPolicy,
                              CrossDomainPredictor, CrossDomainTournament,
                              _softmax, code_measured_best,
                              math_measured_best, shared_features)
from moves import MACROS  # noqa: F401  (re-exported for tests / introspection)

# Baselines (same as cross_domain_net.py, cited — do not edit without re-measuring).
BASELINE_MATH_MULTI_NET_ACC = 0.8125
BASELINE_CODE_HEURISTIC_ACC = 1.0

# Numbers the price-feature test has to beat to flip the verdict
# from null to real (pooled overall and zero-shot combined):
#   binary: pooled 0.375 math / 0.25 code / 0.3125 overall;
#           zero-shot 0.375 math / 0.0625 code.
#   rank:   pooled 0.375 / 0.25 / 0.3125;
#           zero-shot 0.3125 / 0.125.
#   NI:     pooled 0.3125 / 0.1875 / 0.25;
#           zero-shot 0.3125 / 0.1875.
BINARY_POOLED_MATH = 0.375
BINARY_POOLED_CODE = 0.25
BINARY_POOLED_OVERALL = 0.3125
BINARY_ZEROSHOT_MATH = 0.375
BINARY_ZEROSHOT_CODE = 0.0625
RANK_POOLED_MATH = 0.375
RANK_POOLED_CODE = 0.25
RANK_POOLED_OVERALL = 0.3125
RANK_ZEROSHOT_MATH = 0.3125
RANK_ZEROSHOT_CODE = 0.125
NI_POOLED_MATH = 0.3125
NI_POOLED_CODE = 0.1875
NI_POOLED_OVERALL = 0.25
NI_ZEROSHOT_MATH = 0.3125
NI_ZEROSHOT_CODE = 0.1875

N_BASE_FEATURES = 10       # the shared 10-dim vector (cross_domain_net)
N_PRICE_FEATURES = 6       # avg_cost, max_price, min_price,
                           # log_mean_usage, log_max_usage, n_banked
N_FEATURES = N_BASE_FEATURES + N_PRICE_FEATURES  # 16
PRICEFEAT_POLICY_INPUT_DIM = N_FEATURES + 1      # + yardstick bit = 17

PRICE_FEATURE_NAMES = (
    "avg_cost", "max_price", "min_price",
    "log_mean_usage", "log_max_usage", "n_banked",
)


# ---------------------------------------------------------------- price/usage features


def price_usage_features(candidate, base, domain, market=None,
                         bank=None, stock_macros=None):
    """The six price/usage features for one candidate, in either
    domain. All are computable from the candidate and the market's
    current price table alone, before evaluation. Pure reads —
    nothing here records into the market (Marketplace.price /
    .avg_cost / .usage are all read-only).

    Math (domain == "math", market is a Marketplace): prices and
    usages come from the market passed in (the scorer's market for
    this tournament). n_banked counts candidate items in the live
    bank (bank.entries keys) or the STOCK_MACROS pool.
    Code (domain == "code", no marketplace): all six are 0.0 — code
    programs are expression trees with no move prices and no usage
    history. The domain bit (feature 8) flags this.
    Math with market=None (constructed tests only — the real cycle
    always passes a market): all six are 0.0, same as code.
    An empty candidate (never happens in the real runs) yields all
    zeros rather than a division by zero."""
    if domain != "math" or market is None:
        return [0.0] * N_PRICE_FEATURES
    seq = tuple(candidate)
    if not seq:
        return [0.0] * N_PRICE_FEATURES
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


def extended_features(candidate, base, domain, market=None,
                      bank=None, stock_macros=None):
    """The 16-dim shared feature vector: the 10 base features from
    cross_domain_net.shared_features plus the 6 price/usage
    features. Same length for math and code."""
    base_feats = shared_features(candidate, base, domain)
    pf = price_usage_features(candidate, base, domain,
                              market=market, bank=bank,
                              stock_macros=stock_macros)
    return list(base_feats) + list(pf)


# ---------------------------------------------------------------- policy


class PriceFeatCrossDomainPolicy(CrossDomainPolicy):
    """CrossDomainPolicy with the input dimension widened for the
    16-dim extended feature vector (17 with the yardstick bit).
    Everything else is inherited unchanged: the same MLP shape
    (hidden 16 tanh, two output heads sharing the hidden layer),
    the same binary REINFORCE rule (reward 1 if the pick is the
    measured-best else 0, baseline FIXED at chance 1/3 — see the
    parent docstring for why the baseline must not be a running
    mean). The only change is W1's first dimension (input_dim
    instead of the parent's hardcoded POLICY_INPUT_DIM = 11)."""

    def __init__(self, seed=0, hidden=16, lr=0.1,
                 input_dim=PRICEFEAT_POLICY_INPUT_DIM):
        rs = np.random.RandomState(seed)
        self.hidden = hidden
        self.lr = lr
        self.W1 = rs.randn(input_dim, hidden) / np.sqrt(input_dim)
        self.b1 = np.zeros(hidden)
        self.W2_fat = rs.randn(hidden) / np.sqrt(hidden)
        self.b2_fat = np.zeros(1)
        self.W2_lean = rs.randn(hidden) / np.sqrt(hidden)
        self.b2_lean = np.zeros(1)
        self.baseline = {0: CHANCE_ACC, 1: CHANCE_ACC}  # FIXED at chance
        self.n_train = {0: 0, 1: 0}
        self.reward_sum = {0: 0.0, 1: 0.0}


# ---------------------------------------------------------------- predictor


class PriceFeatPredictor:
    """Wraps one PriceFeatCrossDomainPolicy for one domain. Interface
    mirrors CrossDomainPredictor (predict / reset / train /
    base_context) so the tournament code is the same shape. The
    predictor carries the market / bank / stock_macros for the
    tournament it is about to run in — the cycle sets them before
    each tournament (micro market for micro, macro market for
    macro; the live bank and the STOCK_MACROS pool for n_banked;
    None for code). predict() returns pred_fat and pred_lean for
    one candidate; the pstate carries the 16-dim extended features
    for training."""

    def __init__(self, policy, domain, market=None, bank=None,
                 stock_macros=None):
        assert domain in ("math", "code"), f"unknown domain {domain!r}"
        self.policy = policy
        self.domain = domain
        self.market = market
        self.bank = bank
        self.stock_macros = stock_macros

    def reset(self):
        pass

    def base_context(self, base):
        return {"domain": self.domain, "market": self.market,
                "bank": self.bank, "stock_macros": self.stock_macros}

    def _market_ctx(self, base_context):
        """Market/bank/stock for this predict call: the tournament's
        base_context (set by the cycle just before the run) wins;
        fall back to the attributes set on the predictor."""
        if base_context is not None:
            market = base_context.get("market", self.market)
            bank = base_context.get("bank", self.bank)
            stock = base_context.get("stock_macros", self.stock_macros)
            return market, bank, stock
        return self.market, self.bank, self.stock_macros

    def predict(self, candidate, base, base_context=None):
        market, bank, stock = self._market_ctx(base_context)
        feats = extended_features(candidate, base, self.domain,
                                  market=market, bank=bank,
                                  stock_macros=stock)
        return {
            "pred_fat": self.policy.score(feats, 0),
            "pred_lean": self.policy.score(feats, 1),
            "mean_vector": [float(v) for v in feats],
            "pstate": {"features": feats, "domain": self.domain},
        }

    def train(self, train_records, round_actual=None):
        return self.policy.train(train_records)


class PriceFeatStubPredictor:
    """Deterministic predictor for tests: returns caller-supplied
    pred_fat / pred_lean per candidate index, with real extended
    features in the pstate. Mirrors CrossDomainStubPredictor."""

    def __init__(self, pred_fat, pred_lean=None, domain="math",
                 market=None, bank=None, stock_macros=None):
        self.pred_fat = list(pred_fat)
        self.pred_lean = list(pred_lean) if pred_lean is not None else list(pred_fat)
        self.domain = domain
        self.market = market
        self.bank = bank
        self.stock_macros = stock_macros
        self._i = 0

    def reset(self):
        self._i = 0

    def base_context(self, base):
        return {"domain": self.domain, "market": self.market,
                "bank": self.bank, "stock_macros": self.stock_macros}

    def predict(self, candidate, base, base_context=None):
        idx = getattr(self, "_i", 0)
        self._i = idx + 1
        market, bank, stock = self._market_ctx(base_context)
        feats = extended_features(candidate, base, self.domain,
                                  market=market, bank=bank,
                                  stock_macros=stock)
        return {
            "pred_fat": float(self.pred_fat[idx]),
            "pred_lean": float(self.pred_lean[idx]),
            "mean_vector": [float(v) for v in feats],
            "pstate": {"features": feats, "domain": self.domain},
        }

    def _market_ctx(self, base_context):
        if base_context is not None:
            return (base_context.get("market", self.market),
                    base_context.get("bank", self.bank),
                    base_context.get("stock_macros", self.stock_macros))
        return self.market, self.bank, self.stock_macros

    def train(self, train_records, round_actual=None):
        return {}


# ---------------------------------------------------------------- cycle
# A copy of run_cross_domain_normimp_cycle with the price-feat
# predictors/policy substituted and the market/bank wiring added.
# The tournament is the PARENT CrossDomainTournament (binary win
# target — the point is to test whether the FEATURES flip the
# binary combined, holding the target fixed). Everything else —
# candidate generation, scorers, stall guards, training calls,
# record shape — is identical, so the price-feat run is directly
# comparable to the binary, rank, and NI runs.


def run_cross_domain_pricefeat_cycle(policy_micro, policy_macro, probes,
                                     rng_math, rng_code, rounds=4,
                                     label="cycle", clean="C1",
                                     family="mixed", seed=11, train=True,
                                     train_domains=None, bank=None):
    """Interleaved fat-then-lean cycle with the SAME two
    price-feat-trained nets across domains. Identical to
    run_cross_domain_cycle except the predictors are
    PriceFeatPredictor (16-dim extended features, market/bank wired
    per tournament) and the policies are
    PriceFeatCrossDomainPolicy (binary REINFORCE, 17-dim input).
    Returns per-round, per-domain records in the same shape as the
    original, plus 'fat_price_features' / 'lean_price_features'
    (the 6-dim price/usage vectors of the fat and lean champions,
    read post-round from their own markets as diagnostics — proof
    the features were live in the real run)."""
    from abc_tournament import (STOCK_MACROS, macro_candidates,
                                micro_candidates_guarded)
    from abc_tournament_two_scorer import MacroScorer, Scorer
    from code_abc_tournament import (code_macro_candidates,
                                     code_micro_candidates_guarded,
                                     evaluate_code_candidate)
    from code_bloat import generate_challenge
    from macro_bank import MacroBank
    from marketplace import Marketplace
    from mutation import DONOR_D0, SEED_M0

    micro_scorer = Scorer(probes=probes, yardstick="fat", label="micro",
                          market=Marketplace())
    macro_scorer = MacroScorer(probes=probes, label="macro")
    math_bank = MacroBank(cap=8)

    def math_evaluate(cand, base, yardstick, label=""):
        scorer = micro_scorer if yardstick == "fat" else macro_scorer
        return scorer.evaluate(cand, label=label)

    math_pred_micro = PriceFeatPredictor(policy_micro, "math")
    math_pred_macro = PriceFeatPredictor(policy_macro, "math")
    math_tourney = CrossDomainTournament(
        math_pred_micro, math_pred_macro, math_evaluate,
        math_measured_best, "math")

    if train_domains is None:
        train_domains = {"math", "code"}
    code_pred_micro = PriceFeatPredictor(policy_micro, "code")
    code_pred_macro = PriceFeatPredictor(policy_macro, "code")

    def code_evaluate(cand, base, yardstick, label=""):
        return evaluate_code_candidate(cand, base, label=label)

    code_tourney = CrossDomainTournament(
        code_pred_micro, code_pred_macro, code_evaluate,
        code_measured_best, "code")

    def wire_math(scorer):
        """Point both math predictors at one market/bank/stock for
        the tournament about to run: the market of the scorer that
        will price this tournament's candidates (micro market for
        micro, macro market for macro), the live bank, and the
        STOCK_MACROS pool. The tournament's base_context carries
        these to both predictors' predict calls."""
        for pred in (math_pred_micro, math_pred_macro):
            pred.market = scorer.market
            pred.bank = math_bank
            pred.stock_macros = STOCK_MACROS

    def wire_code():
        """Code has no marketplace: all six price/usage features
        are 0.0 (the domain bit flags it)."""
        for pred in (code_pred_micro, code_pred_macro):
            pred.market = None
            pred.bank = None
            pred.stock_macros = None

    math_base = tuple(SEED_M0)
    code_base, _ = generate_challenge(clean, family, seed)
    records = []
    for rno in range(1, rounds + 1):
        # ---- MATH round ----
        micros, micro_gen = micro_candidates_guarded(
            math_base, DONOR_D0, rng_math, k=3, probes=probes)
        if len(micros) < 3:
            raise RuntimeError(f"math round {rno}: only {len(micros)} micro candidates")
        wire_math(micro_scorer)
        m_micro = math_tourney.run(math_base, micros, "fat",
                                   label=f"{label}-s{seed}-r{rno}-math-micro")
        m_micro["generation"] = micro_gen
        fat_champ = m_micro["winner"] if m_micro["winner"] is not None else math_base
        fat_eval = micro_scorer.evaluate(fat_champ,
                                         label=f"{label}-s{seed}-r{rno}-math-fat",
                                         record=False)
        macros = macro_candidates(fat_champ, k=3, bank=math_bank,
                                  stock_macros=STOCK_MACROS)
        if len(macros) == 3:
            wire_math(macro_scorer)
            m_macro = math_tourney.run(fat_champ, macros, "lean",
                                       label=f"{label}-s{seed}-r{rno}-math-macro")
            lean_champ = m_macro["winner"] if m_macro["winner"] is not None else fat_champ
        else:
            m_macro = None
            lean_champ = fat_champ
        lean_eval = macro_scorer.evaluate(lean_champ,
                                          label=f"{label}-s{seed}-r{rno}-math-lean",
                                          record=False)
        lean_profit = None
        lean_avg_cost = None
        if m_macro is not None and m_macro["winner_idx"] is not None:
            lean_profit = m_macro["evals"][m_macro["winner_idx"]].get("profit")
            lean_avg_cost = m_macro["evals"][m_macro["winner_idx"]].get("avg_cost")
        if train and "math" in train_domains:
            if m_micro["train_record"] is not None:
                policy_micro.train([m_micro["train_record"]])
            if m_macro is not None and m_macro["train_record"] is not None:
                policy_macro.train([m_macro["train_record"]])
        # Post-round diagnostics: the champions' price/usage
        # features, read from their own markets (record=False reads
        # only — these are reporting quantities, not training
        # inputs, and the market state has moved since prediction
        # time, so they are labelled diagnostics, not the features
        # the net saw).
        fat_pf = price_usage_features(
            fat_champ, math_base, "math", market=micro_scorer.market,
            bank=math_bank, stock_macros=STOCK_MACROS)
        lean_pf = price_usage_features(
            lean_champ, fat_champ, "math", market=macro_scorer.market,
            bank=math_bank, stock_macros=STOCK_MACROS)
        records.append({
            "round": rno, "domain": "math", "seed": seed,
            "base_in": math_base,
            "micro": m_micro, "fat_champ": fat_champ, "fat_eval": fat_eval,
            "macro": m_macro, "lean_champ": lean_champ, "lean_eval": lean_eval,
            "lean_profit": lean_profit, "lean_avg_cost": lean_avg_cost,
            "fat_price_features": fat_pf, "lean_price_features": lean_pf,
        })
        math_base = lean_champ
        # ---- CODE round ----
        c_micros, c_micro_gen = code_micro_candidates_guarded(
            code_base, rng_code, k=3)
        if len(c_micros) < 3:
            raise RuntimeError(f"code round {rno}: only {len(c_micros)} micro candidates")
        wire_code()
        c_micro = code_tourney.run(code_base, c_micros, "fat",
                                   label=f"{label}-s{seed}-r{rno}-code-micro")
        c_micro["generation"] = c_micro_gen
        c_fat_champ = c_micro["winner"] if c_micro["winner"] is not None else code_base
        c_fat_eval = evaluate_code_candidate(c_fat_champ, code_base,
                                             label=f"{label}-s{seed}-r{rno}-code-fat")
        c_macros = code_macro_candidates(c_fat_champ, k=3, bank=bank)
        c_macro = code_tourney.run(c_fat_champ, c_macros, "lean",
                                   label=f"{label}-s{seed}-r{rno}-code-macro")
        c_lean_champ = c_macro["winner"] if c_macro["winner"] is not None else c_fat_champ
        c_lean_eval = evaluate_code_candidate(c_lean_champ, c_fat_champ,
                                              label=f"{label}-s{seed}-r{rno}-code-lean")
        if train and "code" in train_domains:
            if c_micro["train_record"] is not None:
                policy_micro.train([c_micro["train_record"]])
            if c_macro["train_record"] is not None:
                policy_macro.train([c_macro["train_record"]])
        records.append({
            "round": rno, "domain": "code", "seed": seed,
            "base_in": code_base,
            "micro": c_micro, "fat_champ": c_fat_champ, "fat_eval": c_fat_eval,
            "macro": c_macro, "lean_champ": c_lean_champ, "lean_eval": c_lean_eval,
            "lean_profit": None, "lean_avg_cost": None,
            "fat_price_features": [0.0] * N_PRICE_FEATURES,
            "lean_price_features": [0.0] * N_PRICE_FEATURES,
        })
        code_base = c_lean_champ
    return records
