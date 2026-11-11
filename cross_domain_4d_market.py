#!/usr/bin/env python3
"""cross_domain_4d_market: the FOUR-DOMAIN cross-domain net with LIVE
marketplaces on ALL FOUR domains (Adrian's go, 2026-11-11, part 4:
each engine should have its own marketplace; parts 1-3 built the
code, calculus and physics marketplaces — this part plugs them into
the 4-domain run).

WHAT CHANGES vs cross_domain_4d.py (the no-marketplace baseline):
exactly one thing — the price/usage features (indices 10-15) are
now read from each domain's OWN marketplace instead of 0.0 for
code/calculus/physics:

  math:     the math Marketplace (as before, via pricefeat).
  code:     CodeMarketplace, via features_for_candidate() — the
            candidate program's producing move, priced live.
  calculus: CalcMarketplace, via calc_price_features() — the
            candidate sequence itself, priced live.
  physics:  PhysMarketplace, via phys_price_features() — the
            candidate sequence itself, priced live.

The feature vector stays 16-dim (10 base + 6 price/usage); the
domain code (feature 8) still flags the domain (math 0.0, code 1.0,
calculus 2.0, physics 3.0). The nets, the binary REINFORCE rule,
the candidate generation, the gates, and the measured-best rules
are all UNCHANGED — this is the same clean comparison the
pricefeat test made (features change, target fixed), so any move
in the numbers is attributable to the live features, not to a
different target or different candidates.

WHAT MOVES EACH MARKET (and what does not) — the record rule,
mirroring parts 1-3 exactly:
  - MOVES IT: lean (macro) tournament evaluation. Each of the 3
    lean candidates is recorded once, in candidate order, before
    its avg_cost/profit are read (record-then-price, Engine A
    pattern). This is the ONLY evaluation that moves the market,
    in every domain including math (math's Scorer.evaluate records
    on every call, micro and macro into their own markets — math
    is unchanged from the 4d cycle).
  - DOES NOT MOVE IT: micro (fat) tournament evaluation (code /
    calculus / physics micro never records, as in parts 1-3);
    the fat/lean champion re-evaluations (read-only, the
    record=False analogue); and price/usage feature reads
    (market_price_features / extended_features_4d_market / the
    predictor's predict — pure reads, proved by the test suite).
  One live market per domain per cycle call (per seed), fresh each
  call, never persisted across runs.

MEASURED-BEST IS UNCHANGED: lean is still Pareto/lowest-N (code),
Pareto/lowest-N (calculus) and Pareto/lowest-(N,L,D) (physics),
NOT profit-best. The per-domain marketplace ABC runs (parts 1-3)
re-ranked lean by profit and showed profit never changed a winner
(calculus, physics) or agreed with Pareto (code, mean acc 0.875
vs Pareto 1.0); re-ranking here would score accuracy against a
different target and make the comparison against the 4d
no-marketplace numbers meaningless. Profit IS computed for every
lean candidate (record-then-price) and reported as lean_profit /
lean_avg_cost in the records, so the profit signal is visible
even though it does not decide the measured-best.

n_banked CAVEAT: the 4d cycle does no banking (no minting for
calculus/physics, no SimplifyBank recording for code), and this
cycle keeps that — adding minting would change candidate
generation (banked macros enter the calc batch and the phys macro
list), confounding the features-only comparison. So n_banked is
0.0 for code/calculus/physics (their banks stay empty, as in the
baseline) and live only for math (STOCK_MACROS). The five
price/usage features (avg_cost, max_price, min_price,
log_mean_usage, log_max_usage) are the live ones for
code/calculus/physics.

CODE FAT CAVEAT: code micro candidates are bloats, not code
marketplace moves — move_sequence_for returns [] for them, so a
code fat champion's price features are all 0.0 by construction
(same limitation the code marketplace module documents: fat
evaluation never moves the market). Code LEAN champions are
single-move simplifications, so their features are live. The
acceptance check is therefore: lean features non-zero for
code/calculus/physics, fat features non-zero for calculus/
physics (sequences price at base 1.0 even before any usage).

CALCULUS / PHYSICS PROFIT CAVEAT (carried from parts 1-3): the
lean profits are negative throughout (bounty caps at 1.5 while
avg_cost climbs past 3 on calculus and past 1.5 on physics as
moves are reused), and profit never changed a tournament winner
in their own runs. If the live features still do not move the
cross-domain numbers, that is the finding, stated plainly.

REUSE: everything is imported, not duplicated — the shared
features, policy, measured-best rules and domain codes from
cross_domain_4d.py; the tournament and math/code measured-best
from cross_domain_net.py; the pricefeat policy/constants from
cross_domain_pricefeat.py; the three marketplaces and their
feature functions from code/calc/phys_marketplace.py. The cycle
is a copy of run_cross_domain_4d_cycle with the market wiring
substituted (the same copy pattern cross_domain_pricefeat.py
documents for its cycle). cross_domain_4d.py is NOT modified.
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import math

from cross_domain_4d import (DOMAINS_4D, DOMAIN_CODE, FourDomainPolicy,
                             calc_measured_best, phys_measured_best,
                             shared_features_4d)
from cross_domain_net import (CrossDomainTournament, code_measured_best,
                              math_measured_best)
from cross_domain_pricefeat import (N_FEATURES, N_PRICE_FEATURES,
                                    PRICEFEAT_POLICY_INPUT_DIM,
                                    PriceFeatCrossDomainPolicy,
                                    price_usage_features)
from code_marketplace import (CodeMarketplace, features_for_candidate,
                              move_sequence_for)
from calc_marketplace import CalcMarketplace, calc_price_features
from phys_marketplace import PhysMarketplace, phys_price_features

# The policy is the pricefeat policy unchanged (17-dim input: 16
# features + yardstick bit). Aliased so the runner reads in
# four-domain-market terms.
MarketFourDomainPolicy = PriceFeatCrossDomainPolicy
MARKET_POLICY_INPUT_DIM = PRICEFEAT_POLICY_INPUT_DIM


# ---------------------------------------------------------------- live price features (4 domains)


def market_price_features(candidate, base, domain, market=None,
                          bank=None, stock_macros=None):
    """The six price/usage features for one candidate, read LIVE
    from the candidate's OWN domain marketplace. Pure reads —
    nothing here records into any market (every feature function
    below uses .price / .avg_cost / .usage only).

    math:     pricefeat price_usage_features (the scorer's market).
    code:     features_for_candidate — the producing move of the
              candidate program from its parent, priced from the
              CodeMarketplace. A bloat (no attributable move) or a
              missing market yields all zeros.
    calculus: calc_price_features — the candidate sequence itself,
              priced from the CalcMarketplace.
    physics:  phys_price_features — the candidate sequence itself,
              priced from the PhysMarketplace.
    An empty candidate yields all zeros rather than a division by
    zero. A market of None yields all zeros (constructed tests
    only — the real cycle always passes a live market)."""
    assert domain in DOMAINS_4D, f"unknown domain {domain!r}"
    if market is None:
        return [0.0] * N_PRICE_FEATURES
    if domain == "math":
        return price_usage_features(candidate, base, "math",
                                    market=market, bank=bank,
                                    stock_macros=stock_macros)
    if domain == "code":
        return features_for_candidate(base, candidate, market,
                                      bank=bank)
    if domain == "calculus":
        return calc_price_features(candidate, market, bank=bank)
    # physics (phys_price_features has no market-None guard; the
    # None case is handled above, so market is live here).
    return phys_price_features(candidate, market, bank=bank,
                               stock_macros=stock_macros)


def extended_features_4d_market(candidate, base, domain, market=None,
                                bank=None, stock_macros=None):
    """The 16-dim shared feature vector: the 10 base features from
    cross_domain_4d.shared_features_4d plus the 6 LIVE price/usage
    features from the domain's own marketplace. Same length for all
    four domains."""
    base_feats = shared_features_4d(candidate, base, domain)
    pf = market_price_features(candidate, base, domain,
                               market=market, bank=bank,
                               stock_macros=stock_macros)
    return list(base_feats) + list(pf)


# ---------------------------------------------------------------- predictor


class MarketFourDomainPredictor:
    """Wraps one MarketFourDomainPolicy for one domain. Interface
    mirrors FourDomainPredictor (predict / reset / train /
    base_context) so the CrossDomainTournament code is the same
    shape. The predictor carries the market / bank / stock_macros
    for the tournament it is about to run in — the cycle sets them
    before each tournament (the domain's live market; the live bank
    for n_banked; STOCK_MACROS for math only). predict() returns
    pred_fat and pred_lean for one candidate; the pstate carries
    the 16-dim extended features for training."""

    def __init__(self, policy, domain, market=None, bank=None,
                 stock_macros=None):
        assert domain in DOMAINS_4D, f"unknown domain {domain!r}"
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
        if base_context is not None:
            market = base_context.get("market", self.market)
            bank = base_context.get("bank", self.bank)
            stock = base_context.get("stock_macros", self.stock_macros)
            return market, bank, stock
        return self.market, self.bank, self.stock_macros

    def predict(self, candidate, base, base_context=None):
        market, bank, stock = self._market_ctx(base_context)
        feats = extended_features_4d_market(candidate, base, self.domain,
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


# ---------------------------------------------------------------- cycle


def run_cross_domain_4d_market_cycle(policy_micro, policy_macro,
                                     math_probes, calc_probes, phys_probes,
                                     phys_expected, rng_math, rng_code,
                                     rng_calc, rng_phys, rounds=4,
                                     label="cycle", clean="C1",
                                     family="mixed", seed=11, train=True,
                                     train_domains=None, code_bank=None):
    """Interleaved fat-then-lean cycle with the SAME two nets across
    FOUR domains, every domain's price/usage features read live
    from its OWN marketplace. A copy of
    cross_domain_4d.run_cross_domain_4d_cycle with the market
    wiring substituted; candidate generation, gates, measured-best
    rules, training calls and record shape are identical, so the
    run is directly comparable to the 4-domain no-marketplace
    baseline.

    Markets (one live market per domain per cycle call, fresh each
    call): math reuses the two scorer markets exactly as in the 4d
    cycle; code gets one CodeMarketplace, calculus one
    CalcMarketplace, physics one PhysMarketplace. Only LEAN
    tournament evaluation records (record-then-price, in candidate
    order); micro evaluation, champion re-evaluations and feature
    reads never move any market. Returns a list of per-round,
    per-domain records in the same shape as the 4d cycle's, plus
    'market_snapshot' (the domain's market price table after the
    round; math reports both its markets) and live
    'fat_price_features' / 'lean_price_features' for ALL FOUR
    domains (code fat is all zeros by construction — bloats have
    no attributable move; see the module docstring)."""
    from abc_tournament import (STOCK_MACROS, macro_candidates,
                                micro_candidates_guarded)
    from abc_tournament_two_scorer import MacroScorer, Scorer
    from calc_abc_tournament import (CHAMP22, calc_bounty,
                                     calc_macro_candidates,
                                     calc_micro_candidates_guarded,
                                     evaluate_calc_candidate)
    from code_abc_tournament import (code_bounty, code_macro_candidates,
                                     code_micro_candidates_guarded,
                                     evaluate_code_candidate)
    from code_bloat import generate_challenge
    from macro_bank import MacroBank
    from marketplace import Marketplace
    from mutation import DONOR_D0, SEED_M0
    from phys_abc_tournament import (dominates,
                                     evaluate_phys_candidate,
                                     phys_base_for_seed, phys_bounty,
                                     phys_complexity_vector,
                                     phys_macro_candidates,
                                     phys_micro_candidates_guarded)

    if train_domains is None:
        train_domains = {"math", "code", "calculus", "physics"}

    # ---- math setup (4d cycle, unchanged) ----
    micro_scorer = Scorer(probes=math_probes, yardstick="fat",
                          label="micro", market=Marketplace())
    macro_scorer = MacroScorer(probes=math_probes, label="macro")
    math_bank = MacroBank(cap=8)

    def math_evaluate(cand, base, yardstick, label=""):
        scorer = micro_scorer if yardstick == "fat" else macro_scorer
        return scorer.evaluate(cand, label=label)

    math_pred_micro = MarketFourDomainPredictor(policy_micro, "math")
    math_pred_macro = MarketFourDomainPredictor(policy_macro, "math")
    math_tourney = CrossDomainTournament(
        math_pred_micro, math_pred_macro, math_evaluate,
        math_measured_best, "math")

    def wire_math(scorer):
        for pred in (math_pred_micro, math_pred_macro):
            pred.market = scorer.market
            pred.bank = math_bank
            pred.stock_macros = STOCK_MACROS

    # ---- code setup: one live CodeMarketplace ----
    code_market = CodeMarketplace()
    code_pred_micro = MarketFourDomainPredictor(policy_micro, "code")
    code_pred_macro = MarketFourDomainPredictor(policy_macro, "code")

    def code_evaluate(cand, base, yardstick, label=""):
        ev = evaluate_code_candidate(cand, base, label=label)
        if yardstick == "lean":
            # Record-then-price (parts 1-3 rule): the producing
            # move is recorded once, then avg_cost/profit are read
            # from the post-record prices. Micro never records.
            seq = move_sequence_for(base, cand)
            code_market.record(seq)
            ev["bounty"] = code_bounty(ev["gate_pass"],
                                       ev["pareto_improves_on_base"])
            ev["avg_cost"] = code_market.avg_cost(seq)
            ev["profit"] = code_market.profit(ev["bounty"], seq)
        return ev

    code_tourney = CrossDomainTournament(
        code_pred_micro, code_pred_macro, code_evaluate,
        code_measured_best, "code")

    def wire_code():
        for pred in (code_pred_micro, code_pred_macro):
            pred.market = code_market
            pred.bank = code_bank
            pred.stock_macros = None

    # ---- calculus setup: one live CalcMarketplace ----
    from run_engine_e import DiverseCalcBank
    calc_bank = DiverseCalcBank()
    calc_bank.probes = calc_probes
    calc_market = CalcMarketplace()
    calc_pred_micro = MarketFourDomainPredictor(policy_micro, "calculus")
    calc_pred_macro = MarketFourDomainPredictor(policy_macro, "calculus")

    def calc_evaluate(cand, base, yardstick, label=""):
        ev = evaluate_calc_candidate(cand, base, calc_probes,
                                     label=label)
        if yardstick == "lean":
            calc_market.record(tuple(cand))
            ev["bounty"] = calc_bounty(ev["gate_pass"],
                                       ev["pareto_improves_on_base"])
            ev["avg_cost"] = calc_market.avg_cost(tuple(cand))
            ev["profit"] = calc_market.profit(ev["bounty"], tuple(cand))
        return ev

    calc_tourney = CrossDomainTournament(
        calc_pred_micro, calc_pred_macro, calc_evaluate,
        calc_measured_best, "calculus")

    def wire_calc():
        for pred in (calc_pred_micro, calc_pred_macro):
            pred.market = calc_market
            pred.bank = calc_bank
            pred.stock_macros = None

    # ---- physics setup: one live PhysMarketplace ----
    from run_engine_p import DiversePhysBank
    phys_bank = DiversePhysBank(cap=8, prefix="PHYS")
    phys_bank.probes = phys_probes
    phys_market = PhysMarketplace()
    phys_pred_micro = MarketFourDomainPredictor(policy_micro, "physics")
    phys_pred_macro = MarketFourDomainPredictor(policy_macro, "physics")

    def phys_evaluate(cand, base, yardstick, label=""):
        ev = evaluate_phys_candidate(cand, phys_probes, phys_expected,
                                     label=label)
        base_vec = phys_complexity_vector(base, phys_probes,
                                          phys_expected)
        ev["pareto_improves_on_base"] = dominates(ev["vector"], base_vec)
        if yardstick == "lean":
            phys_market.record(tuple(cand))
            ev["bounty"] = phys_bounty(ev["gate_pass"],
                                       ev["pareto_improves_on_base"])
            ev["avg_cost"] = phys_market.avg_cost(tuple(cand))
            ev["profit"] = phys_market.profit(ev["bounty"], tuple(cand))
        return ev

    phys_tourney = CrossDomainTournament(
        phys_pred_micro, phys_pred_macro, phys_evaluate,
        phys_measured_best, "physics")

    def wire_phys():
        for pred in (phys_pred_micro, phys_pred_macro):
            pred.market = phys_market
            pred.bank = phys_bank
            pred.stock_macros = None

    math_base = tuple(SEED_M0)
    code_base, _ = generate_challenge(clean, family, seed)
    calc_base = tuple(CHAMP22)
    phys_base = phys_base_for_seed(seed, phys_probes, phys_expected)

    records = []
    try:
        for rno in range(1, rounds + 1):
            # ---- MATH round (4d cycle, unchanged) ----
            micros, micro_gen = micro_candidates_guarded(
                math_base, DONOR_D0, rng_math, k=3, probes=math_probes)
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
                "market_snapshot": {"micro": micro_scorer.market.snapshot(),
                                    "macro": macro_scorer.market.snapshot()},
            })
            math_base = lean_champ

            # ---- CODE round (live CodeMarketplace) ----
            c_micros, c_micro_gen = code_micro_candidates_guarded(
                code_base, rng_code, k=3)
            if len(c_micros) < 3:
                raise RuntimeError(f"code round {rno}: only {len(c_micros)} micro candidates")
            wire_code()
            c_micro = code_tourney.run(code_base, c_micros, "fat",
                                       label=f"{label}-s{seed}-r{rno}-code-micro")
            c_micro["generation"] = c_micro_gen
            c_fat_champ = c_micro["winner"] if c_micro["winner"] is not None else code_base
            # Read-only re-evaluation: does not record.
            c_fat_eval = evaluate_code_candidate(c_fat_champ, code_base,
                                                 label=f"{label}-s{seed}-r{rno}-code-fat")
            c_macros = code_macro_candidates(c_fat_champ, k=3, bank=code_bank)
            c_macro = code_tourney.run(c_fat_champ, c_macros, "lean",
                                       label=f"{label}-s{seed}-r{rno}-code-macro")
            c_lean_champ = c_macro["winner"] if c_macro["winner"] is not None else c_fat_champ
            c_lean_eval = evaluate_code_candidate(c_lean_champ, c_fat_champ,
                                                  label=f"{label}-s{seed}-r{rno}-code-lean")
            c_lean_profit = None
            c_lean_avg_cost = None
            if c_macro["winner_idx"] is not None:
                c_lean_profit = c_macro["evals"][c_macro["winner_idx"]].get("profit")
                c_lean_avg_cost = c_macro["evals"][c_macro["winner_idx"]].get("avg_cost")
            if train and "code" in train_domains:
                if c_micro["train_record"] is not None:
                    policy_micro.train([c_micro["train_record"]])
                if c_macro["train_record"] is not None:
                    policy_macro.train([c_macro["train_record"]])
            c_fat_pf = features_for_candidate(
                code_base, c_fat_champ, code_market, bank=code_bank)
            c_lean_pf = features_for_candidate(
                c_fat_champ, c_lean_champ, code_market, bank=code_bank)
            records.append({
                "round": rno, "domain": "code", "seed": seed,
                "base_in": code_base,
                "micro": c_micro, "fat_champ": c_fat_champ, "fat_eval": c_fat_eval,
                "macro": c_macro, "lean_champ": c_lean_champ, "lean_eval": c_lean_eval,
                "lean_profit": c_lean_profit, "lean_avg_cost": c_lean_avg_cost,
                "fat_price_features": c_fat_pf, "lean_price_features": c_lean_pf,
                "market_snapshot": code_market.snapshot(),
            })
            code_base = c_lean_champ

            # ---- CALCULUS round (live CalcMarketplace) ----
            k_micros, k_micro_gen = calc_micro_candidates_guarded(
                calc_base, rng_calc, k=3, bank=calc_bank, probes=calc_probes)
            if len(k_micros) < 3:
                raise RuntimeError(f"calculus round {rno}: only {len(k_micros)} micro candidates")
            wire_calc()
            k_micro = calc_tourney.run(calc_base, k_micros, "fat",
                                       label=f"{label}-s{seed}-r{rno}-calc-micro")
            k_micro["generation"] = k_micro_gen
            k_fat_champ = k_micro["winner"] if k_micro["winner"] is not None else calc_base
            k_fat_eval = evaluate_calc_candidate(k_fat_champ, calc_base, calc_probes,
                                                 label=f"{label}-s{seed}-r{rno}-calc-fat")
            k_macros = calc_macro_candidates(k_fat_champ, rng_calc, k=3,
                                             bank=calc_bank, probes=calc_probes)
            k_macro = calc_tourney.run(k_fat_champ, k_macros, "lean",
                                       label=f"{label}-s{seed}-r{rno}-calc-macro")
            k_lean_champ = k_macro["winner"] if k_macro["winner"] is not None else k_fat_champ
            k_lean_eval = evaluate_calc_candidate(k_lean_champ, k_fat_champ, calc_probes,
                                                  label=f"{label}-s{seed}-r{rno}-calc-lean")
            k_lean_profit = None
            k_lean_avg_cost = None
            if k_macro["winner_idx"] is not None:
                k_lean_profit = k_macro["evals"][k_macro["winner_idx"]].get("profit")
                k_lean_avg_cost = k_macro["evals"][k_macro["winner_idx"]].get("avg_cost")
            if train and "calculus" in train_domains:
                if k_micro["train_record"] is not None:
                    policy_micro.train([k_micro["train_record"]])
                if k_macro["train_record"] is not None:
                    policy_macro.train([k_macro["train_record"]])
            k_fat_pf = calc_price_features(k_fat_champ, calc_market,
                                           bank=calc_bank)
            k_lean_pf = calc_price_features(k_lean_champ, calc_market,
                                            bank=calc_bank)
            records.append({
                "round": rno, "domain": "calculus", "seed": seed,
                "base_in": calc_base,
                "micro": k_micro, "fat_champ": k_fat_champ, "fat_eval": k_fat_eval,
                "macro": k_macro, "lean_champ": k_lean_champ, "lean_eval": k_lean_eval,
                "lean_profit": k_lean_profit, "lean_avg_cost": k_lean_avg_cost,
                "fat_price_features": k_fat_pf, "lean_price_features": k_lean_pf,
                "market_snapshot": calc_market.snapshot(),
            })
            calc_base = k_lean_champ

            # ---- PHYSICS round (live PhysMarketplace) ----
            p_micros, p_micro_gen = phys_micro_candidates_guarded(
                phys_base, DONOR_D0, rng_phys, k=3,
                probes=phys_probes, expected=phys_expected)
            if len(p_micros) < 3:
                raise RuntimeError(f"physics round {rno}: only {len(p_micros)} micro candidates")
            wire_phys()
            p_micro = phys_tourney.run(phys_base, p_micros, "fat",
                                       label=f"{label}-s{seed}-r{rno}-phys-micro")
            p_micro["generation"] = p_micro_gen
            p_fat_champ = p_micro["winner"] if p_micro["winner"] is not None else phys_base
            p_fat_eval = evaluate_phys_candidate(p_fat_champ, phys_probes, phys_expected,
                                                 label=f"{label}-s{seed}-r{rno}-phys-fat")
            p_macros = phys_macro_candidates(p_fat_champ, k=3, bank=phys_bank)
            p_macro = phys_tourney.run(p_fat_champ, p_macros, "lean",
                                       label=f"{label}-s{seed}-r{rno}-phys-macro")
            p_lean_champ = p_macro["winner"] if p_macro["winner"] is not None else p_fat_champ
            p_lean_eval = evaluate_phys_candidate(p_lean_champ, phys_probes, phys_expected,
                                                  label=f"{label}-s{seed}-r{rno}-phys-lean")
            p_lean_profit = None
            p_lean_avg_cost = None
            if p_macro["winner_idx"] is not None:
                p_lean_profit = p_macro["evals"][p_macro["winner_idx"]].get("profit")
                p_lean_avg_cost = p_macro["evals"][p_macro["winner_idx"]].get("avg_cost")
            if train and "physics" in train_domains:
                if p_micro["train_record"] is not None:
                    policy_micro.train([p_micro["train_record"]])
                if p_macro["train_record"] is not None:
                    policy_macro.train([p_macro["train_record"]])
            p_fat_pf = phys_price_features(p_fat_champ, phys_market,
                                           bank=phys_bank)
            p_lean_pf = phys_price_features(p_lean_champ, phys_market,
                                            bank=phys_bank)
            records.append({
                "round": rno, "domain": "physics", "seed": seed,
                "base_in": phys_base,
                "micro": p_micro, "fat_champ": p_fat_champ, "fat_eval": p_fat_eval,
                "macro": p_macro, "lean_champ": p_lean_champ, "lean_eval": p_lean_eval,
                "lean_profit": p_lean_profit, "lean_avg_cost": p_lean_avg_cost,
                "fat_price_features": p_fat_pf, "lean_price_features": p_lean_pf,
                "market_snapshot": phys_market.snapshot(),
            })
            phys_base = p_lean_champ
        return records
    finally:
        # The cycle owns the calc/phys banks for the run: their
        # entries live in the global MACROS and must not leak into
        # later runs (same lifecycle as the 4d cycle).
        calc_bank.uninstall()
        phys_bank.uninstall()
