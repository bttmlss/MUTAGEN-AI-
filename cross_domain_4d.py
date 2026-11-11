#!/usr/bin/env python3
"""cross_domain_4d: the FOUR-DOMAIN cross-domain net (Adrian's
directive, 2026-11-11, part 3: add more engine blocks and fill in
the strips table). Parts 1 and 2 built the calculus ABC tournaments
(calc_abc_tournament.py) and the physics ABC tournaments
(phys_abc_tournament.py); this part extends the price-features net
(cross_domain_pricefeat.py) from two domains to four: math, code,
calculus, physics.

THE SHARED-VECTOR CONSTRAINT: the feature vector stays 16-dim for
all four domains (10 base + 6 price/usage), so the SAME two nets
(Net_micro fat, Net_macro lean, PriceFeatCrossDomainPolicy, binary
REINFORCE, 17-dim input) run every domain. The only per-domain
differences are the candidate statistics, the domain code, and the
price/usage source:

  DOMAIN CODE (feature 8): the 2-domain net used 0.0 math / 1.0
  code. Four domains need four distinct values in the one scalar
  slot, so the code becomes an ordinal: math 0.0, code 1.0,
  calculus 2.0, physics 3.0. Documented limitation: the net may
  read an ordering into the code (calculus "between" code and
  physics); there is no spare dimension for a one-hot, and the
  16-dim constraint forbids growing the vector. The transfer
  numbers below are read with that caveat attached.

  BASE FEATURES (0-9): math, calculus and physics candidates are
  all MOVE SEQUENCES, so all three use the math statistics
  (_math_stats: len, distinct types, macro count, restructure
  count). Code candidates are expression trees and use _code_stats,
  as before. Calculus sequences differ from math sequences only in
  content (DERIV_* moves, CALC bank names); physics sequences the
  same. The base is the current champion in the same domain.

  PRICE/USAGE FEATURES (10-15): one decision per domain.
    math:     LIVE marketplace, as in the pricefeat test (the
              micro/macro scorer's own market, read-only).
    code:     0.0 — no code marketplace (as in the pricefeat test).
    calculus: 0.0 — the calculus tournaments use a DiverseCalcBank,
              NOT a Marketplace; CALC* banked names have no price
              table and no usage history, so there is nothing live
              to read. The domain code (2.0) flags this.
    physics:  0.0 — the physics tournaments use a DiversePhysBank,
              NOT a Marketplace; PHYS* banked names likewise have
              no price table. The domain code (3.0) flags this.
  So the price features can only help the MATH side learn the
  profit mapping, exactly as in the 2-domain test; calculus and
  physics contribute the same 16-dim shape. If calculus/physics
  lean still cannot be told apart, that is the same direction
  conflict, now with three price-less domains instead of one.

TOURNAMENT MACHINERY: reused via import, NOT duplicated. The math
and code rounds are the pricefeat cycle's; the calculus rounds use
calc_abc_tournament's candidate generators (calc_micro_candidates_
guarded, calc_macro_candidates) with the strict deriv-resolution
gate and the (N, D, depth) complexity vector, and the physics rounds
use phys_abc_tournament's (phys_micro_candidates_guarded,
phys_macro_candidates) with the strict all-7 gate and the (N, L, D)
vector. The cross-domain net's job is only to PREDICT the winner
in each domain's tournament (CrossDomainTournament, binary win
target, combined average + synergy bonus), using the same 16-dim
features. The measured-best rules mirror each domain's own ABC
tournament: fat = biggest size; lean = Pareto-dominates all other
eligible candidates, else lowest node count (calculus: lowest N;
physics: lowest (N, L, D)).

BASES: math starts at SEED_M0; code at generate_challenge(C1,
mixed, seed); calculus at Engine E's seed-22 champion CHAMP22
(Engine E's own base fails the strict gate); physics at Engine P's
gate-passing champion for the seed (phys_base_for_seed — Engine P's
own base fails the strict gate).

PHYSICS CAVEAT (carried from part 2): the physics tournament is a
gate-plus-size contest, not a physics-quality contest — every
gate-passer has phys_score exactly 1.0, so physics accuracy here
reflects size/gate, not physics quality. Calculus has the same
shape in miniature: gate-passers vary in size but the gate is the
discriminator. Both domains are included WITH this caveat, not
silently dropped.

CHANCE: the corrected chance level is NOT 1/3 (see pf_metrics.py):
accuracy is scored only among gate-passing candidates, so a
tournament with 1 eligible candidate is auto-correct and one with
2 has chance 0.5. The runner reports raw accuracy against the
corrected chance AND the skill metric (accuracy minus mean 1/k over
tournaments with k>=2 eligible; 0 = chance).
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import math

from cross_domain_net import (_code_stats, _math_stats,
                              CrossDomainTournament, code_measured_best,
                              math_measured_best)
from cross_domain_pricefeat import (N_FEATURES, N_PRICE_FEATURES,
                                    PRICEFEAT_POLICY_INPUT_DIM,
                                    PriceFeatCrossDomainPolicy,
                                    price_usage_features)

DOMAINS_4D = ("math", "code", "calculus", "physics")
DOMAIN_CODE = {"math": 0.0, "code": 1.0, "calculus": 2.0, "physics": 3.0}

# The policy is the pricefeat policy unchanged (17-dim input: 16
# features + yardstick bit). Aliased so the runner reads in
# four-domain terms.
FourDomainPolicy = PriceFeatCrossDomainPolicy
FOUR_DOMAIN_POLICY_INPUT_DIM = PRICEFEAT_POLICY_INPUT_DIM


# ---------------------------------------------------------------- shared features (4 domains)


def shared_features_4d(candidate, base, domain):
    """The 10-dim base feature vector for one candidate, in any of
    the four domains. Math/calculus/physics candidates are move
    sequences (_math_stats); code candidates are expression trees
    (_code_stats). Feature 8 is the ordinal domain code
    (math 0.0, code 1.0, calculus 2.0, physics 3.0). All features
    are computable from the candidate and the base alone, before
    evaluation."""
    assert domain in DOMAINS_4D, f"unknown domain {domain!r}"
    if domain == "code":
        size, comp, depth, branch, bind = _code_stats(candidate)
        bsize, bcomp, _, _, _ = _code_stats(base)
    else:
        size, comp, depth, branch, bind = _math_stats(candidate)
        bsize, bcomp, _, _, _ = _math_stats(base)
    return [
        math.log1p(size),
        math.log1p(bsize),
        size / max(1, bsize),
        math.log1p(comp),
        comp / max(1, bcomp),
        math.log1p(depth),
        math.log1p(branch),
        math.log1p(bind),
        DOMAIN_CODE[domain],
        1.0 if size > bsize else 0.0,
    ]


def extended_features_4d(candidate, base, domain, market=None,
                         bank=None, stock_macros=None):
    """The 16-dim shared feature vector: the 10 base features plus
    the 6 price/usage features. Same length for all four domains.
    Price/usage is live only for math (a market is passed); code,
    calculus and physics have no marketplace, so price_usage_features
    returns all zeros for them (the domain code flags it). Pure
    reads — nothing here records into any market."""
    base_feats = shared_features_4d(candidate, base, domain)
    pf = price_usage_features(candidate, base, domain,
                              market=market, bank=bank,
                              stock_macros=stock_macros)
    return list(base_feats) + list(pf)


# ---------------------------------------------------------------- predictor


class FourDomainPredictor:
    """Wraps one PriceFeatCrossDomainPolicy for one domain. Interface
    mirrors PriceFeatPredictor (predict / reset / train /
    base_context) so the CrossDomainTournament code is the same
    shape. The predictor carries the market / bank / stock_macros
    for the tournament it is about to run in — the cycle sets them
    before each tournament (micro market for micro, macro market for
    macro on math; None for code, calculus, physics). predict()
    returns pred_fat and pred_lean for one candidate; the pstate
    carries the 16-dim extended features for training."""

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
        feats = extended_features_4d(candidate, base, self.domain,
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


# ---------------------------------------------------------------- measured-best (calc / phys)


def calc_measured_best(evals, eligible, yardstick):
    """Calculus measured-best, mirroring CalcABCTournament.run: fat
    = biggest size (total final node count N); lean = the candidate
    that Pareto-dominates all other eligible candidates on (N, D,
    depth), if one exists; else the lowest node count N."""
    if not eligible:
        return None
    if yardstick == "fat":
        return max(eligible, key=lambda i: (evals[i]["size"], -i))
    from calc_abc_tournament import calc_dominates
    dom = None
    for i in eligible:
        if all(i == j or calc_dominates(evals[i]["vector"],
                                        evals[j]["vector"])
               for j in eligible):
            dom = i
            break
    if dom is not None:
        return dom
    return min(eligible, key=lambda i: (evals[i]["size"], i))


def phys_measured_best(evals, eligible, yardstick):
    """Physics measured-best, mirroring PhysABCTournament.run: fat
    = biggest size (N+L); lean = the candidate that Pareto-dominates
    all other eligible candidates on (N, L, D), if one exists; else
    the lowest (N, L, D)."""
    if not eligible:
        return None
    if yardstick == "fat":
        return max(eligible, key=lambda i: (evals[i]["size"], -i))
    from phys_abc_tournament import dominates
    dom = None
    for i in eligible:
        if all(i == j or dominates(evals[i]["vector"],
                                   evals[j]["vector"])
               for j in eligible):
            dom = i
            break
    if dom is not None:
        return dom
    return min(eligible, key=lambda i: (evals[i]["vector"][0],
                                        evals[i]["vector"][1],
                                        evals[i]["vector"][2], i))


# ---------------------------------------------------------------- cycle


def run_cross_domain_4d_cycle(policy_micro, policy_macro, math_probes,
                              calc_probes, phys_probes, phys_expected,
                              rng_math, rng_code, rng_calc, rng_phys,
                              rounds=4, label="cycle", clean="C1",
                              family="mixed", seed=11, train=True,
                              train_domains=None, code_bank=None):
    """Interleaved fat-then-lean cycle with the SAME two
    price-feat-trained nets across FOUR domains. Each round runs a
    math micro -> math macro, a code micro -> code macro, a calculus
    micro -> calculus macro, and a physics micro -> physics macro;
    each domain's lean champion becomes that domain's next base.
    Each net trains on ITS OWN tournament type's records only
    (Net_micro on micro, Net_macro on macro), pooled across the
    domains in train_domains. train=False runs the tournaments
    without training (zero-shot evaluation). Returns a list of
    per-round, per-domain records in the same shape as the
    pricefeat cycle's, plus 'fat_price_features' /
    'lean_price_features' (live market reads on math, all zeros on
    code/calculus/physics)."""
    from abc_tournament import (STOCK_MACROS, macro_candidates,
                                micro_candidates_guarded)
    from abc_tournament_two_scorer import MacroScorer, Scorer
    from calc_abc_tournament import (CHAMP22, calc_macro_candidates,
                                     calc_micro_candidates_guarded,
                                     evaluate_calc_candidate)
    from code_abc_tournament import (code_macro_candidates,
                                     code_micro_candidates_guarded,
                                     evaluate_code_candidate)
    from code_bloat import generate_challenge
    from macro_bank import MacroBank
    from marketplace import Marketplace
    from mutation import DONOR_D0, SEED_M0
    from phys_abc_tournament import (evaluate_phys_candidate,
                                     phys_base_for_seed,
                                     phys_complexity_vector,
                                     phys_macro_candidates,
                                     phys_micro_candidates_guarded,
                                     dominates)
    from run_engine_e import DiverseCalcBank
    from run_engine_p import DiversePhysBank

    if train_domains is None:
        train_domains = {"math", "code", "calculus", "physics"}

    # ---- math setup (pricefeat cycle) ----
    micro_scorer = Scorer(probes=math_probes, yardstick="fat",
                          label="micro", market=Marketplace())
    macro_scorer = MacroScorer(probes=math_probes, label="macro")
    math_bank = MacroBank(cap=8)

    def math_evaluate(cand, base, yardstick, label=""):
        scorer = micro_scorer if yardstick == "fat" else macro_scorer
        return scorer.evaluate(cand, label=label)

    math_pred_micro = FourDomainPredictor(policy_micro, "math")
    math_pred_macro = FourDomainPredictor(policy_macro, "math")
    math_tourney = CrossDomainTournament(
        math_pred_micro, math_pred_macro, math_evaluate,
        math_measured_best, "math")

    def wire_math(scorer):
        for pred in (math_pred_micro, math_pred_macro):
            pred.market = scorer.market
            pred.bank = math_bank
            pred.stock_macros = STOCK_MACROS

    # ---- code setup (pricefeat cycle) ----
    code_pred_micro = FourDomainPredictor(policy_micro, "code")
    code_pred_macro = FourDomainPredictor(policy_macro, "code")

    def code_evaluate(cand, base, yardstick, label=""):
        return evaluate_code_candidate(cand, base, label=label)

    code_tourney = CrossDomainTournament(
        code_pred_micro, code_pred_macro, code_evaluate,
        code_measured_best, "code")

    def wire_code():
        for pred in (code_pred_micro, code_pred_macro):
            pred.market = None
            pred.bank = None
            pred.stock_macros = None

    # ---- calculus setup (part 1 machinery, reused) ----
    calc_bank = DiverseCalcBank()
    calc_bank.probes = calc_probes
    calc_pred_micro = FourDomainPredictor(policy_micro, "calculus")
    calc_pred_macro = FourDomainPredictor(policy_macro, "calculus")

    def calc_evaluate(cand, base, yardstick, label=""):
        return evaluate_calc_candidate(cand, base, calc_probes,
                                       label=label)

    calc_tourney = CrossDomainTournament(
        calc_pred_micro, calc_pred_macro, calc_evaluate,
        calc_measured_best, "calculus")

    def wire_calc():
        for pred in (calc_pred_micro, calc_pred_macro):
            pred.market = None
            pred.bank = None
            pred.stock_macros = None

    # ---- physics setup (part 2 machinery, reused) ----
    phys_bank = DiversePhysBank(cap=8, prefix="PHYS")
    phys_bank.probes = phys_probes
    phys_pred_micro = FourDomainPredictor(policy_micro, "physics")
    phys_pred_macro = FourDomainPredictor(policy_macro, "physics")

    def phys_evaluate(cand, base, yardstick, label=""):
        ev = evaluate_phys_candidate(cand, phys_probes, phys_expected,
                                     label=label)
        base_vec = phys_complexity_vector(base, phys_probes,
                                          phys_expected)
        ev["pareto_improves_on_base"] = dominates(ev["vector"], base_vec)
        return ev

    phys_tourney = CrossDomainTournament(
        phys_pred_micro, phys_pred_macro, phys_evaluate,
        phys_measured_best, "physics")

    def wire_phys():
        for pred in (phys_pred_micro, phys_pred_macro):
            pred.market = None
            pred.bank = None
            pred.stock_macros = None

    math_base = tuple(SEED_M0)
    code_base, _ = generate_challenge(clean, family, seed)
    calc_base = tuple(CHAMP22)
    phys_base = phys_base_for_seed(seed, phys_probes, phys_expected)

    records = []
    try:
        for rno in range(1, rounds + 1):
            # ---- MATH round (pricefeat cycle, unchanged) ----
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
            })
            math_base = lean_champ

            # ---- CODE round (pricefeat cycle, unchanged) ----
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
            c_macros = code_macro_candidates(c_fat_champ, k=3, bank=code_bank)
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

            # ---- CALCULUS round (part 1 machinery) ----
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
            if train and "calculus" in train_domains:
                if k_micro["train_record"] is not None:
                    policy_micro.train([k_micro["train_record"]])
                if k_macro["train_record"] is not None:
                    policy_macro.train([k_macro["train_record"]])
            records.append({
                "round": rno, "domain": "calculus", "seed": seed,
                "base_in": calc_base,
                "micro": k_micro, "fat_champ": k_fat_champ, "fat_eval": k_fat_eval,
                "macro": k_macro, "lean_champ": k_lean_champ, "lean_eval": k_lean_eval,
                "lean_profit": None, "lean_avg_cost": None,
                "fat_price_features": [0.0] * N_PRICE_FEATURES,
                "lean_price_features": [0.0] * N_PRICE_FEATURES,
            })
            calc_base = k_lean_champ

            # ---- PHYSICS round (part 2 machinery) ----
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
            if train and "physics" in train_domains:
                if p_micro["train_record"] is not None:
                    policy_micro.train([p_micro["train_record"]])
                if p_macro["train_record"] is not None:
                    policy_macro.train([p_macro["train_record"]])
            records.append({
                "round": rno, "domain": "physics", "seed": seed,
                "base_in": phys_base,
                "micro": p_micro, "fat_champ": p_fat_champ, "fat_eval": p_fat_eval,
                "macro": p_macro, "lean_champ": p_lean_champ, "lean_eval": p_lean_eval,
                "lean_profit": None, "lean_avg_cost": None,
                "fat_price_features": [0.0] * N_PRICE_FEATURES,
                "lean_price_features": [0.0] * N_PRICE_FEATURES,
            })
            phys_base = p_lean_champ
        return records
    finally:
        # The cycle owns the calc/phys banks for the run: their
        # entries live in the global MACROS and must not leak into
        # later runs (same lifecycle as the part 1 / part 2 cycles).
        calc_bank.uninstall()
        phys_bank.uninstall()
