#!/usr/bin/env python3
"""cross_domain_normimp: the NORMALIZED-IMPROVEMENT unified signal
variant of the cross-domain net test (Adrian's directive, 2026-11-10:
"lets try it out" — the next candidate after the rank test, which
landed still null: pooled math 0.375, code 0.25, overall 0.3125,
identical to the original binary test).

THE IDEA (Adrian's, named Nov 10): NORMALIZED IMPROVEMENT OVER THE
BASE. Each candidate's yardstick minus the base's yardstick, divided
by the base's yardstick. Positive means better than the base, in
either domain. The point: a single number that means the same thing
in math and in code — improvement over the base — so the net can
learn one mapping instead of two conflicting ones (code lean: small
size is better; math lean: small size is worse, because a much-used
banked macro has the lowest profit).

WHY THE SIGNAL LIVES IN THE REWARD, NOT JUST THE ARGMAX (the
load-bearing design decision — read before touching train()): within
one tournament all three candidates share the same base, so
normalized improvement is a MONOTONIC (affine) function of the
candidate's yardstick value. Argmax NI is argmax yardstick, up to
tie-breaking. A net trained only to predict the argmax NI with a 1/0
reward would be trained on the SAME targets as the binary parent
and would reproduce the binary numbers exactly — the build would be
a no-op. The NI idea only becomes a different signal if the
TRAINING carries the NI values. So: the prediction stays argmax (the
same form as binary/rank, so the accuracy is directly comparable),
but the REWARD is the NI of the net's pick, graded, against a
baseline of the mean NI over the eligible candidates (the chance
expectation — a random pick's expected NI). The net's scores become
NI predictors: a candidate the net scores high is one it expects to
beat the base by a lot, in either domain. The advantage is clipped
to [-1, 1] so the gradient scale stays comparable to the binary
version's +2/3 / -1/3.

SCALAR YARDSTICK per (domain, yardstick) — NI needs a scalar, and
the code lean yardstick is Pareto, not a number:
  math fat: size (len + node counts), bigger better.
  math lean: profit (bounty - avg_cost), higher better.
  code fat: N (node count), bigger better.
  code lean: N, SMALLER better (NI sign flipped). The Pareto
    measured-best is the dominator if one exists, else lowest N —
    and a dominator has the lowest N (it is <= on every term), so
    lowest N tracks the measured-best up to tie-breaking. NI is
    (base_N - cand_N) / base_N, positive when the candidate is
    smaller than the base.
The base yardstick is the CURRENT champion the candidates were drawn
from (the base passed to the tournament). The base's fat size and
lean profit are read by the cycle from the scorer that will price
that tournament's candidates (micro market for micro, macro market
for macro — the two markets are independent), with record=False so
reading the base never moves either market.

EDGE CASES (fallback, documented): if the base yardstick is 0 or
negative (profit can be negative — bounty 0 minus avg_cost), the
division would be undefined or would INVERT the ordering (dividing
by a negative makes a better candidate score worse), so NI falls
back to the RAW DIFFERENCE (candidate - base, or base - candidate
for lower-better), which preserves the ordering. NI is clipped to
[-3, 3]: a candidate 3x better than the base saturates the signal,
and the clip keeps the REINFORCE advantage scale sane (a base
profit of 0.1 against a candidate profit of 5 would otherwise give
NI = 49).

HONEST CAVEAT (stated before the run): NI does not fix the missing
information by itself. Math profit depends on marketplace prices
that are not in the features, so the mapping from features to NI
can still differ by domain for lean (in code lean, size_ratio < 1
-> positive NI; in math lean, size_ratio < 1 -> negative NI, because
the small candidate is a much-used macro with low profit). The
domain bit (feature 8) is the only thing that lets the net condition
on the domain. If NI does not flip the verdict, the further
candidate is adding price/usage features (avg_cost or move usage
counts) so the net can learn the profit mapping.

REUSE: the shared 10-dim feature vector, the CrossDomainPolicy MLP,
the CrossDomainPredictor, and the tournament machinery are imported
from cross_domain_net.py — not duplicated. The cycle is a copy of
run_cross_domain_unified_cycle with the normimp tournament and
policy substituted and the base-yardstick plumbing added (the
unified module documents the same copy pattern).
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np

from cross_domain_net import (CHANCE_ACC, CrossDomainPolicy,
                              CrossDomainPredictor, CrossDomainTournament,
                              _softmax, code_measured_best,
                              math_measured_best)
from code_complexity import complexity_vector

# Baselines (same as cross_domain_net.py, cited — do not edit without re-measuring).
BASELINE_MATH_MULTI_NET_ACC = 0.8125
BASELINE_CODE_HEURISTIC_ACC = 1.0

# Rank-test numbers (cross_domain_unified_results.json, 2026-11-10) —
# the numbers NI has to beat to flip the verdict from null to real.
RANK_POOLED_MATH = 0.375
RANK_POOLED_CODE = 0.25
RANK_POOLED_OVERALL = 0.3125
RANK_ZEROSHOT_MATH = 0.3125
RANK_ZEROSHOT_CODE = 0.125

NI_CLIP = 3.0        # NI saturates at +/-3 (see docstring)
ADVANTAGE_CLIP = 1.0  # graded-NI advantage clipped to the binary scale


# ---------------------------------------------------------------- NI


def higher_better(domain, yardstick):
    """True unless the yardstick is lower-better: only code lean
    (smaller N is better). Everything else is higher-better."""
    return not (domain == "code" and yardstick == "lean")


def yardstick_value(ev, domain, yardstick):
    """Scalar yardstick value from one candidate's eval dict."""
    if domain == "math":
        if yardstick == "fat":
            return float(ev["size"])
        return float(ev["profit"])
    # Code: N for both fat and lean (the lean sign flip is in
    # normalized_improvement via higher_better).
    return float(ev["size"])


def normalized_improvement(cand_value, base_value, higher_better=True):
    """(candidate - base) / base, or (base - candidate) / base when
    lower is better. Positive = the candidate beats the base.
    Fallback: base <= 0 (or None, treated as 0) -> the RAW
    DIFFERENCE, which preserves the ordering where division by zero
    is undefined and division by a negative would invert it.
    Clipped to [-NI_CLIP, NI_CLIP]."""
    if base_value is None:
        base_value = 0.0
    if base_value <= 0:
        ni = ((cand_value - base_value) if higher_better
              else (base_value - cand_value))
    else:
        ni = ((cand_value - base_value) / base_value if higher_better
              else (base_value - cand_value) / base_value)
    return max(-NI_CLIP, min(NI_CLIP, ni))


def ni_values(evals, base_yardstick, domain, yardstick):
    """NI of each candidate (all three — NI is defined regardless of
    eligibility; the best is argmax over the eligible only)."""
    hb = higher_better(domain, yardstick)
    base = base_yardstick.get(yardstick) if base_yardstick else None
    return [normalized_improvement(
                yardstick_value(e, domain, yardstick), base, hb)
            for e in evals]


def ni_best(ni_list, eligible):
    """Index of the highest NI among the eligible candidates.
    Ties -> lowest index. None when no candidate is eligible."""
    if not eligible:
        return None
    return max(eligible, key=lambda i: (ni_list[i], -i))


# ---------------------------------------------------------------- NI policy


class NormImpCrossDomainPolicy(CrossDomainPolicy):
    """CrossDomainPolicy trained on the GRADED NORMALIZED
    IMPROVEMENT of its pick, instead of the binary 1/0 argmax
    reward. Same MLP (11-dim input, hidden 16 tanh, two output heads
    sharing the hidden layer), same REINFORCE form (argmax action,
    softmax probs, advantage-weighted gradient). The only change is
    the reward: the NI of the picked candidate, against a baseline of
    the MEAN NI over the eligible candidates (the chance expectation
    — a random pick's expected NI). The advantage is clipped to
    [-1, 1]. A pick outside the eligible set (a gate-failing
    candidate) gets the WORST eligible NI — picking it is never
    rewarded. The train record must carry 'ni_fat', 'ni_lean',
    'ni_best_fat', 'ni_best_lean', and 'eligible' (attached by
    NormImpCrossDomainTournament)."""

    def train(self, records):
        """records: as in CrossDomainPolicy.train, PLUS 'ni_fat',
        'ni_lean' (NI lists per candidate), 'ni_best_fat',
        'ni_best_lean' (argmax-NI indices), 'eligible'. Two
        REINFORCE updates per record — one per yardstick bit, each
        against its own NI list. Returns {n, mean_reward,
        mean_pick_is_best}: mean_reward is the mean NI of the picks
        (a graded quantity, not an accuracy — the accuracy lives in
        the tournament's result), mean_pick_is_best is the fraction
        of updates whose pick was the NI-best."""
        if not records:
            return {"n": 0, "mean_reward": None, "mean_pick_is_best": None}
        rewards = []
        pick_is_best = []
        for rec in records:
            feats = rec["features"]
            eligible = rec.get("eligible") or [0, 1, 2]
            ni_by_yb = {0: rec["ni_fat"], 1: rec["ni_lean"]}
            best_by_yb = {0: rec["ni_best_fat"], 1: rec["ni_best_lean"]}
            for yb, ni in ni_by_yb.items():
                x = np.asarray([list(f) + [float(yb)] for f in feats],
                               dtype=float)
                scores, h = self._forward(x, yb)
                probs = _softmax(scores)
                action = int(np.argmax(scores))
                if action in eligible:
                    reward = float(ni[action])
                else:
                    # Gate-failing pick: worst eligible NI.
                    reward = min(float(ni[i]) for i in eligible)
                baseline = float(np.mean([ni[i] for i in eligible]))
                rewards.append(reward)
                pick_is_best.append(
                    1.0 if action == best_by_yb[yb] else 0.0)
                advantage = reward - baseline
                advantage = max(-ADVANTAGE_CLIP,
                                min(ADVANTAGE_CLIP, advantage))
                self.n_train[yb] += 1
                self.reward_sum[yb] += reward
                if advantage == 0.0:
                    continue
                # Same REINFORCE gradient as the parent: the argmax
                # action is reinforced in proportion to its NI
                # advantage, so the net only gets a positive update
                # when its pick beats the average candidate's NI.
                dscores = advantage * probs.copy()
                dscores[action] -= advantage
                W2 = self.W2_fat if yb == 0 else self.W2_lean
                dW2 = h.T @ dscores
                db2 = np.array([np.sum(dscores)])
                dh = np.outer(dscores, W2)
                dh_pre = dh * (1.0 - h * h)
                dW1 = x.T @ dh_pre
                db1 = np.sum(dh_pre, axis=0)
                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1
                if yb == 0:
                    self.W2_fat -= self.lr * dW2
                    self.b2_fat -= self.lr * db2
                else:
                    self.W2_lean -= self.lr * dW2
                    self.b2_lean -= self.lr * db2
        return {"n": len(records),
                "mean_reward": float(np.mean(rewards)) if rewards else None,
                "mean_pick_is_best":
                    float(np.mean(pick_is_best)) if pick_is_best else None}


# ---------------------------------------------------------------- NI tournament


def _fallback_base_yardsticks(base, domain):
    """Base yardsticks when the cycle did not provide them (constructed
    tests only — the real cycle always passes measured values).
    Fat: len(base) for math (approximate — the real size metric is
    len + node counts, which needs a scorer), N for code. Lean math:
    0.0 (the raw-difference fallback); lean code: N."""
    if domain == "math":
        return {"fat": float(len(base)), "lean": 0.0}
    n = float(complexity_vector(base)[0])
    return {"fat": n, "lean": n}


class NormImpCrossDomainTournament(CrossDomainTournament):
    """CrossDomainTournament that scores candidates by NORMALIZED
    IMPROVEMENT over the base and trains on the graded NI reward.
    The tournament logic (prediction, combined average, synergy
    bonus, winner, eligibility) is inherited unchanged. What changes:
    the ACCURACY is recomputed against the NI-best (argmax NI among
    the eligible) instead of the yardstick measured-best — the two
    agree up to tie-breaking (NI is monotonic in the yardstick
    within a tournament), and the yardstick-based accuracy is kept
    alongside as 'accuracy_yardstick' for comparison. The train
    record gains 'ni_fat', 'ni_lean', 'ni_best_fat', 'ni_best_lean',
    and 'eligible', and its measured_best fields are set to the
    NI-best indices. base_yardstick (dict {"fat": ..., "lean": ...},
    measured by the cycle from the scorer that prices this
    tournament's candidates) is required for the real runs; the
    fallback above applies only when it is not provided."""

    def run(self, base, candidates, yardstick, label="", base_yardstick=None):
        res = super().run(base, candidates, yardstick, label)
        by = (dict(base_yardstick) if base_yardstick is not None
              else _fallback_base_yardsticks(base, self.domain))
        evals = res["evals"]
        eligible = res["eligible"]
        ni_fat = ni_values(evals, by, self.domain, "fat")
        ni_lean = ni_values(evals, by, self.domain, "lean")
        ni_best_fat = ni_best(ni_fat, eligible)
        ni_best_lean = ni_best(ni_lean, eligible)
        yb = 0 if yardstick == "fat" else 1
        ni_best_here = ni_best_fat if yb == 0 else ni_best_lean
        # Keep the yardstick-based accuracies for comparison, then
        # recompute against the NI-best (the NI target).
        res["accuracy_yardstick"] = res["accuracy"]
        res["accuracy_micro_yardstick"] = res["accuracy_micro"]
        res["accuracy_macro_yardstick"] = res["accuracy_macro"]
        if eligible and ni_best_here is not None:
            res["accuracy"] = (
                1.0 if res["winner_idx"] == ni_best_here else 0.0)
            res["accuracy_micro"] = (
                1.0 if res["top_micro"] == ni_best_here else 0.0)
            res["accuracy_macro"] = (
                1.0 if res["top_macro"] == ni_best_here else 0.0)
        res["ni"] = ni_fat if yb == 0 else ni_lean
        res["ni_best_idx"] = ni_best_here
        res["ni_fat"] = ni_fat
        res["ni_lean"] = ni_lean
        res["ni_best_fat"] = ni_best_fat
        res["ni_best_lean"] = ni_best_lean
        res["base_yardstick"] = dict(by)
        res["ni_best_is_measured_best"] = (
            ni_best_here == res["measured_best_idx"]
            if (eligible and ni_best_here is not None) else None)
        if res["train_record"] is not None:
            tr = res["train_record"]
            tr["ni_fat"] = ni_fat
            tr["ni_lean"] = ni_lean
            tr["ni_best_fat"] = ni_best_fat
            tr["ni_best_lean"] = ni_best_lean
            tr["eligible"] = list(eligible)
            tr["measured_best_fat"] = ni_best_fat
            tr["measured_best_lean"] = ni_best_lean
            tr["measured_best"] = ni_best_here
        return res


# ---------------------------------------------------------------- cycle
# A copy of run_cross_domain_unified_cycle with the normimp tournament
# and policy substituted and the base-yardstick plumbing added. The
# original hardcodes CrossDomainTournament; the unified copy
# substitutes RankCrossDomainTournament; this copy substitutes
# NormImpCrossDomainTournament (three instantiations — math and code —
# plus the base-yardstick computation before each tournament).
# Everything else — candidate generation, scorers, stall guards,
# training calls, record shape — is identical, so the NI run is
# directly comparable to the rank and binary runs.


def run_cross_domain_normimp_cycle(policy_micro, policy_macro, probes,
                                   rng_math, rng_code, rounds=4,
                                   label="cycle", clean="C1",
                                   family="mixed", seed=11, train=True,
                                   train_domains=None, bank=None):
    """Interleaved fat-then-lean cycle with the SAME two NI-trained
    nets across domains. Identical to run_cross_domain_unified_cycle
    except the tournaments are NormImpCrossDomainTournament (NI
    accuracies, NI train records) and the policies are
    NormImpCrossDomainPolicy (graded-NI reward), and the cycle reads
    each tournament base's yardsticks before the tournament runs.
    Returns per-round, per-domain records in the same shape as the
    original."""
    from abc_tournament import (macro_candidates,
                                micro_candidates_guarded, STOCK_MACROS)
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

    math_pred_micro = CrossDomainPredictor(policy_micro, "math")
    math_pred_macro = CrossDomainPredictor(policy_macro, "math")
    # CHANGED (1 of 2): normimp tournament, not the rank/original one.
    math_tourney = NormImpCrossDomainTournament(
        math_pred_micro, math_pred_macro, math_evaluate,
        math_measured_best, "math")

    if train_domains is None:
        train_domains = {"math", "code"}
    code_pred_micro = CrossDomainPredictor(policy_micro, "code")
    code_pred_macro = CrossDomainPredictor(policy_macro, "code")

    def code_evaluate(cand, base, yardstick, label=""):
        return evaluate_code_candidate(cand, base, label=label)

    # CHANGED (2 of 2): normimp tournament, not the rank/original one.
    code_tourney = NormImpCrossDomainTournament(
        code_pred_micro, code_pred_macro, code_evaluate,
        code_measured_best, "code")

    def math_base_yardsticks(base, scorer):
        """Both yardsticks of a math base, priced by the scorer that
        will price this tournament's candidates (micro market for
        micro, macro market for macro — the two markets are
        independent, so the base and the candidates must be priced
        by the same one). record=False: reading the base's yardsticks
        must not move either market (each candidate is already
        recorded once per tournament; recording the base would be an
        extra step and would drift the market from the rank/binary
        runs)."""
        ev = scorer.evaluate(base, label="base", record=False)
        return {"fat": ev["size"], "lean": ev["profit"]}

    def code_base_yardsticks(base):
        """Both yardsticks of a code base: N for fat and for lean
        (the lean sign flip is in the NI computation). Pure function
        of the program — no scorer, no market."""
        n = complexity_vector(base)[0]
        return {"fat": n, "lean": n}

    math_base = tuple(SEED_M0)
    code_base, _ = generate_challenge(clean, family, seed)
    records = []
    for rno in range(1, rounds + 1):
        # ---- MATH round ----
        micros, micro_gen = micro_candidates_guarded(
            math_base, DONOR_D0, rng_math, k=3, probes=probes)
        if len(micros) < 3:
            raise RuntimeError(f"math round {rno}: only {len(micros)} micro candidates")
        m_micro = math_tourney.run(
            math_base, micros, "fat",
            label=f"{label}-s{seed}-r{rno}-math-micro",
            base_yardstick=math_base_yardsticks(math_base, micro_scorer))
        m_micro["generation"] = micro_gen
        fat_champ = m_micro["winner"] if m_micro["winner"] is not None else math_base
        fat_eval = micro_scorer.evaluate(fat_champ,
                                         label=f"{label}-s{seed}-r{rno}-math-fat",
                                         record=False)
        macros = macro_candidates(fat_champ, k=3, bank=math_bank,
                                  stock_macros=STOCK_MACROS)
        if len(macros) == 3:
            m_macro = math_tourney.run(
                fat_champ, macros, "lean",
                label=f"{label}-s{seed}-r{rno}-math-macro",
                base_yardstick=math_base_yardsticks(fat_champ, macro_scorer))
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
        records.append({
            "round": rno, "domain": "math", "seed": seed,
            "base_in": math_base,
            "micro": m_micro, "fat_champ": fat_champ, "fat_eval": fat_eval,
            "macro": m_macro, "lean_champ": lean_champ, "lean_eval": lean_eval,
            "lean_profit": lean_profit, "lean_avg_cost": lean_avg_cost,
        })
        math_base = lean_champ
        # ---- CODE round ----
        c_micros, c_micro_gen = code_micro_candidates_guarded(
            code_base, rng_code, k=3)
        if len(c_micros) < 3:
            raise RuntimeError(f"code round {rno}: only {len(c_micros)} micro candidates")
        c_micro = code_tourney.run(
            code_base, c_micros, "fat",
            label=f"{label}-s{seed}-r{rno}-code-micro",
            base_yardstick=code_base_yardsticks(code_base))
        c_micro["generation"] = c_micro_gen
        c_fat_champ = c_micro["winner"] if c_micro["winner"] is not None else code_base
        c_fat_eval = evaluate_code_candidate(c_fat_champ, code_base,
                                             label=f"{label}-s{seed}-r{rno}-code-fat")
        c_macros = code_macro_candidates(c_fat_champ, k=3, bank=bank)
        c_macro = code_tourney.run(
            c_fat_champ, c_macros, "lean",
            label=f"{label}-s{seed}-r{rno}-code-macro",
            base_yardstick=code_base_yardsticks(c_fat_champ))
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
        })
        code_base = c_lean_champ
    return records
