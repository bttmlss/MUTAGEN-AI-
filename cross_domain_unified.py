#!/usr/bin/env python3
"""cross_domain_unified: the UNIFIED SIGNAL variant of the
cross-domain net test (Adrian's directive, 2026-11-10: have the net
listen to a more unified signal).

THE PROBLEM (from cross_domain_net.py, verdict NULL): the lean
yardsticks conflict. Code lean is Pareto (smaller is better,
learnable from the features). Math lean is profit (bounty -
avg_cost), which depends on marketplace prices NOT in the features
and is anti-correlated with size (the smallest math candidate, a
much-used banked macro, has the lowest profit). A net that learns
"smaller = better" from code is systematically wrong on math macro.
The combined prediction is null because the average pairs a
competent head with an anti-correlated partner on each yardstick.

THE UNIFIED SIGNAL: RANK. The net predicts the RANK of each
candidate within its tournament (1st, 2nd, 3rd), not the raw
yardstick value. Rank is domain-agnostic — 1st is 1st in both
domains. The per-domain ranking rule (profit for math, Pareto for
code) is applied to compute the TRUE rank, but the net's prediction
target is the rank itself, so it never learns a domain-specific
direction like "smaller = better."

HOW IT DIFFERS FROM THE ORIGINAL (mechanically): the original
CrossDomainPolicy trains with a BINARY reward — 1 if the argmax pick
is the measured-best, else 0. Getting the top pick right earns a
full +2/3 advantage even if the rest of the order is wrong, so the
net is reinforced for learning the top-pick direction ("smaller =
better" for lean) without ever having to get the ordering right.
The rank variant trains with a GRADED reward — the RANK ACCURACY,
the fraction of eligible candidates whose predicted rank matches
their true rank. Getting only the top pick right but the order wrong
gives rank accuracy 1/3, advantage 0, and NO update. The net is
only reinforced when it gets the FULL ordering right (rank accuracy
1.0, advantage +2/3). The baseline stays fixed at chance (1/3):
for a random permutation of 3, the expected number of candidates in
the correct rank is 1, so expected rank accuracy is 1/3. The
REINFORCE form is unchanged (argmax action, softmax probs); only
the reward changes from binary to rank accuracy.

HONEST CAVEAT (stated before the run): rank does not remove the
feature->rank mapping conflict by itself. The net's scores still
map features to rank, and that mapping can still differ by domain
(in code lean, small size -> rank 1; in math lean, small size ->
rank 3 for profit). The domain bit (feature 8) is the only thing
that lets the net condition on the domain. Rank gives the net a
reason to use it (the full order is only right if the domain is
respected); whether it does is what the test measures. If rank does
not flip the verdict, the next candidate unified signal is
NORMALIZED IMPROVEMENT OVER THE BASE (each candidate's yardstick
value minus the base's, divided by the base's — a relative,
domain-agnostic improvement that is positive when the candidate
beats the base in EITHER domain), or GATE-PASS + RELATIVE
IMPROVEMENT (gate-pass as a bit, relative improvement as the
magnitude). Neither is built here.

REUSE: the shared 10-dim feature vector (shared_features), the
CrossDomainPolicy MLP, the CrossDomainPredictor, and the tournament
machinery are imported from cross_domain_net.py — not duplicated.
The only new pieces are the true-rank computation, the rank reward
in train(), and the tournament patch that attaches the true ranks
to the train record. The cycle is a copy of
run_cross_domain_cycle with the rank tournament substituted (the
original hardcodes CrossDomainTournament; this module documents the
copy and the two changed lines).
"""
import math
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np

from cross_domain_net import (CHANCE_ACC, CrossDomainPolicy,
                              CrossDomainPredictor, CrossDomainTournament,
                              _softmax, code_measured_best,
                              math_measured_best)
from code_complexity import dominates

# Baselines (same as cross_domain_net.py, cited — do not edit without re-measuring).
BASELINE_MATH_MULTI_NET_ACC = 0.8125
BASELINE_CODE_HEURISTIC_ACC = 1.0


# ---------------------------------------------------------------- true ranks


def _order(evals, eligible, yardstick, domain):
    """Eligible candidate indices sorted best -> worst by the domain's
    yardstick rule. Mirrors math_measured_best / code_measured_best
    (same keys, same tie-breaking: ties -> lowest index)."""
    assert domain in ("math", "code"), f"unknown domain {domain!r}"
    if yardstick == "fat":
        # Biggest wins, both domains.
        return sorted(eligible, key=lambda i: (-evals[i]["size"], i))
    if domain == "math":
        # Highest profit; ties leaner (smaller size), then fewer moves.
        return sorted(eligible, key=lambda i: (-evals[i]["profit"],
                                               evals[i]["size"],
                                               len(evals[i]["seq"]), i))
    # Code lean: Pareto-dominator first (if one exists), then lowest N.
    dom = None
    for i in eligible:
        if all(i == j or dominates(evals[i]["vector"], evals[j]["vector"])
               for j in eligible):
            dom = i
            break
    if dom is not None:
        rest = sorted([j for j in eligible if j != dom],
                      key=lambda j: (evals[j]["size"], j))
        return [dom] + rest
    return sorted(eligible, key=lambda i: (evals[i]["size"], i))


def true_ranks(evals, eligible, yardstick, domain):
    """True rank (1 = best) of each candidate. Returns a list of
    length len(evals); rank is None for ineligible candidates.
    Rank 1 is the measured-best for that yardstick (same rule)."""
    order = _order(evals, eligible, yardstick, domain)
    ranks = [None] * len(evals)
    for pos, idx in enumerate(order):
        ranks[idx] = pos + 1
    return ranks


def predicted_ranks(scores, eligible):
    """Predicted rank (1 = best) of each candidate from the policy's
    scores: sort eligible indices by score descending, ties -> lowest
    index. Returns a list of length len(scores); None for ineligible."""
    order = sorted(eligible, key=lambda i: (-scores[i], i))
    ranks = [None] * len(scores)
    for pos, idx in enumerate(order):
        ranks[idx] = pos + 1
    return ranks


def rank_accuracy(predicted, true, eligible):
    """Fraction of eligible candidates whose predicted rank matches
    their true rank. Chance (random permutation of 3) is 1/3."""
    if not eligible:
        return None
    correct = sum(1 for i in eligible if predicted[i] == true[i])
    return correct / len(eligible)


# ---------------------------------------------------------------- rank policy


class RankCrossDomainPolicy(CrossDomainPolicy):
    """CrossDomainPolicy trained on RANK accuracy instead of the
    binary argmax reward. Same MLP (11-dim input, hidden 16 tanh,
    two output heads sharing the hidden layer), same REINFORCE form
    (argmax action, softmax probs, baseline fixed at chance 1/3).
    The only change is the reward: rank accuracy (fraction of
    eligible candidates whose predicted rank matches their true rank)
    instead of 1/0 for the top pick. The train record must carry
    'true_rank_fat', 'true_rank_lean', and 'eligible' (attached by
    RankCrossDomainTournament)."""

    def train(self, records):
        """records: as in CrossDomainPolicy.train, PLUS 'true_rank_fat',
        'true_rank_lean' (lists of ranks per candidate index, None for
        ineligible) and 'eligible' (list of eligible indices). Two
        REINFORCE updates per record — one per yardstick bit. Returns
        {n, mean_reward} (mean rank accuracy over both updates)."""
        if not records:
            return {"n": 0, "mean_reward": None}
        rewards = []
        for rec in records:
            feats = rec["features"]
            eligible = rec.get("eligible")
            if eligible is None:
                eligible = [0, 1, 2]
            true_ranks_by_yb = {0: rec["true_rank_fat"],
                                1: rec["true_rank_lean"]}
            for yb, true_rank in true_ranks_by_yb.items():
                x = np.asarray([list(f) + [float(yb)] for f in feats],
                               dtype=float)
                scores, h = self._forward(x, yb)
                probs = _softmax(scores)
                action = int(np.argmax(scores))  # predicted rank 1
                pred_rank = predicted_ranks([float(v) for v in scores],
                                            eligible)
                reward = rank_accuracy(pred_rank, true_rank, eligible)
                if reward is None:
                    continue
                rewards.append(reward)
                advantage = reward - CHANCE_ACC  # baseline FIXED at chance
                self.n_train[yb] += 1
                self.reward_sum[yb] += reward
                if advantage == 0.0:
                    continue
                # Same REINFORCE gradient as the parent: the argmax
                # action is reinforced in proportion to the RANK
                # accuracy advantage, so the net only gets a positive
                # update when the full ordering is right.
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
                "mean_reward": float(np.mean(rewards)) if rewards else None}


# ---------------------------------------------------------------- rank tournament


class RankCrossDomainTournament(CrossDomainTournament):
    """CrossDomainTournament that attaches the TRUE RANKS to the train
    record, so the rank policy can train on rank accuracy. The
    tournament logic (prediction, combined average, synergy bonus,
    winner, measured-best, accuracies) is inherited unchanged — only
    the train record gains 'true_rank_fat', 'true_rank_lean', and
    'eligible'."""

    def run(self, base, candidates, yardstick, label=""):
        res = super().run(base, candidates, yardstick, label)
        if res["train_record"] is not None:
            evals = res["evals"]
            eligible = res["eligible"]
            res["train_record"]["true_rank_fat"] = true_ranks(
                evals, eligible, "fat", self.domain)
            res["train_record"]["true_rank_lean"] = true_ranks(
                evals, eligible, "lean", self.domain)
            res["train_record"]["eligible"] = list(eligible)
        return res


# ---------------------------------------------------------------- cycle
# A copy of cross_domain_net.run_cross_domain_cycle with the rank
# tournament substituted. The original hardcodes CrossDomainTournament
# (two instantiations, math and code); those are the ONLY two lines
# changed here. Everything else — candidate generation, scorers,
# stall guards, training calls, record shape — is identical, so the
# rank run is directly comparable to the original run.


def run_cross_domain_unified_cycle(policy_micro, policy_macro, probes,
                                   rng_math, rng_code, rounds=4,
                                   label="cycle", clean="C1",
                                   family="mixed", seed=11, train=True,
                                   train_domains=None, bank=None):
    """Interleaved fat-then-lean cycle with the SAME two rank-trained
    nets across domains. Identical to run_cross_domain_cycle except
    the tournaments are RankCrossDomainTournament (true ranks attached
    to the train records) and the policies are RankCrossDomainPolicy
    (trained on rank accuracy). Returns per-round, per-domain records
    in the same shape as the original."""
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
    # CHANGED (1 of 2): rank tournament, not the original.
    math_tourney = RankCrossDomainTournament(
        math_pred_micro, math_pred_macro, math_evaluate,
        math_measured_best, "math")

    if train_domains is None:
        train_domains = {"math", "code"}
    code_pred_micro = CrossDomainPredictor(policy_micro, "code")
    code_pred_macro = CrossDomainPredictor(policy_macro, "code")

    def code_evaluate(cand, base, yardstick, label=""):
        return evaluate_code_candidate(cand, base, label=label)

    # CHANGED (2 of 2): rank tournament, not the original.
    code_tourney = RankCrossDomainTournament(
        code_pred_micro, code_pred_macro, code_evaluate,
        code_measured_best, "code")

    math_base = tuple(SEED_M0)
    code_base, _ = generate_challenge(clean, family, seed)
    records = []
    for rno in range(1, rounds + 1):
        # ---- MATH round ----
        micros, micro_gen = micro_candidates_guarded(
            math_base, DONOR_D0, rng_math, k=3, probes=probes)
        if len(micros) < 3:
            raise RuntimeError(f"math round {rno}: only {len(micros)} micro candidates")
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
        })
        code_base = c_lean_champ
    return records
