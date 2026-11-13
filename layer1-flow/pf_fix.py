#!/usr/bin/env python3
"""pf_fix: ablation framework + fixes for Issues 1 and 2 (math lean head,
zero-shot math). NEW FILE; imports the shipped modules unchanged.

Three independent knobs, so each hypothesis from the brief can be tested
alone:

  route     'avg' (shipped: combined = mean of Net_micro and Net_macro scores
            + 0.10 synergy bonus)  |  'own' (only the net that belongs to the
            tournament type scores: Net_micro on fat, Net_macro on lean; no
            synergy bonus). Tests "is one bad head dragging the average down".

  learner   'reinforce' (shipped: reward 1 if the GREEDY pick is the measured
            best, advantage reward-1/3)  |  'ce' (listwise softmax cross-
            entropy over the ELIGIBLE candidates, target = the measured best).
            Same binary target, same records, same MLP; the label is used
            directly instead of being thrown away when the greedy pick is wrong.

  features  'full17' (shipped 16 features + yardstick bit)  |  'base11' (price
            features masked to zero inside the policy: the old 10 + yardstick).
            Tests "does the net see / need the price features".

The cycle is a copy of run_cross_domain_pricefeat_cycle with the tournament
class and the math-lean target injectable (the copy pattern every prior
module in this line uses; the shipped file is untouched).
"""
import sys, os, random
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np

from cross_domain_net import (CHANCE_ACC, CrossDomainTournament, _softmax,
                              code_measured_best, math_measured_best)
from cross_domain_pricefeat import (N_PRICE_FEATURES, PRICEFEAT_POLICY_INPUT_DIM,
                                    PriceFeatCrossDomainPolicy, PriceFeatPredictor,
                                    price_usage_features)

N_BASE_IN = 11   # 10 base features + yardstick bit; indices 0..9 base, 10 = yardstick? see below
# Input layout seen by the MLP: x = [16 features] + [yardstick bit]. Features 10..15 are
# the price/usage block. Mask keeps indices 0..9 and 16 for 'base11'.
BASE11_MASK = np.array([1.0] * 10 + [0.0] * 6 + [1.0])
FULL17_MASK = np.ones(17)


# ------------------------------------------------------------------ policy
class AblationPolicy(PriceFeatCrossDomainPolicy):
    """PriceFeatCrossDomainPolicy with (a) an input mask and (b) a switchable
    learner. learner='reinforce' calls the parent's train unchanged (on masked
    inputs); learner='ce' trains with softmax cross-entropy on the measured best
    among the eligible candidates, `epochs` passes per record."""

    def __init__(self, seed=0, hidden=16, lr=0.1, input_dim=PRICEFEAT_POLICY_INPUT_DIM,
                 learner="reinforce", features="full17", epochs=1):
        super().__init__(seed=seed, hidden=hidden, lr=lr, input_dim=input_dim)
        assert learner in ("reinforce", "ce") and features in ("full17", "base11")
        self.learner = learner
        self.features = features
        self.epochs = epochs
        self.mask = BASE11_MASK.copy() if features == "base11" else FULL17_MASK.copy()

    def _forward(self, x, yardstick):
        return super()._forward(x * self.mask, yardstick)

    def train(self, records):
        if self.learner == "reinforce":
            return self._train_reinforce_masked(records)
        return self._train_ce(records)

    def _train_reinforce_masked(self, records):
        # parent's rule, applied to masked inputs: temporarily wrap the features.
        masked = []
        for rec in records:
            r2 = dict(rec)
            r2["features"] = [list(np.asarray(f, float) * self.mask[:len(f)]) for f in rec["features"]]
            masked.append(r2)
        # parent appends the yardstick bit itself; mask on bit is 1 for both layouts
        return super().train(masked)

    def _train_ce(self, records):
        if not records:
            return {"n": 0, "mean_reward": None}
        hits = []
        for rec in records:
            feats = rec["features"]
            elig = rec.get("eligible")
            targets = {0: rec["measured_best_fat"], 1: rec["measured_best_lean"]}
            for yb, target in targets.items():
                if target is None:
                    continue
                x = np.asarray([list(f) + [float(yb)] for f in feats], float) * self.mask
                el = list(elig) if elig else list(range(len(feats)))
                if target not in el:
                    el = sorted(set(el) | {target})
                for _ in range(self.epochs):
                    scores, h = self._forward_raw(x, yb)
                    z = np.full(len(feats), -1e9); z[el] = scores[el]
                    z = z - z.max(); p = np.exp(z); p /= p.sum()
                    if _ == 0:
                        action = int(max(el, key=lambda i: (scores[i], -i)))
                        hit = 1.0 if action == target else 0.0
                        hits.append(hit)
                        self.n_train[yb] += 1; self.reward_sum[yb] += hit
                    ds = p.copy(); ds[target] -= 1.0
                    ds[[i for i in range(len(feats)) if i not in el]] = 0.0
                    W2 = self.W2_fat if yb == 0 else self.W2_lean
                    dW2 = h.T @ ds; db2 = np.array([ds.sum()])
                    dh_pre = np.outer(ds, W2) * (1.0 - h * h)
                    dW1 = x.T @ dh_pre; db1 = dh_pre.sum(0)
                    self.W1 -= self.lr * dW1; self.b1 -= self.lr * db1
                    if yb == 0:
                        self.W2_fat -= self.lr * dW2; self.b2_fat -= self.lr * db2
                    else:
                        self.W2_lean -= self.lr * dW2; self.b2_lean -= self.lr * db2
        return {"n": len(records), "mean_reward": float(np.mean(hits)) if hits else None}

    def _forward_raw(self, xm, yardstick):
        """forward on an already-masked input (training path)."""
        h = np.tanh(xm @ self.W1 + self.b1)
        W2, b2 = (self.W2_fat, self.b2_fat) if yardstick == 0 else (self.W2_lean, self.b2_lean)
        return h @ W2 + b2[0], h


# ------------------------------------------------------------------ tournament
class RouteTournament(CrossDomainTournament):
    """CrossDomainTournament + (1) 'eligible' carried into the train record
    (the CE learner needs the mask) and (2) route='own': the winner is the
    best eligible by the OWN net's head only (micro net on fat, macro net on
    lean), no synergy bonus. route='avg' leaves the shipped result untouched.
    Evaluation is not re-run: the winner/accuracy are recomputed from the
    returned predictions."""

    def __init__(self, *a, route="avg", target_override=None, **kw):
        super().__init__(*a, **kw)
        assert route in ("avg", "own")
        self.route = route
        self.target_override = target_override   # fn(evals, eligible, yardstick)->idx or None

    def run(self, base, candidates, yardstick, label=""):
        res = super().run(base, candidates, yardstick, label)
        el = res["eligible"]
        if self.target_override is not None and el:
            mb = self.target_override(res["evals"], el, yardstick)
            res["measured_best_idx"] = mb
        if self.route == "own" and el:
            own = "pred_fat_micro" if yardstick == "fat" else "pred_lean_macro"
            sc = res[own]
            w = max(el, key=lambda i: (sc[i], -i))
            res["winner_idx"] = w
            res["winner"] = candidates[w]
            res["agreement"] = False
            res["synergy_bonus_applied"] = False
            res["accuracy"] = 1.0 if w == res["measured_best_idx"] else 0.0
        elif el and self.target_override is not None:
            res["accuracy"] = 1.0 if res["winner_idx"] == res["measured_best_idx"] else 0.0
        if el and self.target_override is not None:
            top_mi, top_ma = res["top_micro"], res["top_macro"]
            res["accuracy_micro"] = 1.0 if top_mi == res["measured_best_idx"] else 0.0
            res["accuracy_macro"] = 1.0 if top_ma == res["measured_best_idx"] else 0.0
        tr = res.get("train_record")
        if tr is not None:
            tr["eligible"] = list(el)
            if self.target_override is not None:
                tr["measured_best_fat"] = self.target_override(res["evals"], el, "fat") or tr["measured_best_fat"]
                tr["measured_best_lean"] = self.target_override(res["evals"], el, "lean") or tr["measured_best_lean"]
                tr["measured_best"] = res["measured_best_idx"]
        return res


# ------------------------------------------------------------------ cycle (copy of the shipped one)
def run_pf2_cycle(policy_micro, policy_macro, probes, rng_math, rng_code, rounds=4,
                  label="cycle", clean="C1", family="mixed", seed=11, train=True,
                  train_domains=None, bank=None, route="avg", math_target=None, code_target=None):
    """Identical to run_cross_domain_pricefeat_cycle except the tournaments are
    RouteTournament(route=..., target_override=...). math_target / code_target
    are optional measured-best overrides (used only by the yardstick
    demonstration for Issue 6; None = shipped yardstick)."""
    from abc_tournament import STOCK_MACROS, macro_candidates, micro_candidates_guarded
    from abc_tournament_two_scorer import MacroScorer, Scorer
    from code_abc_tournament import (code_macro_candidates, code_micro_candidates_guarded,
                                     evaluate_code_candidate)
    from code_bloat import generate_challenge
    from macro_bank import MacroBank
    from marketplace import Marketplace
    from mutation import DONOR_D0, SEED_M0

    micro_scorer = Scorer(probes=probes, yardstick="fat", label="micro", market=Marketplace())
    macro_scorer = MacroScorer(probes=probes, label="macro")
    math_bank = MacroBank(cap=8)

    def math_evaluate(cand, base, yardstick, label=""):
        scorer = micro_scorer if yardstick == "fat" else macro_scorer
        return scorer.evaluate(cand, label=label)

    mpm = PriceFeatPredictor(policy_micro, "math"); mpM = PriceFeatPredictor(policy_macro, "math")
    math_tourney = RouteTournament(mpm, mpM, math_evaluate, math_measured_best, "math",
                                   route=route, target_override=math_target)
    if train_domains is None:
        train_domains = {"math", "code"}
    cpm = PriceFeatPredictor(policy_micro, "code"); cpM = PriceFeatPredictor(policy_macro, "code")

    def code_evaluate(cand, base, yardstick, label=""):
        return evaluate_code_candidate(cand, base, label=label)

    code_tourney = RouteTournament(cpm, cpM, code_evaluate, code_measured_best, "code",
                                   route=route, target_override=code_target)

    def wire_math(scorer):
        for p in (mpm, mpM):
            p.market = scorer.market; p.bank = math_bank; p.stock_macros = STOCK_MACROS

    def wire_code():
        for p in (cpm, cpM):
            p.market = None; p.bank = None; p.stock_macros = None

    math_base = tuple(SEED_M0)
    code_base, _ = generate_challenge(clean, family, seed)
    records = []
    for rno in range(1, rounds + 1):
        micros, micro_gen = micro_candidates_guarded(math_base, DONOR_D0, rng_math, k=3, probes=probes)
        if len(micros) < 3:
            raise RuntimeError(f"math round {rno}: only {len(micros)} micro candidates")
        wire_math(micro_scorer)
        m_micro = math_tourney.run(math_base, micros, "fat", label=f"{label}-s{seed}-r{rno}-math-micro")
        m_micro["generation"] = micro_gen
        fat_champ = m_micro["winner"] if m_micro["winner"] is not None else math_base
        fat_eval = micro_scorer.evaluate(fat_champ, label=f"{label}-s{seed}-r{rno}-math-fat", record=False)
        macros = macro_candidates(fat_champ, k=3, bank=math_bank, stock_macros=STOCK_MACROS)
        if len(macros) == 3:
            wire_math(macro_scorer)
            m_macro = math_tourney.run(fat_champ, macros, "lean", label=f"{label}-s{seed}-r{rno}-math-macro")
            lean_champ = m_macro["winner"] if m_macro["winner"] is not None else fat_champ
        else:
            m_macro = None; lean_champ = fat_champ
        lean_eval = macro_scorer.evaluate(lean_champ, label=f"{label}-s{seed}-r{rno}-math-lean", record=False)
        lean_profit = lean_avg_cost = None
        if m_macro is not None and m_macro["winner_idx"] is not None:
            lean_profit = m_macro["evals"][m_macro["winner_idx"]].get("profit")
            lean_avg_cost = m_macro["evals"][m_macro["winner_idx"]].get("avg_cost")
        if train and "math" in train_domains:
            if m_micro["train_record"] is not None:
                policy_micro.train([m_micro["train_record"]])
            if m_macro is not None and m_macro["train_record"] is not None:
                policy_macro.train([m_macro["train_record"]])
        fat_pf = price_usage_features(fat_champ, math_base, "math", market=micro_scorer.market,
                                      bank=math_bank, stock_macros=STOCK_MACROS)
        lean_pf = price_usage_features(lean_champ, fat_champ, "math", market=macro_scorer.market,
                                       bank=math_bank, stock_macros=STOCK_MACROS)
        records.append({"round": rno, "domain": "math", "seed": seed, "base_in": math_base,
                        "micro": m_micro, "fat_champ": fat_champ, "fat_eval": fat_eval,
                        "macro": m_macro, "lean_champ": lean_champ, "lean_eval": lean_eval,
                        "lean_profit": lean_profit, "lean_avg_cost": lean_avg_cost,
                        "fat_price_features": fat_pf, "lean_price_features": lean_pf})
        math_base = lean_champ
        c_micros, c_micro_gen = code_micro_candidates_guarded(code_base, rng_code, k=3)
        if len(c_micros) < 3:
            raise RuntimeError(f"code round {rno}: only {len(c_micros)} micro candidates")
        wire_code()
        c_micro = code_tourney.run(code_base, c_micros, "fat", label=f"{label}-s{seed}-r{rno}-code-micro")
        c_micro["generation"] = c_micro_gen
        c_fat_champ = c_micro["winner"] if c_micro["winner"] is not None else code_base
        c_fat_eval = evaluate_code_candidate(c_fat_champ, code_base, label=f"{label}-s{seed}-r{rno}-code-fat")
        c_macros = code_macro_candidates(c_fat_champ, k=3, bank=bank)
        c_macro = code_tourney.run(c_fat_champ, c_macros, "lean", label=f"{label}-s{seed}-r{rno}-code-macro")
        c_lean_champ = c_macro["winner"] if c_macro["winner"] is not None else c_fat_champ
        c_lean_eval = evaluate_code_candidate(c_lean_champ, c_fat_champ, label=f"{label}-s{seed}-r{rno}-code-lean")
        if train and "code" in train_domains:
            if c_micro["train_record"] is not None:
                policy_micro.train([c_micro["train_record"]])
            if c_macro["train_record"] is not None:
                policy_macro.train([c_macro["train_record"]])
        records.append({"round": rno, "domain": "code", "seed": seed, "base_in": code_base,
                        "micro": c_micro, "fat_champ": c_fat_champ, "fat_eval": c_fat_eval,
                        "macro": c_macro, "lean_champ": c_lean_champ, "lean_eval": c_lean_eval,
                        "lean_profit": None, "lean_avg_cost": None,
                        "fat_price_features": [0.0] * N_PRICE_FEATURES,
                        "lean_price_features": [0.0] * N_PRICE_FEATURES})
        code_base = c_lean_champ
    return records
