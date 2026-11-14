#!/usr/bin/env python3
"""cross_domain_net: one net per tournament type, across domains
(Adrian's directive, 2026-11-10: designate ALL micros under
Net_micro and ALL macros under Net_macro, and test whether the
cross-domain synergy is real or null).

Two nets, Net_micro and Net_macro. Net_micro controls BOTH micro
tournaments (math micro, fat yardstick, biggest sequence; code micro,
fat yardstick, biggest program N). Net_macro controls BOTH macro
tournaments (math macro, lean yardstick, profit; code macro, lean
yardstick, Pareto on N/L/B/D). Each engine keeps its own yardstick;
the nets bridge domains — the roadmap's "the NET bridges domains
itself".

WHY NOT EditPolicy: the math net (net_policy.EditPolicy) is bound
to math PStates — its state_features needs a MOVE SEQUENCE, a
TokenBook, a MacroBank, and math probes (build_pstate, engine_id).
A code program is an EXPRESSION TREE, not a move sequence; there is
no sequence to build a pstate from. So the cross-domain head is a
small numpy MLP on the SHARED FEATURE VECTOR (below), trained with
the SAME rule the math net uses: REINFORCE on prediction accuracy
(reward 1 if the net's pick is the measured-best, else 0, minus a
running baseline). This is a deliberate, documented deviation from
reusing the EditPolicy class literally; the training rule and the
two-net architecture are preserved.

SHARED FEATURE VECTOR (10 dims, fixed length, pre-evaluation only —
nothing in it requires running the candidate, so the net predicts
before measurement, as the tournament requires):
  0  log_size         log1p(size) — math: len(seq); code: N
  1  log_base_size    log1p(base size)
  2  size_ratio       size / base size
  3  log_complexity   log1p(complexity) — math: # distinct move
                      types; code: L+B
  4  complexity_ratio complexity / base complexity
  5  log_depth        log1p(depth) — math: len(seq) (sequence length
                      is the depth proxy); code: D (tree depth)
  6  log_branch       log1p(branch) — math: # macro moves in seq;
                      code: B (IfPos count)
  7  log_bind         log1p(bind) — math: # restructuring singles
                      {DISTRIBUTE, FACTOR, COLLECT, EXPAND_POW};
                      code: L (Let count)
  8  domain           0.0 math, 1.0 code (the net MAY specialize;
                      the transfer test measures whether it must)
  9  expansion        1.0 if size > base size else 0.0
The yardstick bit (0 fat / 1 lean) is appended at scoring time, so
the policy input is 11 dims. The net learns ONE ranking function
per yardstick direction, shared across domains: for fat, bigger
scores higher; for lean, smaller/dominant scores higher.

PREDICTION TASK (why learning has signal here, unlike the code
fixed heuristic): the net predicts WHICH of the 3 candidates will
be the measured-best, from the shared features only. The code fixed
heuristic reads the yardstick directly (N for fat, sum for lean) and
is already 1.0 — it has nothing to learn. The learning net starts
near chance (1/3, random weights) and must LEARN the mapping from
shared features to the yardstick ranking. The same mapping applies
in both domains (bigger wins fat; smaller/dominant wins lean), so a
net trained on math can in principle apply it to code — that is the
transfer hypothesis being tested. One genuine source of signal the
scalar heuristic misses: the code macro measured-best is the
Pareto-dominant candidate if one exists, else lowest N. The scalar
proxy -(N+L+B+D) agrees with dominance when a dominator exists
(a dominator has the lowest sum), but can disagree with lowest-N
when no candidate dominates. The learning net can in principle learn
that distinction from the features.

SYNERGY: as in the multi-net system — combined prediction is the
average of both nets' scores for the yardstick key; +0.10 bonus when
both nets' top-ranked ELIGIBLE candidate is the same candidate.

TRAINING FIX (2026-11-10): each net trains ONLY on its own
tournament type's records (Net_micro on micro, Net_macro on macro),
but the train record carries BOTH measured-bests — the fat ranking
and the lean ranking of the same 3 candidates, both computable from
the evals (math: size and profit are both in every eval; code: the
vector gives both the size ranking and the Pareto ranking). Each net
therefore trains BOTH heads (fat and lean) from its own tournament
type's records. This matters because the tournament averages both
nets' scores for EITHER yardstick: if Net_macro only ever trained
its lean head, its fat predictions would be answers to an input bit
(yardstick 0) it had never been trained on — out-of-distribution
noise that drags the combined prediction wrong (observed before the
fix: code micro 0.0 and math macro 0.0 across 8 rounds, worse than
chance). The fix keeps the brief's per-type training while giving
both heads signal.

STALL GUARDS: the math micro uses micro_candidates_guarded
(Claude, 2026-11-10); the code micro uses
code_micro_candidates_guarded. The gates are unchanged (math:
forward+alive on the 8 probes; code: behavior_ok + scope_ok).

TRANSFER CHECK (the question): pooled (both domains) vs math-only
vs code-only training, plus zero-shot evaluation (a math-trained net
on code, a code-trained net on math, no training on the target
domain). The code baseline is already at ceiling (1.0), so there is
no headroom there — transfer on code micros is unmeasurable by
accuracy and the honest verdict there is NULL BY CEILING. The
measurable transfer is on MATH (baseline 0.8125, headroom exists)
and in the zero-shot accuracies vs chance (1/3). A null is a result,
not a failure.
"""
import math
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np

from abc_tournament import (macro_candidates, micro_candidates_guarded,
                            STOCK_MACROS)
from abc_tournament_two_scorer import MacroScorer, Scorer
from code_abc_tournament import (code_macro_candidates,
                                 code_micro_candidates_guarded,
                                 evaluate_code_candidate)
from code_bloat import generate_challenge
from code_complexity import complexity_vector, dominates
from code_simplify_bank import SimplifyBank
from moves import MACROS
from mutation import DONOR_D0, SEED_M0
from run_design_b import build_probes

SYNERGY_BONUS = 0.10  # added to the agreed candidate's combined score
N_FEATURES = 10       # shared feature vector length (yardstick bit appended at scoring)
POLICY_INPUT_DIM = N_FEATURES + 1  # + yardstick bit (0 fat / 1 lean)
RESTRUCTURE_SINGLES = ("DISTRIBUTE", "FACTOR", "COLLECT", "EXPAND_POW")

FEATURE_NAMES = (
    "log_size", "log_base_size", "size_ratio", "log_complexity",
    "complexity_ratio", "log_depth", "log_branch", "log_bind",
    "domain", "expansion",
)

# Single-domain baselines (measured, cited — do not edit without re-measuring):
#   math multi-net post-stall-guard: mean acc 0.8125, per-net 0.8125/0.8125,
#   synergy 0.875 (abc_tournament_multi_net_results.json, seeds 11+22).
#   code fixed heuristic (CodePredictor): mean acc 1.0
#   (code_abc_tournament_results.json, seeds 11+22).
BASELINE_MATH_MULTI_NET_ACC = 0.8125
BASELINE_CODE_HEURISTIC_ACC = 1.0
CHANCE_ACC = 1.0 / 3.0  # 3 candidates per tournament


# ---------------------------------------------------------------- shared features


def _math_stats(seq):
    """(size, complexity, depth, branch, bind) for a math move sequence."""
    seq = tuple(seq)
    size = len(seq)
    complexity = len(set(seq))
    depth = len(seq)
    branch = sum(1 for m in seq if m in MACROS)
    bind = sum(1 for m in seq if m in RESTRUCTURE_SINGLES)
    return size, complexity, depth, branch, bind


def _code_stats(prog):
    """(size, complexity, depth, branch, bind) for a code program."""
    n, l, b, d = complexity_vector(prog)
    return n, l + b, d, b, l


def shared_features(candidate, base, domain):
    """The 10-dim shared feature vector for one candidate, in either
    domain. All features are computable from the candidate and the
    base alone, before evaluation. Returns a list of floats."""
    assert domain in ("math", "code"), f"unknown domain {domain!r}"
    if domain == "math":
        size, comp, depth, branch, bind = _math_stats(candidate)
        bsize, bcomp, _, _, _ = _math_stats(base)
        dom = 0.0
    else:
        size, comp, depth, branch, bind = _code_stats(candidate)
        bsize, bcomp, _, _, _ = _code_stats(base)
        dom = 1.0
    return [
        math.log1p(size),
        math.log1p(bsize),
        size / max(1, bsize),
        math.log1p(comp),
        comp / max(1, bcomp),
        math.log1p(depth),
        math.log1p(branch),
        math.log1p(bind),
        dom,
        1.0 if size > bsize else 0.0,
    ]


# ---------------------------------------------------------------- policy (learns)


def _softmax(z):
    z = np.asarray(z, dtype=float)
    m = np.max(z)
    e = np.exp(z - m)
    return e / np.sum(e)


class CrossDomainPolicy:
    """A small numpy MLP on the shared feature vector + yardstick bit.

    Input 11 dims (10 shared features + yardstick bit 0 fat / 1 lean),
    hidden 16 tanh, TWO output heads — one per yardstick (W2_fat,
    W2_lean) sharing the hidden layer. The two heads are load-bearing:
    fat wants "bigger scores higher" and lean wants "bigger scores
    lower", so a single output head with a 1-bit conditioner has the
    two objectives cancelling on shared weights (observed: seed 3
    stuck at fat 0.4 / lean 0.6). With separate heads the hidden
    layer learns the representation (a "size" unit the fat head
    weights positively and the lean head negatively) and each head
    learns its own ranking direction. The hidden representation is
    where cross-domain transfer lives; the heads are per-yardstick.

    Training is REINFORCE on prediction accuracy: the action is the
    policy's top pick among the 3 candidates; reward 1 if the pick is
    the measured-best else 0; advantage = reward - BASELINE, where the
    baseline is FIXED at chance (1/3) — deliberately not a running
    mean. A running-mean baseline is a deadlock here: after one wrong
    pick it collapses to 0, advantage becomes 0-0=0, no gradient
    flows, the weights freeze, and the net can never get a correct
    pick to unfreeze itself (observed: Net_macro's baseline stuck at
    0.0, both heads frozen at initialization, its fat head
    anti-correlated). With a fixed chance baseline the advantage is
    +2/3 when correct and -1/3 when wrong, so the gradient always
    flows and E[advantage]=0 for a chance policy (unbiased)."""

    def __init__(self, seed=0, hidden=16, lr=0.1):
        rs = np.random.RandomState(seed)
        self.hidden = hidden
        self.lr = lr
        self.W1 = rs.randn(POLICY_INPUT_DIM, hidden) / np.sqrt(POLICY_INPUT_DIM)
        self.b1 = np.zeros(hidden)
        self.W2_fat = rs.randn(hidden) / np.sqrt(hidden)
        self.b2_fat = np.zeros(1)
        self.W2_lean = rs.randn(hidden) / np.sqrt(hidden)
        self.b2_lean = np.zeros(1)
        self.baseline = {0: CHANCE_ACC, 1: CHANCE_ACC}  # FIXED at chance; see docstring
        self.n_train = {0: 0, 1: 0}
        self.reward_sum = {0: 0.0, 1: 0.0}

    def _hidden(self, x):
        return np.tanh(x @ self.W1 + self.b1)

    def _forward(self, x, yardstick):
        """x: (n, 11) array. Returns (scores (n,), hidden (n, hidden))
        for the given yardstick's head."""
        h = self._hidden(x)
        if yardstick == 0:
            return h @ self.W2_fat + self.b2_fat[0], h
        return h @ self.W2_lean + self.b2_lean[0], h

    def score(self, features10, yardstick):
        """Scalar score for one candidate. yardstick 0 fat / 1 lean."""
        x = np.asarray(list(features10) + [float(yardstick)], dtype=float)
        scores, _ = self._forward(x.reshape(1, -1), yardstick)
        return float(scores[0])

    def scores(self, features_list, yardstick):
        """Scores for a list of candidates (same yardstick)."""
        x = np.asarray([list(f) + [float(yardstick)] for f in features_list],
                       dtype=float)
        s, _ = self._forward(x, yardstick)
        return [float(v) for v in s]

    def train(self, records):
        """records: list of dicts {features: [f0,f1,f2] (10-dim each),
        measured_best_fat: int, measured_best_lean: int, yardstick:
        0 fat / 1 lean (the tournament's own yardstick, for logging),
        domain: str}. Two REINFORCE updates per record — one per
        yardstick bit, each against its own measured-best and its own
        baseline. Returns {n, mean_reward} (mean over both updates)."""
        if not records:
            return {"n": 0, "mean_reward": None}
        rewards = []
        for rec in records:
            feats = rec["features"]
            targets = {0: rec["measured_best_fat"],
                       1: rec["measured_best_lean"]}
            for yb, target in targets.items():
                x = np.asarray([list(f) + [float(yb)] for f in feats],
                               dtype=float)
                scores, h = self._forward(x, yb)
                probs = _softmax(scores)
                action = int(np.argmax(scores))  # ties -> lowest index
                reward = 1.0 if action == target else 0.0
                rewards.append(reward)
                advantage = reward - self.baseline[yb]  # baseline FIXED at chance
                self.n_train[yb] += 1
                self.reward_sum[yb] += reward
                # NOTE: the baseline is NOT updated (see docstring).
                # A running-mean baseline deadlocks: it collapses to
                # 0 (or 1) and the advantage vanishes, freezing the net.
                if advantage == 0.0:
                    continue
                # dL/dscores = -advantage * (onehot(action) - probs)
                dscores = advantage * probs.copy()
                dscores[action] -= advantage
                # Backprop through the yardstick's output head and the
                # shared tanh hidden layer.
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

    def snapshot(self):
        """Copies of the parameters (for independence tests)."""
        return (self.W1.copy(), self.b1.copy(),
                self.W2_fat.copy(), self.b2_fat.copy(),
                self.W2_lean.copy(), self.b2_lean.copy())

    @property
    def mean_reward(self):
        n = self.n_train[0] + self.n_train[1]
        tot = self.reward_sum[0] + self.reward_sum[1]
        return tot / n if n else None

    @property
    def n_updates(self):
        return self.n_train[0] + self.n_train[1]


# ---------------------------------------------------------------- predictor


class CrossDomainPredictor:
    """Wraps one CrossDomainPolicy for one domain. Interface mirrors
    TournamentPredictor / CodePredictor (predict / reset / train /
    base_context) so the tournament code is the same shape as the math
    and code ones. predict() returns pred_fat (yardstick bit 0) and
    pred_lean (yardstick bit 1) for one candidate; the pstate carries
    the 10-dim shared features for training."""

    def __init__(self, policy, domain):
        assert domain in ("math", "code"), f"unknown domain {domain!r}"
        self.policy = policy
        self.domain = domain

    def reset(self):
        pass

    def base_context(self, base):
        return {"domain": self.domain}

    def predict(self, candidate, base, base_context=None):
        feats = shared_features(candidate, base, self.domain)
        return {
            "pred_fat": self.policy.score(feats, 0),
            "pred_lean": self.policy.score(feats, 1),
            "mean_vector": [float(v) for v in feats],
            "pstate": {"features": feats, "domain": self.domain},
        }

    def train(self, train_records, round_actual=None):
        return self.policy.train(train_records)


class CrossDomainStubPredictor:
    """Deterministic predictor for tests: returns caller-supplied
    pred_fat / pred_lean per candidate index. Mirrors the math
    StubPredictor and the code CodeStubPredictor."""

    def __init__(self, pred_fat, pred_lean=None, domain="math"):
        self.pred_fat = list(pred_fat)
        self.pred_lean = list(pred_lean) if pred_lean is not None else list(pred_fat)
        self.domain = domain
        self._i = 0

    def reset(self):
        self._i = 0

    def base_context(self, base):
        return {"domain": self.domain}

    def predict(self, candidate, base, base_context=None):
        idx = getattr(self, "_i", 0)
        self._i = idx + 1
        feats = shared_features(candidate, base, self.domain)
        return {
            "pred_fat": float(self.pred_fat[idx]),
            "pred_lean": float(self.pred_lean[idx]),
            "mean_vector": [float(v) for v in feats],
            "pstate": {"features": feats, "domain": self.domain},
        }

    def train(self, train_records, round_actual=None):
        return {}


# ---------------------------------------------------------------- measured-best


def math_measured_best(evals, eligible, yardstick):
    """Math measured-best: fat = biggest size; lean = highest profit,
    ties leaner (smaller size), then fewer moves. Mirrors
    MultiNetTournament.run."""
    if not eligible:
        return None
    if yardstick == "fat":
        return max(eligible, key=lambda i: (evals[i]["size"], -i))
    return max(eligible, key=lambda i: (evals[i]["profit"],
                                        -evals[i]["size"],
                                        -len(evals[i]["seq"]), -i))


def code_measured_best(evals, eligible, yardstick):
    """Code measured-best: fat = biggest size (N); lean = the
    candidate that Pareto-dominates all other eligible candidates, if
    one exists; else the lowest node count N. Mirrors
    CodeABCTournament.run."""
    if not eligible:
        return None
    if yardstick == "fat":
        return max(eligible, key=lambda i: (evals[i]["size"], -i))
    dom = None
    for i in eligible:
        if all(i == j or dominates(evals[i]["vector"], evals[j]["vector"])
               for j in eligible):
            dom = i
            break
    if dom is not None:
        return dom
    return min(eligible, key=lambda i: (evals[i]["size"], i))


# ---------------------------------------------------------------- tournament


class CrossDomainTournament:
    """One ABC tournament with TWO nets (one per tournament type),
    domain-agnostic. Three candidates compete. EACH net predicts a
    score for every candidate (pred_fat and pred_lean are the same
    policy scored with yardstick bit 0 and 1). The combined score is
    the AVERAGE of the two nets' predicted scores for the yardstick
    key. If both nets' top-ranked ELIGIBLE candidate is the same
    candidate, a synergy bonus (+0.10) is added. The winner is the
    best combined score among the eligible (ties -> lowest index).
    Evaluation and measured-best are injected (math or code), so the
    same tournament runs in both domains."""

    def __init__(self, predictor_micro, predictor_macro,
                 evaluate_fn, measured_best_fn, domain):
        self.predictor_micro = predictor_micro
        self.predictor_macro = predictor_macro
        self.evaluate_fn = evaluate_fn
        self.measured_best_fn = measured_best_fn
        self.domain = domain

    def run(self, base, candidates, yardstick, label=""):
        assert yardstick in ("fat", "lean")
        assert len(candidates) == 3, "an ABC tournament has exactly 3 candidates"
        key = "pred_fat" if yardstick == "fat" else "pred_lean"
        yb = 0 if yardstick == "fat" else 1
        # 1. BOTH nets predict BEFORE any candidate is evaluated.
        for pred in (self.predictor_micro, self.predictor_macro):
            reset = getattr(pred, "reset", None)
            if callable(reset):
                reset()
        base_context = None
        if hasattr(self.predictor_micro, "base_context"):
            base_context = self.predictor_micro.base_context(base)
        preds_micro = [self.predictor_micro.predict(c, base, base_context)
                       for c in candidates]
        preds_macro = [self.predictor_macro.predict(c, base, base_context)
                       for c in candidates]
        # 2. Evaluate all three (measurement, after prediction).
        evals = [self.evaluate_fn(c, base, yardstick, label=f"{label}-{i}")
                 for i, c in enumerate(candidates)]
        # 3. Eligibility: gate-passers only.
        eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
        # 4. Combined prediction: average of the two nets' scores.
        combined = [(preds_micro[i][key] + preds_macro[i][key]) / 2.0
                    for i in range(len(candidates))]
        # 5. Synergy: both nets' top-ranked ELIGIBLE candidate agrees.
        top_micro = None
        top_macro = None
        agreement = False
        synergy_bonus_applied = False
        combined_scored = list(combined)
        if eligible:
            top_micro = max(eligible, key=lambda i: (preds_micro[i][key], -i))
            top_macro = max(eligible, key=lambda i: (preds_macro[i][key], -i))
            agreement = (top_micro == top_macro)
            if agreement:
                combined_scored[top_micro] = combined[top_micro] + SYNERGY_BONUS
                synergy_bonus_applied = True
        # 6. Winner: best combined (post-bonus) score among eligible.
        winner_idx = None
        if eligible:
            winner_idx = max(eligible, key=lambda i: (combined_scored[i], -i))
        # 7. Measured-best and accuracies.
        measured_best_idx = None
        accuracy = None
        accuracy_micro = None
        accuracy_macro = None
        if eligible:
            measured_best_idx = self.measured_best_fn(evals, eligible, yardstick)
            accuracy = 1.0 if winner_idx == measured_best_idx else 0.0
            accuracy_micro = 1.0 if top_micro == measured_best_idx else 0.0
            accuracy_macro = 1.0 if top_macro == measured_best_idx else 0.0
        # 8. Training record (one per tournament; each net trains on
        #    its own tournament type's records only, pooled across
        #    domains). The record carries BOTH measured-bests — the
        #    fat ranking and the lean ranking of the same 3 candidates
        #    — so each net trains both heads from its own tournament
        #    type's records (see the training fix in the docstring).
        #    The features come from the predictors' pstates (identical
        #    for both nets — features depend only on the candidate).
        train_record = None
        if eligible and measured_best_idx is not None:
            mb_fat = self.measured_best_fn(evals, eligible, "fat")
            mb_lean = self.measured_best_fn(evals, eligible, "lean")
            train_record = {
                "features": [p["pstate"]["features"] for p in preds_micro],
                "measured_best": measured_best_idx,
                "measured_best_fat": mb_fat,
                "measured_best_lean": mb_lean,
                "yardstick": yb,
                "domain": self.domain,
            }
        return {
            "label": label,
            "domain": self.domain,
            "yardstick": yardstick,
            "base": base,
            "candidates": list(candidates),
            "pred_fat_micro": [p["pred_fat"] for p in preds_micro],
            "pred_lean_micro": [p["pred_lean"] for p in preds_micro],
            "pred_fat_macro": [p["pred_fat"] for p in preds_macro],
            "pred_lean_macro": [p["pred_lean"] for p in preds_macro],
            "combined": combined,
            "combined_scored": combined_scored,
            "agreement": agreement,
            "synergy_bonus_applied": synergy_bonus_applied,
            "top_micro": top_micro,
            "top_macro": top_macro,
            "evals": evals,
            "eligible": eligible,
            "winner_idx": winner_idx,
            "winner": candidates[winner_idx] if winner_idx is not None else None,
            "measured_best_idx": measured_best_idx,
            "accuracy": accuracy,
            "accuracy_micro": accuracy_micro,
            "accuracy_macro": accuracy_macro,
            "train_record": train_record,
        }


# ---------------------------------------------------------------- cycle


def run_cross_domain_cycle(policy_micro, policy_macro, probes, rng_math,
                           rng_code, rounds=4, label="cycle",
                           clean="C1", family="mixed", seed=11,
                           train=True, train_domains=None, bank=None):
    """One interleaved fat-then-lean cycle with the SAME two nets
    across domains: each round runs a math micro -> math macro, then
    a code micro -> code macro. The lean champion becomes the next
    base in its own domain. Each net trains on ITS OWN tournament
    type's records only (Net_micro on micro records from both
    domains, Net_macro on macro records from both domains), pooled
    across domains. train=False runs the tournaments without training
    (zero-shot evaluation). train_domains (default {"math", "code"})
    restricts WHICH domains' tournaments train when train=True — the
    transfer check uses {"math"} / {"code"} to train on one domain
    only. Returns a list of per-round, per-domain records."""
    # Math setup (mirrors run_multi_net_cycle): one live Marketplace
    # per scorer; macro candidates are drop-one variants + stock
    # macros (the bank is an empty MacroBank, as in the multi-net
    # baseline — nothing banks into it during the cycle).
    from macro_bank import MacroBank
    from marketplace import Marketplace
    # Micro scorer owns its own Marketplace (as in the multi-net
    # runner); the macro scorer owns its own by default.
    micro_scorer = Scorer(probes=probes, yardstick="fat", label="micro",
                          market=Marketplace())
    macro_scorer = MacroScorer(probes=probes, label="macro")
    math_bank = MacroBank(cap=8)

    def math_evaluate(cand, base, yardstick, label=""):
        scorer = micro_scorer if yardstick == "fat" else macro_scorer
        return scorer.evaluate(cand, label=label)

    math_pred_micro = CrossDomainPredictor(policy_micro, "math")
    math_pred_macro = CrossDomainPredictor(policy_macro, "math")
    math_tourney = CrossDomainTournament(
        math_pred_micro, math_pred_macro, math_evaluate,
        math_measured_best, "math")

    # Code setup (mirrors run_code_fat_lean_cycle, minus the bank
    # recording — the bank-fill question was already answered for the
    # code tournaments; this cycle tests transfer, not banking).
    if train_domains is None:
        train_domains = {"math", "code"}
    code_pred_micro = CrossDomainPredictor(policy_micro, "code")
    code_pred_macro = CrossDomainPredictor(policy_macro, "code")

    def code_evaluate(cand, base, yardstick, label=""):
        return evaluate_code_candidate(cand, base, label=label)

    code_tourney = CrossDomainTournament(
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
