#!/usr/bin/env python3
"""ABC tournaments, layer 1 (Adrian's design, 2026-11-10).

One net controls two ABC tournaments in a fat-then-lean cycle.

Architecture (Adrian, do not change):
  - ONE net: a single EditPolicy (net_policy.py), not three. No
    minimalist/maximalist framing. The retired three-net ABC layer
    (abc_layer.py) is NOT rebuilt.
  - LAYER 1 = the mutation-function layer (the core loop). The object
    being transformed is the mutation function (an ordered move-list,
    e.g. M0 = EXPAND_POW, DISTRIBUTE, COLLECT).
  - TWO ABC tournaments in layer 1. An "ABC tournament" = three
    candidates (A, B, C) compete, and the net picks the winner.
  - MICRO tournament: the FAT yardstick. Optimizes for the BIGGEST.
    It picks the fattest champion.
  - MACRO tournament: the LEAN yardstick. Takes the fattest champion
    (the micro winner) and makes it LEAN again. It picks the leanest
    version that still works.
  - Cycle: micro (fatten) -> macro (lean) -> micro -> macro -> ...
    The net arbitrates both tournaments.

Yardsticks (concrete, measurable):
  - A candidate is a mutation function (a sequence of moves). It is
    evaluated on the 8 gate probes (PROBE_ORDER_6: SYNTH, SYNTH2,
    SYNTH3, SYNTH4, SYNTH5, E0, E1, E2) with run_design_b.test_on_all.
    A candidate must pass the gate (forward+alive on all 8) to be
    eligible to win. If none pass, the base remains champion.
  - SIZE of a candidate = len(sequence) + sum over the 8 gate probes
    of node_count(final transformed equation). Higher = fatter.
  - FAT score = SIZE. The micro tournament picks the HIGHEST size
    among the 3 (among gate-passers).
  - LEAN score = SIZE. The macro tournament picks the LOWEST size
    among the 3 (among gate-passers). The macro candidates are
    simplifications of the fattest champion (drop-one-move variants).
  - Note: dropping a move can make the TRANSFORMED probes bigger
    (e.g. dropping COLLECT leaves equations uncollected), so size is
    the sum of sequence length and transformed node counts, not
    sequence length alone. The lean yardstick measures the whole
    size, not just the move count.

The net's role ("the net controls the tournament"):
  - For each candidate, the net PREDICTS its fat/lean score BEFORE
    the candidate is evaluated on the gate, using the existing
    4-axis shape head (EditPolicy.predict_shape). The winner is the
    candidate with the best PREDICTED score, not the best measured
    score. After selection, the winner is verified on the gate.
  - Prediction derivation (documented choice, uses the existing head,
    no new head): the head returns mean grades 1..10 on A (bounty),
    B (transfer), C (shape), D (shrink).
      predicted_fat  = mean_A + mean_C   (a fatter candidate earns
        more bounty and shows more distinct forms; range 2..20)
      predicted_lean = mean_D + mean_A   (a leaner candidate shrinks
        more while preserving bounty; range 2..20)
  - Prediction honesty: the prediction is built from the candidate's
    own SEQUENCE structure (its moves, shape descriptors, edit rows)
    plus the tournament BASE's measured performance context (the
    base's 19-cell learn vector and 24-cell shared grid). The
    candidate is NEVER evaluated on the gate before prediction, so
    the net cannot peek at the candidate's measured score. The base
    is the current champion, already evaluated in an earlier round.
  - Training: after each tournament the head is trained on the
    actual outcomes (EditPolicy.update_shape + observe_round), the
    same mechanism as run_net_engine.py. The actual 4-axis
    distribution is built from measured outcomes (see
    actual_distribution). The net is rewarded for prediction
    accuracy: accuracy = 1.0 when the net's top-predicted candidate
    is also the measured-best eligible candidate, else 0.0.

Constraints:
  - Do NOT modify moves.py, run_marketplace.py, net_policy.py,
    run_net_engine.py, or any existing file. Reuse via import.
  - Do NOT add new moves to the vocabulary (existing VOCAB, 40).
  - The gate is forward+alive on all 8 probes. Do not change it.
  - Deterministic runs use PYTHONHASHSEED=0.
"""
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from expr import node_count
from macro_bank import MacroBank
from mutation import MutationFunction, generate_batch, SEED_M0, DONOR_D0
from net_policy import EditPolicy, build_pstate
from net_tokens import TokenBook
from run_design_b import (PROBE_ORDER, PROBE_ORDER_6, PROBE_TEST_SEEDS,
                          build_probes, test_on_all)

import run_net_engine as _RNE  # build_bloated, shared_grid, Scorer, TRAIN_*

GATE_PROBES = list(PROBE_ORDER_6)  # 8 probes: the gate
SHRINK_FULL = 0.20  # a 20% size reduction is full marks (10) on D; single-move drops shrink ~3-10%


# ------------------------------------------------------------------ evaluation
def evaluate_candidate(seq, probes, label="cand"):
    """Evaluate a mutation-function sequence on the 8 gate probes.

    Returns a dict: seq (tuple), gate_pass (bool, all 8 probes
    forward+alive), total_bounty_6, total_distinct, size
    (len(seq) + summed final node counts over the 8 gate probes),
    final_nodes (per-probe final node count), per_probe (test_on_all).
    """
    seq = tuple(seq)
    variant = MutationFunction(seq=seq, label=label)
    res = test_on_all(variant, probes)
    final_nodes = {}
    for pname in GATE_PROBES:
        tr = variant.apply(probes[pname], random.Random(PROBE_TEST_SEEDS[pname]))
        final_nodes[pname] = int(node_count(tr["states"][-1]))
    size = len(seq) + sum(final_nodes.values())
    return {
        "seq": seq,
        "label": label,
        "gate_pass": bool(res["gate_pass_6"]),
        "total_bounty_6": float(res["total_bounty_6"]),
        "total_distinct": int(res["total_distinct"]),
        "size": int(size),
        "final_nodes": final_nodes,
        "per_probe": res["per_probe"],
    }


def size_of(seq, probes):
    """SIZE of a candidate = len(seq) + summed final node counts over
    the 8 gate probes. Higher = fatter."""
    return evaluate_candidate(seq, probes)["size"]


def actual_distribution(eval_result, base_size):
    """Build the actual 4-axis distribution (1..10 per axis) from a
    measured candidate evaluation, for training the net's shape head.
    Axes: A bounty, B transfer (neutral 5.5: the tournament does not
    measure transfer), C shape (distinct forms), D shrink (relative
    to the tournament base size; a 20% reduction is full marks)."""
    bounty = eval_result["total_bounty_6"]
    distinct = eval_result["total_distinct"]
    size = eval_result["size"]
    shrink = (base_size - size) / base_size if base_size > 0 else 0.0
    mean = [
        1.0 + 9.0 * min(1.0, bounty / 4.0),                      # A: bounty / 4.0 max
        5.5,                                                      # B: neutral
        1.0 + 9.0 * min(1.0, distinct / 40.0),                    # C: distinct / 40
        1.0 + 9.0 * min(1.0, max(0.0, shrink) / SHRINK_FULL),     # D: shrink / 0.20
    ]
    mean = [float(min(10.0, max(1.0, m))) for m in mean]
    return {"mean_vector": mean, "spread_vector": [1.15] * 4, "n_units": 1}


# ------------------------------------------------------------------ the one net
class TournamentPredictor:
    """Wraps a single EditPolicy. Predicts fat/lean for candidates via
    the existing 4-axis shape head, and trains the head on actual
    outcomes (update_shape + observe_round, as in run_net_engine.py).

    Prediction context: the tournament BASE's measured performance
    (its 19-cell learn vector from the Scorer, and its 24-cell shared
    grid). The candidate contributes only its own sequence structure.
    The candidate is never evaluated before prediction.
    """

    def __init__(self, policy, probes, book=None, bank=None, scorer=None):
        self.policy = policy
        self.probes = probes
        self.book = book if book is not None else TokenBook()
        self.bank = bank if bank is not None else MacroBank(cap=8)
        self.bloated = _RNE.build_bloated(probes)
        self.scorer = scorer  # Scorer (run_net_engine) for the base's 19-cell context; built lazily
        self._scorer_shapes = None

    def _get_scorer(self, seed=11):
        if self.scorer is None:
            srng = random.Random(1000 + seed)
            used = set()
            shapes = _RNE.draw_shapes_by_block(srng, _RNE.TRAIN_BLOCKS, 2, used, _RNE.TRAIN_POOL)
            self.scorer = _RNE.Scorer(shapes, self.probes)
        return self.scorer

    def base_context(self, base_seq):
        """The tournament base's measured context: 19-cell learn vector
        (gate pass + family rates) and 24-cell shared grid."""
        scorer = self._get_scorer()
        cells18 = scorer.info(tuple(base_seq))["cells"]
        shared = _RNE.shared_grid(tuple(base_seq), self.probes, self.bloated)
        return cells18, shared

    def predict(self, seq, base_seq, base_context=None):
        """Predict fat/lean for one candidate, BEFORE it is evaluated.
        Returns dict with pred_fat, pred_lean, mean_vector, pstate."""
        if base_context is None:
            base_context = self.base_context(base_seq)
        cells18, shared = base_context
        ps = build_pstate(tuple(seq), cells18, self.bank, self.probes,
                          self.book, engine_id="B", shared=shared)
        pred = self.policy.predict_shape(ps)
        mv = pred["mean_vector"]  # [A bounty, B transfer, C shape, D shrink]
        return {
            "pred_fat": float(mv[0] + mv[2]),
            "pred_lean": float(mv[3] + mv[0]),
            "mean_vector": [float(v) for v in mv],
            "pstate": ps,
        }

    def train(self, train_records, round_actual=None):
        """Train the shape head on actual outcomes.
        train_records: list of (pstate, actual_dist). round_actual: the
        pooled actual distribution for observe_round (optional)."""
        groups = [(ps, None, ad) for ps, ad in train_records if ad.get("n_units", 0) > 0]
        out = {}
        if groups:
            out = self.policy.update_shape(groups, steps=4)
        if round_actual is not None and round_actual.get("n_units", 0) > 0:
            self.policy.observe_round(round_actual)
        return out


class StubPredictor:
    """Deterministic predictor for tests: returns caller-supplied
    pred_fat / pred_lean per candidate index. Proves the tournament
    selection follows predictions, not measurement or chance."""

    def __init__(self, pred_fat, pred_lean=None):
        self.pred_fat = list(pred_fat)
        self.pred_lean = list(pred_lean) if pred_lean is not None else list(pred_fat)
        self._i = 0

    def reset(self):
        """Called by the tournament at the start of each run so the
        per-candidate index restarts (one stub may serve many runs)."""
        self._i = 0

    def predict(self, seq, base_seq, base_context=None):
        idx = getattr(self, "_i", 0)
        self._i = idx + 1
        return {
            "pred_fat": float(self.pred_fat[idx]),
            "pred_lean": float(self.pred_lean[idx]),
            "mean_vector": [5.5, 5.5, 5.5, 5.5],
            "pstate": None,
        }

    def train(self, train_records, round_actual=None):
        return {}


# ------------------------------------------------------------------ tournaments
class ABCTournament:
    """One ABC tournament: three candidates compete, the net picks the
    winner. yardstick 'fat' picks the highest PREDICTED fat;
    'lean' picks the highest PREDICTED lean. Only gate-passers are
    eligible. If none pass, the base remains champion (winner None)."""

    def __init__(self, predictor, probes):
        self.predictor = predictor
        self.probes = probes

    def run(self, base_seq, candidates, yardstick, label=""):
        assert yardstick in ("fat", "lean")
        assert len(candidates) == 3, "an ABC tournament has exactly 3 candidates"
        base_seq = tuple(base_seq)
        cands = [tuple(c) for c in candidates]
        key = "pred_fat" if yardstick == "fat" else "pred_lean"
        # 1. The net predicts BEFORE any candidate is evaluated.
        reset = getattr(self.predictor, "reset", None)
        if callable(reset):
            reset()
        base_context = None
        if hasattr(self.predictor, "base_context"):
            base_context = self.predictor.base_context(base_seq)
        preds = [self.predictor.predict(c, base_seq, base_context) for c in cands]
        # 2. Evaluate all three (measurement, after prediction).
        evals = [evaluate_candidate(c, self.probes, label=f"{label}-{i}")
                 for i, c in enumerate(cands)]
        # 3. Eligibility: gate-passers only.
        eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
        # 4. Winner: best PREDICTED score among the eligible (ties -> lowest index).
        winner_idx = None
        if eligible:
            winner_idx = max(eligible, key=lambda i: (preds[i][key], -i))
        # 5. Prediction accuracy: 1.0 if the net's winner is also the
        #    measured-best eligible candidate, else 0.0.
        measured_best_idx = None
        accuracy = None
        if eligible:
            if yardstick == "fat":
                measured_best_idx = max(eligible, key=lambda i: (evals[i]["size"], -i))
            else:
                measured_best_idx = min(eligible, key=lambda i: (evals[i]["size"], -i))
            accuracy = 1.0 if winner_idx == measured_best_idx else 0.0
        # 6. Training records (pstate + actual distribution per candidate).
        # Only built when the predictor supplies real pstates (the stub
        # predictor returns pstate None, so no training records).
        train_records = []
        if any(p.get("pstate") is not None for p in preds):
            base_size = size_of(base_seq, self.probes)
            for p, e in zip(preds, evals):
                ps = p.get("pstate")
                if ps is not None:
                    train_records.append((ps, actual_distribution(e, base_size)))
        return {
            "label": label,
            "yardstick": yardstick,
            "base_seq": base_seq,
            "candidates": cands,
            "pred_fat": [p["pred_fat"] for p in preds],
            "pred_lean": [p["pred_lean"] for p in preds],
            "evals": evals,
            "eligible": eligible,
            "winner_idx": winner_idx,
            "winner_seq": cands[winner_idx] if winner_idx is not None else None,
            "measured_best_idx": measured_best_idx,
            "accuracy": accuracy,
            "train_records": train_records,
        }


def micro_candidates(base_seq, donor_seq, rng, k=3):
    """Three micro candidates: small mutations of the base via the
    loop's own generate_batch (point edit / crossover / macro insert).
    Retries until k distinct candidates are found."""
    base_seq = tuple(base_seq)
    out = []
    seen = {base_seq}
    for _ in range(12):
        if len(out) >= k:
            break
        for v in generate_batch(base_seq, donor_seq, rng, k, "base"):
            s = tuple(v.seq)
            if s not in seen:
                seen.add(s)
                out.append(s)
            if len(out) >= k:
                break
    return out[:k]


def macro_candidates(fat_seq, k=3):
    """Three macro candidates: simplifications of the fattest champion,
    each dropping one move (drop-one). The leanest gate-passer among
    them is the macro winner. Drop positions are ordered last, first,
    middle, then the rest, so the most natural lean (undoing the most
    recent addition) is always among the three. Returns fewer than k
    if the sequence is too short to drop from (length 1 has no
    drop-one)."""
    fat_seq = tuple(fat_seq)
    out = []
    if len(fat_seq) < 2:
        return out
    order = [len(fat_seq) - 1, 0, len(fat_seq) // 2]
    order += [i for i in range(len(fat_seq)) if i not in order]
    for i in order:
        cand = fat_seq[:i] + fat_seq[i + 1:]
        if cand and cand != fat_seq and cand not in out:
            out.append(cand)
        if len(out) >= k:
            break
    # Pad with drop-two variants if the sequence is short.
    if len(out) < k and len(fat_seq) >= 3:
        for i in range(len(fat_seq)):
            for j in range(i + 1, len(fat_seq)):
                cand = tuple(x for t, x in enumerate(fat_seq) if t not in (i, j))
                if cand and cand != fat_seq and cand not in out:
                    out.append(cand)
                if len(out) >= k:
                    break
            if len(out) >= k:
                break
    return out[:k]


# ------------------------------------------------------------------ the cycle
def run_fat_lean_cycle(base_seq, predictor, probes, donor_seq, rng,
                       rounds=4, label="cycle"):
    """One fat-then-lean cycle: each round runs a micro tournament
    (fat yardstick, picks the fattest champion) then a macro
    tournament (lean yardstick, takes the fattest champion and makes
    it lean). The next round starts from the lean champion.
    Returns a list of per-round records."""
    base = tuple(base_seq)
    tournament = ABCTournament(predictor, probes)
    records = []
    for rno in range(1, rounds + 1):
        # MICRO: fatten.
        micros = micro_candidates(base, donor_seq, rng, k=3)
        if len(micros) < 3:
            raise RuntimeError(f"round {rno}: only {len(micros)} micro candidates")
        micro = tournament.run(base, micros, "fat", label=f"{label}-r{rno}-micro")
        fat_champ = micro["winner_seq"] if micro["winner_seq"] is not None else base
        fat_eval = evaluate_candidate(fat_champ, probes, label=f"{label}-r{rno}-fat")
        # MACRO: lean the fattest champion.
        macros = macro_candidates(fat_champ, k=3)
        if len(macros) == 3:
            macro = tournament.run(fat_champ, macros, "lean", label=f"{label}-r{rno}-macro")
            lean_champ = macro["winner_seq"] if macro["winner_seq"] is not None else fat_champ
        else:
            macro = None
            lean_champ = fat_champ
        lean_eval = evaluate_candidate(lean_champ, probes, label=f"{label}-r{rno}-lean")
        # Train the net on this round's actuals.
        train_records = list(micro["train_records"])
        if macro is not None:
            train_records.extend(macro["train_records"])
        if hasattr(predictor, "train") and train_records:
            pooled = _pooled_actual([e for e in micro["evals"]] +
                                    ([e for e in macro["evals"]] if macro else []),
                                    fat_eval["size"])
            predictor.train(train_records, round_actual=pooled)
        records.append({
            "round": rno,
            "base_in": base,
            "micro": micro,
            "fat_champ": fat_champ,
            "fat_eval": fat_eval,
            "macro": macro,
            "lean_champ": lean_champ,
            "lean_eval": lean_eval,
        })
        base = lean_champ
    return records


def _pooled_actual(evals, base_size):
    """Pooled actual 4-axis distribution over a list of evaluations
    (mean of the per-candidate actuals), for observe_round."""
    if not evals:
        return {"mean_vector": [5.5] * 4, "spread_vector": [1.15] * 4, "n_units": 0}
    vecs = [actual_distribution(e, base_size)["mean_vector"] for e in evals]
    mean = [float(np.mean([v[i] for v in vecs])) for i in range(4)]
    return {"mean_vector": mean, "spread_vector": [1.15] * 4, "n_units": len(evals)}
