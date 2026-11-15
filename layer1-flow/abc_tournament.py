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

Marketplace hook-up (Engine A, Adrian's directive 2026-11-10):
  - The macro tournament (layer 2) runs Engine A's marketplace
    system. One live Marketplace instance per cycle (created in
    run_fat_lean_cycle, passed to the tournament). Prices move as
    macro candidates are evaluated: each candidate's moves are
    recorded (market.record), then avg_cost and profit are computed
    (profit = bounty - avg_cost, bounty from the gate evaluation).
  - Macro RANKING is by PROFIT, highest wins (Engine A's ranking).
    Ties: leaner (smaller size) first, then fewer moves. The lean
    yardstick survives as the tiebreaker; profit is the deciding
    metric. A lean candidate tends to have high profit (fewer moves
    = lower avg cost, if bounty is preserved), but profit — not
    size alone — decides the measured-best.
  - The net still controls the macro tournament: the winner is the
    eligible candidate with the best PREDICTED lean (pred_lean).
    Accuracy is 1.0 when the net's winner is also the measured-best
    (by profit). The micro tournament is UNCHANGED (fat yardstick,
    biggest wins; no marketplace).
  - Macro candidates come from the macro bank (Engine A macro phase):
    drop-one variants of the fattest champion (the lean mechanism)
    PLUS single banked macros (stock + banked, one macro item each).
    The tournament takes 2 drop-one + 1 banked macro when a banked
    macro is available, else 3 drop-one.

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
from marketplace import Marketplace
from moves import VOCAB, MACROS
from mutation import MutationFunction, generate_batch, SEED_M0, DONOR_D0
from net_policy import EditPolicy, build_pstate
from net_tokens import TokenBook
from run_design_b import (PROBE_ORDER, PROBE_ORDER_6, PROBE_TEST_SEEDS,
                          build_probes, test_on_all)

GATE_PROBES = list(PROBE_ORDER_6)  # 8 probes: the gate
SHRINK_FULL = 0.20  # a 20% size reduction is full marks (10) on D; single-move drops shrink ~3-10%


# ------------------------------------------------------------------ evaluation
_EVAL_CACHE = {}          # SPEED: evaluate_candidate is a pure function of (seq, probes)
_EVAL_CACHE_MAX = 400000


def macros_sig():
    """Cache-key stamp: macro definitions are the one global the result
    depends on that other experiments mutate at runtime."""
    return tuple((k, tuple(v)) for k, v in MACROS.items())


def evaluate_candidate(seq, probes, label="cand"):
    """Evaluate a mutation-function sequence on the 8 gate probes.

    Returns a dict: seq (tuple), gate_pass (bool, all 8 probes
    forward+alive), total_bounty_6, total_distinct, size
    (len(seq) + summed final node counts over the 8 gate probes),
    final_nodes (per-probe final node count), per_probe (test_on_all).

    SPEED (2026-11-15): (1) memoised on (seq, probes): every RNG in here
    is freshly seeded per probe, so the result is a pure function of the
    two; only `label` differs per call and is re-stamped. (2) the final
    trees come out of test_on_all's own application (Level B), so the 8
    extra re-applications are gone. Values are bit-identical.
    """
    seq = tuple(seq)
    key = (seq, id(probes), macros_sig())
    hit = _EVAL_CACHE.get(key)
    if hit is not None:
        out = dict(hit[1])
        out["label"] = label
        return out
    variant = MutationFunction(seq=seq, label=label)
    res = test_on_all(variant, probes, keep_final=True)
    final_nodes = {}
    final_trees = {}
    for pname, row in res["per_probe"].items():
        tree = row.pop("_final")
        if pname in GATE_PROBES:
            final_trees[pname] = tree
    for pname in GATE_PROBES:
        final_nodes[pname] = int(node_count(final_trees[pname]))
    size = len(seq) + sum(final_nodes.values())
    out = {
        "seq": seq,
        "label": label,
        "gate_pass": bool(res["gate_pass_6"]),
        "total_bounty_6": float(res["total_bounty_6"]),
        "total_distinct": int(res["total_distinct"]),
        "size": int(size),
        "final_nodes": final_nodes,
        "final_trees": final_trees,
        "per_probe": res["per_probe"],
    }
    if len(_EVAL_CACHE) >= _EVAL_CACHE_MAX:
        _EVAL_CACHE.clear()
    _EVAL_CACHE[key] = (probes, out)   # hold probes so id() can't be reused
    return dict(out)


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
        import run_net_engine as _RNE
        self.bloated = _RNE.build_bloated(probes)
        self.scorer = scorer  # Scorer (run_net_engine) for the base's 19-cell context; built lazily
        self._scorer_shapes = None

    def _get_scorer(self, seed=11):
        if self.scorer is None:
            import run_net_engine as _RNE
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
        import run_net_engine as _RNE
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
    eligible. If none pass, the base remains champion (winner None).

    Marketplace (macro only): when yardstick is 'lean', each
    candidate is priced through a live Marketplace (one per cycle,
    passed in as `market`; a fresh one is created if none is given).
    Candidates are recorded in order (Engine A pattern: record then
    price), avg_cost and profit are attached to each eval, and the
    MEASURED-best is by PROFIT (highest wins; ties leaner/smaller
    size, then fewer moves). The winner is still the net's best
    predicted lean among the eligible; accuracy is 1.0 when the
    net's winner is also the profit-best. The micro ('fat')
    tournament does not use the market."""

    def __init__(self, predictor, probes, market=None):
        self.predictor = predictor
        self.probes = probes
        self.market = market  # Marketplace for macro profit ranking; None -> fresh one per lean run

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
        # 2b. Macro (lean): price via the marketplace. Record each
        #     candidate in order, then avg_cost/profit (Engine A:
        #     record then price; the candidate's own usage counts).
        market = None
        if yardstick == "lean":
            market = self.market if self.market is not None else Marketplace()
            if self.market is None:
                # Remember a fresh market so later lean runs on this
                # tournament reuse it (prices keep moving in a cycle).
                self.market = market
            for i, c in enumerate(cands):
                market.record(c)
                evals[i]["avg_cost"] = market.avg_cost(c)
                evals[i]["profit"] = market.profit(evals[i]["total_bounty_6"], c)
        # 3. Eligibility: gate-passers only.
        eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
        # 4. Winner: best PREDICTED score among the eligible (ties -> lowest index).
        winner_idx = None
        if eligible:
            winner_idx = max(eligible, key=lambda i: (preds[i][key], -i))
        # 5. Prediction accuracy: 1.0 if the net's winner is also the
        #    measured-best eligible candidate, else 0.0.
        #    Fat: measured-best = biggest size. Lean: measured-best =
        #    highest PROFIT, ties leaner (smaller size), then fewer moves.
        measured_best_idx = None
        accuracy = None
        if eligible:
            if yardstick == "fat":
                measured_best_idx = max(eligible, key=lambda i: (evals[i]["size"], -i))
            else:
                measured_best_idx = max(
                    eligible,
                    key=lambda i: (evals[i]["profit"], -evals[i]["size"],
                                   -len(evals[i]["seq"]), -i))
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
            "avg_costs": [e.get("avg_cost") for e in evals],
            "profits": [e.get("profit") for e in evals],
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


# Micro stall guard (2026-11-10). A short base (a single banked macro
# after the lean tournament collapses to one) leaves point_edit /
# crossover almost nothing to preserve: most variants replace the
# macro and die at the gate, and a bad batch of 3 leaves the micro
# tournament with no eligible winner. The guard only acts when the
# standard batch has ZERO gate-passers, so every
# round that was not stalled draws exactly what it drew before.
GUARD_MAX_BASE_LEN = None  # None = guard any base length. It fires only
                           # when the whole batch fails the gate; bases of
                           # length 3-5 stall the same way (~1 in 9 batches)
STALL_EXTRA_DRAWS = 24  # stage 1: rng-driven base-preserving extensions


def _extension_draw(base_seq, donor_seq, rng):
    """One base-PRESERVING candidate: the whole base kept, one move
    (or a short donor tail) added. Adding moves is what the fat
    yardstick wants, and keeping the base keeps the gate alive."""
    base_seq = tuple(base_seq)
    r = rng.random()
    if r < 0.30 and donor_seq:
        n = rng.randint(1, min(3, len(donor_seq)))
        i = rng.randrange(len(donor_seq) - n + 1)
        add = tuple(donor_seq[i:i + n])
        return base_seq + add if rng.random() < 0.5 else add + base_seq
    mv = rng.choice(VOCAB)
    pos = rng.randrange(len(base_seq) + 1)
    return base_seq[:pos] + (mv,) + base_seq[pos:]


def micro_candidates_guarded(base_seq, donor_seq, rng, k=3, probes=None):
    """micro_candidates plus the stall guard. Returns (cands, info).

    info['mode'] is explicit, never silent:
      'standard'      guard off (probes None) or the
                      standard batch already had a gate-passer
      'extension'     stage 1: base-preserving extensions (rng)
      'enumeration'   stage 2: deterministic one-move extensions
                      base+(m,) and (m,)+base over VOCAB, in order
      'no_passer'     stage 3 FALLBACK: nothing passed; the original
                      batch is returned, the micro tournament will
                      have no eligible winner and the base stays
                      champion (micro accuracy None)
    Passers found by stages 1/2 REPLACE non-passers in the batch
    (passers first); the gate itself is untouched and the net still
    picks the winner among the 3 on its own prediction."""
    base_seq = tuple(base_seq)
    cands = micro_candidates(base_seq, donor_seq, rng, k)
    info = {"mode": "standard", "extra_draws": 0, "base_len": len(base_seq)}
    if probes is None or (GUARD_MAX_BASE_LEN is not None
                          and len(base_seq) > GUARD_MAX_BASE_LEN):
        return cands, info

    def passes(c):
        return evaluate_candidate(c, probes)["gate_pass"]

    if any(passes(c) for c in cands):
        return cands, info
    seen = set(cands) | {base_seq}
    found = []
    # Stage 1: rng-driven base-preserving extensions.
    for _ in range(STALL_EXTRA_DRAWS):
        info["extra_draws"] += 1
        c = _extension_draw(base_seq, donor_seq, rng)
        if c in seen:
            continue
        seen.add(c)
        if passes(c):
            found.append(c)
            if len(found) >= k:
                break
    mode = "extension"
    # Stage 2: deterministic enumeration (no rng; always same answer).
    if not found:
        mode = "enumeration"
        for m in VOCAB:
            for c in (base_seq + (m,), (m,) + base_seq):
                if c in seen:
                    continue
                seen.add(c)
                if passes(c):
                    found.append(c)
            if len(found) >= k:
                break
    if not found:
        info["mode"] = "no_passer"  # stage 3: explicit fallback
        return cands, info
    info["mode"] = mode
    out = found[:k]
    for c in cands:  # pad with the original (non-passing) draws
        if len(out) >= k:
            break
        out.append(c)
    return out[:k], info


def _drop_one_variants(fat_seq, k=3):
    """Drop-one simplifications of the fattest champion (the lean
    mechanism). Drop positions ordered last, first, middle, then the
    rest, so the most natural lean (undoing the most recent addition)
    is always among them. Returns up to k variants (fewer if the
    sequence is too short; length 1 has no drop-one). Pads with
    drop-two variants if the sequence is short."""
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


def _banked_macros(fat_seq, drops, bank=None, stock_macros=None):
    """Banked macros as single-item sequences (Engine A macro phase:
    stock + banked, one macro item each), distinct from the fat
    champion and from the drop-one variants. Bank entries first
    (highest punch first), then stock macros in order. (In the
    tournament cycle the bank starts empty, so this is usually the
    stock macros in order.)"""
    fat_seq = tuple(fat_seq)
    names = []
    if bank is not None:
        names += sorted(bank.entries.keys(),
                        key=lambda n: -bank.entries[n]["punch"])
    if stock_macros is not None:
        names += list(stock_macros)
    out = []
    for name in names:
        cand = (name,)
        if cand != fat_seq and cand not in drops and cand not in out:
            out.append(cand)
    return out


def macro_candidates(fat_seq, k=3, bank=None, stock_macros=None):
    """Macro candidates: simplifications of the fattest champion.
    Without a bank (bank=None, stock_macros=None) this is exactly the
    old behavior: drop-one variants only (up to k). With a bank /
    stock macros (Engine A macro phase), the candidates are drop-one
    variants PLUS single banked macros (stock + banked, one macro
    item each): 2 drop-one + 1 banked macro when the drops are
    plentiful; when the fat champion is short (few/no drop-one
    variants), banked macros fill the remaining slots so the
    tournament still has k candidates. The drop-one variants are
    the lean mechanism and are never removed; the banked macros are
    additional Engine A-style lean candidates (a single macro is the
    leanest shape). Returns fewer than k only when neither drops
    nor banked macros can fill the slots."""
    fat_seq = tuple(fat_seq)
    drops = _drop_one_variants(fat_seq, k)
    if bank is None and stock_macros is None:
        return drops[:k]
    banked = _banked_macros(fat_seq, drops, bank=bank,
                            stock_macros=stock_macros)
    if len(drops) >= 2:
        # 2 drop-one + 1 banked macro.
        return (drops[:2] + banked[:1])[:k]
    # Short fat champion: drops are few; fill with banked macros.
    return (drops + banked)[:k]


# ------------------------------------------------------------------ the cycle
def run_fat_lean_cycle(base_seq, predictor, probes, donor_seq, rng,
                       rounds=4, label="cycle"):
    """One fat-then-lean cycle: each round runs a micro tournament
    (fat yardstick, picks the fattest champion) then a macro
    tournament (lean yardstick, takes the fattest champion and makes
    it lean). The next round starts from the lean champion.
    One live Marketplace per cycle (Engine A hook-up): it is created
    here and passed to the tournament, so macro prices move as macro
    candidates are evaluated across rounds. The macro tournament
    ranks by PROFIT (highest wins; ties leaner, then fewer moves).
    Macro candidates are drop-one variants of the fattest champion
    plus one single banked macro (stock + banked, from the
    predictor's bank). Returns a list of per-round records."""
    base = tuple(base_seq)
    market = Marketplace()
    tournament = ABCTournament(predictor, probes, market=market)
    bank = getattr(predictor, "bank", None)
    records = []
    for rno in range(1, rounds + 1):
        # MICRO: fatten.
        micros, micro_gen = micro_candidates_guarded(base, donor_seq, rng, k=3,
                                                     probes=probes)
        if len(micros) < 3:
            raise RuntimeError(f"round {rno}: only {len(micros)} micro candidates")
        micro = tournament.run(base, micros, "fat", label=f"{label}-r{rno}-micro")
        micro["generation"] = micro_gen
        fat_champ = micro["winner_seq"] if micro["winner_seq"] is not None else base
        fat_eval = evaluate_candidate(fat_champ, probes, label=f"{label}-r{rno}-fat")
        # MACRO: lean the fattest champion (profit ranking, banked macro in play).
        macros = macro_candidates(fat_champ, k=3, bank=bank,
                                  stock_macros=None)
        if len(macros) == 3:
            macro = tournament.run(fat_champ, macros, "lean", label=f"{label}-r{rno}-macro")
            lean_champ = macro["winner_seq"] if macro["winner_seq"] is not None else fat_champ
        else:
            macro = None
            lean_champ = fat_champ
        lean_eval = evaluate_candidate(lean_champ, probes, label=f"{label}-r{rno}-lean")
        # The lean champion's profit (from the macro tournament's
        # pricing; None when no macro tournament ran this round).
        lean_profit = None
        lean_avg_cost = None
        if macro is not None and macro["winner_idx"] is not None:
            lean_profit = macro["evals"][macro["winner_idx"]].get("profit")
            lean_avg_cost = macro["evals"][macro["winner_idx"]].get("avg_cost")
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
            "lean_profit": lean_profit,
            "lean_avg_cost": lean_avg_cost,
            "market_snapshot": market.snapshot(),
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
