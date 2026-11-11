#!/usr/bin/env python3
"""calc_abc_tournament: Engine E's own micro and macro tournaments
(Adrian's directive, 2026-11-11: add more engine blocks and fill in
the strips table — calculus is one of the missing domains).

This mirrors Engine G's code ABC tournaments
(code_abc_tournament.py) but for CALCULUS MOVE SEQUENCES instead of
code programs. The fat-then-lean cycle:

  MICRO (layer 1, fatten): the fat yardstick — pick the sequence whose
  final calculus expressions are BIGGEST (total node count summed
  over the 7 CALC probes) among gate-passers. Candidates are batch
  variants of the base sequence (run_macro_bank.batch: point edits /
  macro inserts, as in Engine E).

  MACRO (layer 2, lean): the lean yardstick — simplify the fattest
  sequence. Candidates are batch variants of the fat champion,
  ranked by complexity; the measured-best is the sequence whose
  complexity vector Pareto-dominates all other eligible candidates,
  else the lowest node count. The lean champion becomes the next base.

THE GATE (BOTH tournaments) — the calculus gate, with the Engine E
gaming catch built in: a candidate passes ONLY if it passes
forward+alive on ALL 7 CALC probes AND resolves every Deriv (no
Deriv node left in any final state). The deriv check runs FIRST and
fails the candidate on its own: the Engine E loop once passed 7/7
with calc_score 0.0 by working around the Derivs with polynomial
moves, and that sequence is NOT eligible here — it has not used
calculus. The evaluation is reused whole from run_engine_e
(evaluate_calc over CALC1-7, which includes CALC1-5); nothing about
the calculus evaluation is duplicated in this file.

THE STARTING BASE — a deviation forced by measurement, not choice:
Engine E's own base ("DERIV_EXPAND", "EXPAND_POW", "COLLECT") does
NOT pass the strict gate (calc_pass 0.857, deriv_resolved 0.571),
and a 16-variant batch from it contains ZERO strict-gate passers on
either seed — so a tournament starting there would have no eligible
winner in round 1. Engine G could start from a clean program because
a clean program passes its gate trivially. The calculus analogue is
to start from Engine E's published seed-22 champion, which is
self-contained (no banked-macro names — the seed-11 champion depends
on the banked CALC1 combo, which is uninstalled after its run) and
gate-passing (calc_pass 1.0, deriv_resolved 1.0, calc_score 0.929):
  ("DERIV_EXPAND", "MACRO3", "SPLIT_COEFF", "MACRO10", "MACRO6",
   "MACRO2", "MACRO9", "EXPAND_POW", "MACRO14", "MACRO11",
   "MACRO6", "COLLECT")
From a gate-passing base, 15–16/16 batch variants pass the strict
gate on both seeds, so the tournament has eligible winners. The
invariant "the base always passes the gate" is what makes the
fat-then-lean cycle well-defined; it holds from round 1 because the
starting base is a champion, and is preserved because each round's
lean champion is a gate-passer.

COMPLEXITY VECTOR (calculus): (N, D, depth), measured on the FINAL
states of the 7 CALC probes (same per-probe seeds as evaluate_calc):
  N     = total node count summed over the 7 final states (the fat
          yardstick — node count, matching Engine G's pattern)
  D     = Deriv nodes remaining summed over the 7 final states
          (0 for every gate-passer; kept as a Pareto term so a
          non-passer can never look lean by N alone)
  depth = max final-state depth over the 7 probes
Lean dominance is Pareto on (N, D, depth), all minimized.

THE NET — a FIXED heuristic predictor for V1 (like Engine G's
CodePredictor): the final expression size is NOT visible before
evaluation (it requires applying the sequence to the probes), so the
predictor ranks by what IS visible pre-evaluation, the sequence
itself:
  pred_fat  = len(expand_sequence(seq)) (longer sequence -> bigger
              final expression, as a proxy)
  pred_lean = -(expanded_len + n_deriv_moves) (shorter, with fewer
              DERIV_* moves, -> leaner)
It does NOT learn in V1 (train is a no-op, documented). Accuracy is
still meaningful: the length proxy can disagree with the measured
final-node-count rule, so accuracy measures whether the proxy agrees
with the true rule.

BOUNTY (calculus): 1.0 if the candidate passes the gate, +0.5 if it
also improves on the base (dominates the base vector for lean,
strictly more total nodes than the base for micro). Max 1.5 — the
same scale as Engine G (one "probe" here is the whole 7-probe
calculus gate, so the scale is 1.5, not 7.0).

BANK: after each round, alive variants are mined for combos exactly
as in Engine E's run_round_calc (fired prefix, length >= 3) and
minted into a DiverseCalcBank (min_fire 0.5, as in Engine E). This
answers whether the tournament fills the bank — Engine E's seed-11
run banked CALC1; its seed-22/33 runs banked nothing.

Stall guard: calc_micro_candidates_guarded mirrors the code guard
(code_micro_candidates_guarded): standard batch first; only when NO
candidate passes the gate, stage 1 draws up to 24 extra batch
variants, stage 2 enumerates DERIV-move extensions of the base plus
the known Engine E champions, stage 3 returns the original batch
with mode "no_passer" (the tournament then has no winner and the
base stays champion). Passers found by stages 1/2 REPLACE
non-passers in the batch (passers first); the gate itself is
untouched and the net still picks the winner among the 3 on its own
prediction.
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from expr import Deriv, depth, node_count, preorder_nodes
from fastmoves import apply_sequence_fast
from macro_bank import fired_prefix, mint
from moves import expand_sequence
from run_engine_e import (CALC_ORDER, CALC_SEEDS, DiverseCalcBank,
                          build_calc7, evaluate_calc)
from run_macro_bank import batch as _batch

# Engine E's published seed-22 champion: self-contained, gate-passing.
# See module docstring for why the cycle starts here, not at Engine E's
# own base (which fails the strict gate, 0/16 batch passers).
CHAMP22 = ("DERIV_EXPAND", "MACRO3", "SPLIT_COEFF", "MACRO10", "MACRO6",
           "MACRO2", "MACRO9", "EXPAND_POW", "MACRO14", "MACRO11",
           "MACRO6", "COLLECT")
CHAMP33 = ("DERIV_EXPAND", "MACRO3", "EXPAND_POW", "MACRO14", "MACRO13",
           "COLLECT", "MACRO3", "MACRO14", "MACRO3", "MACRO12",
           "MACRO6", "MACRO5", "MACRO6")
DERIV_MOVES = ("DERIV_EXPAND", "DERIV_MERGE", "DERIV_LIFT")
BANK_MIN_FIRE = 0.5  # as in Engine E (run_engine_e.BANK_MIN_FIRE)

# ---------------------------------------------------------------- gate


def calc_gate_from_eval(ev):
    """(ok, reason) from an evaluate_calc result. The deriv check runs
    FIRST: a candidate that passes every probe but leaves a Deriv
    unresolved FAILS the gate — this is the Engine E gaming catch
    (a loop once passed 7/7 with calc_score 0.0 by working around the
    Derivs). evaluate_calc's own "gate" is the same conjunction, but
    this makes the deriv requirement explicit and auditable, with the
    deriv reason reported separately from a probe failure."""
    unresolved = [p for p in CALC_ORDER
                  if not ev["per"][p]["deriv_resolved"]]
    if unresolved:
        return False, f"deriv_unresolved: {','.join(unresolved)}"
    failed = [p for p in CALC_ORDER if not ev["per"][p]["pass"]]
    if failed:
        return False, f"probe_fail: {','.join(failed)}"
    return True, None


def calc_gate(seq, probes):
    """(ok, reason) for a sequence: evaluate (reused from
    run_engine_e) and apply the deriv-first gate."""
    return calc_gate_from_eval(evaluate_calc(seq, probes))


def calc_bounty(gate_pass, improves):
    """Calculus bounty: 1.0 for passing the gate, +0.5 for improving
    on the base (dominates for lean, strictly more nodes for micro)."""
    if not gate_pass:
        return 0.0
    return 1.5 if improves else 1.0


# ---------------------------------------------------------------- complexity


def calc_complexity_vector(seq, probes):
    """(N, D, depth) of a sequence's FINAL states over the 7 CALC
    probes, using the same per-probe seeds as evaluate_calc: N is the
    total final node count, D the Deriv nodes remaining, depth the max
    final depth. This is measurement, not evaluation logic — the gate
    and scores still come from evaluate_calc."""
    total_n = 0
    total_d = 0
    max_depth = 0
    for p in CALC_ORDER:
        import random as _random
        eq = probes[p].equation
        tr = apply_sequence_fast(eq, list(seq),
                                 _random.Random(CALC_SEEDS[p]),
                                 track_idx=True, illegal="skip",
                                 hard_stop=True, render_states=True)
        final = tr["states"][-1]
        total_n += node_count(final)
        total_d += sum(1 for _, n in preorder_nodes(final)
                       if isinstance(n, Deriv))
        max_depth = max(max_depth, depth(final))
    return (total_n, total_d, max_depth)


def calc_dominates(a, b):
    """Pareto dominance on calculus vectors (all minimized): a
    dominates b iff every term is <= and at least one is <."""
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def calc_seq_features(seq):
    """What is visible about a sequence BEFORE evaluation: its
    expanded length and its DERIV-move count. The predictor ranks by
    these (see CalcPredictor)."""
    expanded = expand_sequence(list(seq))
    n_deriv = sum(1 for m in expanded if m in DERIV_MOVES)
    return (len(expanded), n_deriv, len(seq))


# ---------------------------------------------------------------- predictor


class CalcPredictor:
    """V1 calculus predictor: a fixed heuristic, NOT a learned net.

    predict(seq, base_seq) returns pred_fat / pred_lean from the
    sequence's own features (visible pre-evaluation):
      pred_fat  = expanded length (the fat proxy: longer -> bigger)
      pred_lean = -(expanded_len + n_deriv_moves) (scalar leanness proxy)
    train() is a no-op: the V1 predictor does not learn. A learned
    calculus net (predicting gate-pass probability, or a Pareto rank)
    is a future step, not this build. The interface (predict / reset /
    train / base_context) mirrors CodePredictor so the tournament code
    is the same shape as Engine G's."""

    def __init__(self):
        pass

    def reset(self):
        """Called by the tournament at the start of each run (no state
        to reset in V1)."""
        pass

    def base_context(self, base_seq):
        """The base sequence's features (the calculus analogue of the
        code predictor's base complexity vector)."""
        return calc_seq_features(base_seq)

    def predict(self, seq, base_seq, base_context=None):
        exp_len, n_deriv, _ = calc_seq_features(seq)
        return {
            "pred_fat": float(exp_len),
            "pred_lean": float(-(exp_len + n_deriv)),
            "mean_vector": [float(exp_len), float(n_deriv)],
            "pstate": None,
        }

    def train(self, train_records, round_actual=None):
        """No-op in V1: the fixed heuristic has nothing to train."""
        return {}


class CalcStubPredictor:
    """Deterministic predictor for tests: returns caller-supplied
    pred_fat / pred_lean per candidate index. Proves the tournament
    selection follows predictions, not measurement or chance. Mirrors
    CodeStubPredictor."""

    def __init__(self, pred_fat, pred_lean=None):
        self.pred_fat = list(pred_fat)
        self.pred_lean = list(pred_lean) if pred_lean is not None else list(pred_fat)
        self._i = 0

    def reset(self):
        self._i = 0

    def base_context(self, base_seq):
        return calc_seq_features(base_seq)

    def predict(self, seq, base_seq, base_context=None):
        idx = getattr(self, "_i", 0)
        self._i = idx + 1
        return {
            "pred_fat": float(self.pred_fat[idx]),
            "pred_lean": float(self.pred_lean[idx]),
            "mean_vector": [5.5, 5.5],
            "pstate": None,
        }

    def train(self, train_records, round_actual=None):
        return {}


# ---------------------------------------------------------------- evaluation


def evaluate_calc_candidate(seq, base_seq, probes, label="cand"):
    """Evaluate one calculus candidate sequence: the reused
    evaluate_calc result (gate, calc_score, per-probe table) plus its
    complexity vector. Returns an eval dict mirroring the code
    evaluate_code_candidate shape."""
    seq = tuple(seq)
    ev = evaluate_calc(seq, probes)
    vec = calc_complexity_vector(seq, probes)
    ok, why = calc_gate_from_eval(ev)
    base_vec = calc_complexity_vector(tuple(base_seq), probes)
    return {
        "label": label,
        "seq": seq,
        "vector": vec,
        "size": vec[0],
        "gate_pass": ok,
        "gate_reason": why,
        "calc_score": ev["calc_score"],
        "calc_pass": ev["calc_pass"],
        "deriv_resolved": ev["deriv_resolved"],
        "per": ev["per"],
        "prefix": ev["prefix"],
        "kills": ev["kills"],
        "pareto_improves_on_base": calc_dominates(vec, base_vec),
        "bounty": None,  # filled in by the tournament (yardstick-relative)
    }


# ---------------------------------------------------------------- candidates


def calc_micro_candidates(base_seq, rng, k=3, bank=None, probes=None):
    """Three fattening candidates: batch variants of the base sequence
    (run_macro_bank.batch, as in Engine E). Retries are inside batch
    (up to 4 tries per slot); distinct sequences only. Pads with the
    base itself if fewer than k distinct variants are found (the base
    is a gate-passer by the cycle invariant, so the pad is eligible)."""
    if bank is None:
        bank = DiverseCalcBank()
        bank.probes = probes if probes is not None else build_calc7()
    out = []
    seen = {tuple(base_seq)}
    cands = _batch(tuple(base_seq), rng, k, bank, "bank")
    for c in cands:
        if tuple(c) not in seen:
            seen.add(tuple(c))
            out.append(tuple(c))
    while len(out) < k:
        out.append(tuple(base_seq))
    return out[:k]


# Micro stall guard (mirrors code_micro_candidates_guarded, Claude
# 2026-11-10). From a gate-passing base, a standard batch almost
# always contains passers (15–16/16) — but a very short or unlucky
# base can still produce a batch with no gate-passer, and the guard
# makes the fallback explicit instead of silent.
GUARD_EXTRA_DRAWS = 24  # stage 1: extra batch draws


def calc_micro_candidates_guarded(base_seq, rng, k=3, bank=None, probes=None):
    """calc_micro_candidates plus the stall guard. Returns
    (cands, info). info['mode'] is explicit, never silent:
      'standard'    the standard batch already had a gate-passer
      'extension'   stage 1: extra batch draws (rng)
      'enumeration' stage 2: DERIV-move extensions of the base, then
                    the known Engine E champions (verified
                    gate-passers)
      'no_passer'   stage 3 FALLBACK: nothing passed; the original
                    batch is returned, the micro tournament will
                    have no eligible winner and the base stays
                    champion (micro accuracy None)
    Passers found by stages 1/2 REPLACE non-passers in the batch
    (passers first); the gate itself is untouched and the net still
    picks the winner among the 3 on its own prediction."""
    if probes is None:
        probes = build_calc7()
    cands = calc_micro_candidates(base_seq, rng, k, bank=bank, probes=probes)
    info = {"mode": "standard", "extra_draws": 0,
            "base_len": len(base_seq)}
    def passes(c):
        ok, _ = calc_gate(c, probes)
        return ok
    if any(passes(c) for c in cands):
        return cands, info
    # Stage 1: extension — extra batch draws.
    for _ in range(GUARD_EXTRA_DRAWS):
        extra = calc_micro_candidates(base_seq, rng, k=1, bank=bank,
                                      probes=probes)
        info["extra_draws"] += 1
        if extra and passes(extra[0]):
            cands = [extra[0]] + [c for c in cands
                                  if not passes(c)][:k - 1]
            while len(cands) < k:
                cands.append(extra[0])
            info["mode"] = "extension"
            return cands[:k], info
    # Stage 2: enumeration — DERIV extensions of the base, then the
    # known Engine E champions.
    tried = []
    for move in DERIV_MOVES:
        tried.append(tuple(base_seq) + (move,))
        tried.append((move,) + tuple(base_seq))
    tried.extend([CHAMP22, CHAMP33])
    for cand in tried:
        if passes(cand):
            cands = [cand] + [c for c in cands if not passes(c)][:k - 1]
            while len(cands) < k:
                cands.append(cand)
            info["mode"] = "enumeration"
            return cands[:k], info
    # Stage 3: no passer — explicit fallback.
    info["mode"] = "no_passer"
    return cands, info


def calc_macro_candidates(fat_seq, rng, k=3, bank=None, probes=None):
    """Lean candidates for the fat sequence: batch variants of the
    fat champion, evaluated, gate-passers sorted by complexity
    (lowest N first, then lowest D, then lowest depth), distinct,
    top k. If fewer than k pass, the fat sequence itself pads the
    list (unchanged: a valid gate-passer representing 'no
    simplification'). Mirrors code_macro_candidates."""
    if probes is None:
        probes = build_calc7()
    if bank is None:
        bank = DiverseCalcBank()
        bank.probes = probes
    cands = _batch(tuple(fat_seq), rng, 2 * k, bank, "bank")
    results = []
    seen = set()
    for cand in cands:
        cand = tuple(cand)
        if cand in seen:
            continue
        seen.add(cand)
        ev = evaluate_calc_candidate(cand, fat_seq, probes)
        if not ev["gate_pass"]:
            continue
        results.append((ev["vector"], cand))
    results.sort(key=lambda vc: (vc[0][0], vc[0][1], vc[0][2]))
    out = [c for _, c in results[:k]]
    while len(out) < k:
        out.append(tuple(fat_seq))
    return out[:k]


# ---------------------------------------------------------------- tournament


class CalcABCTournament:
    """One calculus ABC tournament: three candidate sequences compete,
    the net picks the winner. yardstick 'fat' picks the highest
    PREDICTED fat; 'lean' picks the highest PREDICTED lean. Only
    gate-passers are eligible. If none pass, the base remains champion
    (winner None). Mirrors CodeABCTournament."""

    def __init__(self, predictor):
        self.predictor = predictor

    def run(self, base_seq, candidates, yardstick, probes, label=""):
        assert yardstick in ("fat", "lean")
        assert len(candidates) == 3, "a calc ABC tournament has exactly 3 candidates"
        candidates = [tuple(c) for c in candidates]
        base_seq = tuple(base_seq)
        key = "pred_fat" if yardstick == "fat" else "pred_lean"
        # 1. The net predicts BEFORE any candidate is evaluated.
        reset = getattr(self.predictor, "reset", None)
        if callable(reset):
            reset()
        base_context = None
        if hasattr(self.predictor, "base_context"):
            base_context = self.predictor.base_context(base_seq)
        preds = [self.predictor.predict(c, base_seq, base_context)
                 for c in candidates]
        # 2. Evaluate all three (measurement, after prediction).
        evals = [evaluate_calc_candidate(c, base_seq, probes,
                                         label=f"{label}-{i}")
                 for i, c in enumerate(candidates)]
        base_vec = calc_complexity_vector(base_seq, probes)
        for e in evals:
            if yardstick == "lean":
                improves = e["pareto_improves_on_base"]
            else:
                improves = e["size"] > base_vec[0]
            e["bounty"] = calc_bounty(e["gate_pass"], improves)
        # 3. Eligibility: gate-passers only.
        eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
        # 4. Winner: best PREDICTED score among the eligible (ties -> lowest index).
        winner_idx = None
        if eligible:
            winner_idx = max(eligible, key=lambda i: (preds[i][key], -i))
        # 5. Prediction accuracy: 1.0 if the net's winner is also the
        #    measured-best eligible candidate, else 0.0.
        #    Fat: measured-best = biggest size (N). Lean: measured-best =
        #    the candidate that Pareto-dominates all other eligible
        #    candidates, if one exists; else the lowest node count N.
        measured_best_idx = None
        accuracy = None
        if eligible:
            if yardstick == "fat":
                measured_best_idx = max(eligible,
                                        key=lambda i: (evals[i]["size"], -i))
            else:
                dom = None
                for i in eligible:
                    if all(i == j or calc_dominates(evals[i]["vector"],
                                                    evals[j]["vector"])
                           for j in eligible):
                        dom = i
                        break
                if dom is not None:
                    measured_best_idx = dom
                else:
                    measured_best_idx = min(
                        eligible,
                        key=lambda i: (evals[i]["size"], i))
            accuracy = 1.0 if winner_idx == measured_best_idx else 0.0
        return {
            "label": label,
            "yardstick": yardstick,
            "base_seq": base_seq,
            "candidates": list(candidates),
            "pred_fat": [p["pred_fat"] for p in preds],
            "pred_lean": [p["pred_lean"] for p in preds],
            "evals": evals,
            "eligible": eligible,
            "winner_idx": winner_idx,
            "winner_seq": candidates[winner_idx] if winner_idx is not None else None,
            "measured_best_idx": measured_best_idx,
            "accuracy": accuracy,
            "train_records": [],
        }


# ---------------------------------------------------------------- cycle


def run_calc_fat_lean_cycle(base_seq, predictor, rng, rounds=4,
                            label="cycle", bank=None, probes=None):
    """One fat-then-lean cycle for calculus: each round runs a micro
    tournament (fat yardstick, picks the fattest sequence) then a
    macro tournament (lean yardstick, takes the fattest sequence and
    makes it lean). The next round starts from the lean champion.
    After each round, alive variants are mined for combos and minted
    into the DiverseCalcBank exactly as in Engine E's run_round_calc
    (fired prefix, length >= 3, min_fire 0.5) — the bank records
    whether the tournament fills the bank. The cycle OWNS the bank's
    install lifecycle: banked combos are installed into the shared
    MACROS vocabulary while the cycle runs and uninstalled when it
    ends (try/finally), so no banked name leaks into later work.
    Returns a list of per-round records."""
    if probes is None:
        probes = build_calc7()
    if bank is None:
        bank = DiverseCalcBank()
    bank.probes = probes
    base = tuple(base_seq)
    tournament = CalcABCTournament(predictor)
    records = []
    try:
        for rno in range(1, rounds + 1):
            # MICRO: fatten (guarded).
            micros, micro_gen = calc_micro_candidates_guarded(
                base, rng, k=3, bank=bank, probes=probes)
            if len(micros) < 3:
                raise RuntimeError(f"round {rno}: only {len(micros)} micro candidates")
            micro = tournament.run(base, micros, "fat", probes,
                                   label=f"{label}-r{rno}-micro")
            micro["generation"] = micro_gen
            fat_champ = micro["winner_seq"] if micro["winner_seq"] is not None else base
            fat_eval = evaluate_calc_candidate(fat_champ, base, probes,
                                               label=f"{label}-r{rno}-fat")
            # MACRO: lean the fattest sequence.
            macros = calc_macro_candidates(fat_champ, rng, k=3, bank=bank,
                                           probes=probes)
            macro = tournament.run(fat_champ, macros, "lean", probes,
                                   label=f"{label}-r{rno}-macro")
            lean_champ = macro["winner_seq"] if macro["winner_seq"] is not None else fat_champ
            lean_eval = evaluate_calc_candidate(lean_champ, fat_champ, probes,
                                                label=f"{label}-r{rno}-lean")
            # Bank mining (Engine E's run_round_calc): alive variants'
            # fired prefixes, length >= 3, minted at min_fire 0.5.
            pool = []
            for ev in micro["evals"] + macro["evals"]:
                if ev["kills"] == 0:
                    ex = expand_sequence(list(ev["seq"]))
                    L = min(ev["prefix"], len(ex))
                    if L >= 3:
                        pool.append(tuple(ex[:L]))
            banked = mint(pool, probes, bank, rno, min_fire=BANK_MIN_FIRE)
            # Train the net (no-op for the V1 CalcPredictor).
            if hasattr(predictor, "train"):
                predictor.train([], round_actual=None)
            records.append({
                "round": rno,
                "base_in": base,
                "base_vector": calc_complexity_vector(base, probes),
                "micro": micro,
                "fat_champ": fat_champ,
                "fat_vector": calc_complexity_vector(fat_champ, probes),
                "fat_eval": fat_eval,
                "macro": macro,
                "lean_champ": lean_champ,
                "lean_vector": calc_complexity_vector(lean_champ, probes),
                "lean_eval": lean_eval,
                "banked_this_round": banked,
                "bank_snapshot": bank.snapshot(),
            })
            base = lean_champ
        return records
    finally:
        bank.uninstall()
