#!/usr/bin/env python3
"""code_abc_tournament: Engine G's own micro and macro tournaments
(Adrian's directive, 2026-11-10: each engine runs iterations that
make its product better; Engine G gets its own micro/macro
tournaments first).

This mirrors the math ABC tournament system (abc_tournament.py) but
for CODE PROGRAMS instead of math equations. The fat-then-lean cycle:

  MICRO (layer 1, fatten): the fat yardstick — pick the BIGGEST
  program (most nodes, N) among gate-passers. Candidates are bloated
  variants of the base program (code_bloat.py bloats, which add nodes
  while preserving behavior).

  MACRO (layer 2, lean): the lean yardstick — simplify the fattest
  program. Candidates are Coding D simplifications (move_results over
  all 8 moves). The measured-best is the program that Pareto-dominates
  all other eligible candidates; if none dominates, the lowest node
  count N. The lean champion becomes the next base.

The gate (BOTH tournaments): behavior_ok + scope_ok (code_eval.py).
A candidate must preserve the base program's behavior on the 12
branch-stratified input vectors AND not leak scope. This is the code
equivalent of the math gate (forward+alive).

THE NET — why not the math TournamentPredictor: the math predictor
wraps an EditPolicy with a 4-axis shape head that predicts bounty /
transfer / shape / shrink for a MOVE SEQUENCE, built from a TokenBook,
MacroBank, math probes and a shared grid (build_pstate, engine_id="B").
A code program is an EXPRESSION TREE, not a move sequence; there is no
sequence to build a pstate from and no math probe to score it on. So
the V1 code predictor is a fixed heuristic, CodePredictor, that
predicts from the program's own complexity vector:
  pred_fat  = N (node count — the fat yardstick)
  pred_lean = -(N + L + B + D) (scalar leanness proxy)
It does NOT learn in V1 (train is a no-op, documented). This is honest:
for code the complexity yardstick is visible pre-evaluation, so the
predictor ranks by it; the gate (behavior) is the part that requires
evaluation, and the predictor cannot know it in advance. Accuracy is
still meaningful: the scalar leanness proxy can disagree with the
Pareto/lowest-N measured-best, so accuracy measures whether the proxy
agrees with the true rule.

BOUNTY (code): 1.0 if the candidate passes the gate, +0.5 if it also
improves on the base (dominates the base for lean, strictly more nodes
than the base for micro). Max 1.5. The math bounty is per-probe; code
has one "probe" (the base program), so the scale is 1.5, not 4.0.

BANK: the macro tournament's simplification applications are recorded
in a SimplifyBank (code_simplify_bank.py); moves that qualify are
banked. This answers whether the tournament fills the bank — the thing
Engine G's standalone loop could not do (bank=0).

Stall guard: code_micro_candidates_guarded mirrors the math guard
(micro_candidates_guarded, Claude 2026-11-10): standard batch first;
only when NO candidate passes the gate, stage 1 draws up to 24
base-preserving bloat extensions, stage 2 enumerates each bloat
function deterministically, stage 3 returns the original batch with
mode "no_passer" (the tournament then has no winner and the base
stays champion).
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from expr import node_count, render
from code_bloat import BLOAT_FNS
from code_complexity import complexity_vector, dominates, format_vector
from code_eval import behavior_ok, scope_ok
from code_simplify_bank import SimplifyBank
from code_simplify_moves import ALL_MOVE_NAMES, move_results

# ---------------------------------------------------------------- gate


def code_gate(base_prog, cand):
    """(ok, reason). The code gate: the candidate must preserve the
    base program's behavior (12 branch-stratified inputs) AND not
    leak scope. Behavior is checked against the round's base program,
    which preserves the clean program's behavior by induction (each
    round's candidates are verified against their base)."""
    ok, why = behavior_ok(base_prog, cand)
    if not ok:
        return False, f"behavior: {why}"
    ok, why = scope_ok(cand)
    if not ok:
        return False, f"scope: {why}"
    return True, None


def code_bounty(gate_pass, improves):
    """Code bounty: 1.0 for passing the gate, +0.5 for improving on
    the base (dominates for lean, strictly more nodes for micro)."""
    if not gate_pass:
        return 0.0
    return 1.5 if improves else 1.0


# ---------------------------------------------------------------- predictor


class CodePredictor:
    """V1 code predictor: a fixed heuristic, NOT a learned net.

    predict(prog, base_prog) returns pred_fat / pred_lean from the
    candidate program's own complexity vector (visible pre-evaluation):
      pred_fat  = N (the fat yardstick: biggest wins)
      pred_lean = -(N + L + B + D) (scalar leanness proxy)
    train() is a no-op: the V1 predictor does not learn. A learned
    code net (predicting gate-pass probability, or a Pareto rank) is a
    future step, not this build. The interface (predict / reset /
    train / base_context) mirrors TournamentPredictor so the
    tournament code is the same shape as the math one."""

    def __init__(self):
        pass

    def reset(self):
        """Called by the tournament at the start of each run (no state
        to reset in V1)."""
        pass

    def base_context(self, base_prog):
        """The base program's complexity vector (the code analogue of
        the math predictor's 19-cell learn vector + shared grid)."""
        return complexity_vector(base_prog)

    def predict(self, prog, base_prog, base_context=None):
        vec = complexity_vector(prog)
        n, l, b, d = vec
        return {
            "pred_fat": float(n),
            "pred_lean": float(-(n + l + b + d)),
            "mean_vector": [float(v) for v in vec],
            "pstate": None,
        }

    def train(self, train_records, round_actual=None):
        """No-op in V1: the fixed heuristic has nothing to train."""
        return {}


class CodeStubPredictor:
    """Deterministic predictor for tests: returns caller-supplied
    pred_fat / pred_lean per candidate index. Proves the tournament
    selection follows predictions, not measurement or chance. Mirrors
    the math StubPredictor."""

    def __init__(self, pred_fat, pred_lean=None):
        self.pred_fat = list(pred_fat)
        self.pred_lean = list(pred_lean) if pred_lean is not None else list(pred_fat)
        self._i = 0

    def reset(self):
        self._i = 0

    def base_context(self, base_prog):
        return complexity_vector(base_prog)

    def predict(self, prog, base_prog, base_context=None):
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


# ---------------------------------------------------------------- evaluation


def evaluate_code_candidate(prog, base_prog, label="cand"):
    """Evaluate one code candidate against the base program: gate
    (behavior + scope), complexity vector, bounty. Returns an eval
    dict mirroring the math evaluate_candidate shape."""
    vec = complexity_vector(prog)
    ok, why = code_gate(base_prog, prog)
    improves = False
    if ok:
        base_vec = complexity_vector(base_prog)
        # Improvement is yardstick-relative and filled in by the
        # tournament (dominates for lean, bigger for micro); here we
        # record the Pareto direction only.
        improves = dominates(vec, base_vec)
    return {
        "label": label,
        "prog": prog,
        "render": render(prog),
        "vector": vec,
        "size": vec[0],
        "gate_pass": ok,
        "gate_reason": why,
        "pareto_improves_on_base": improves,
        "bounty": None,  # filled in by the tournament (yardstick-relative)
    }


# ---------------------------------------------------------------- candidates


def code_micro_candidates(base_prog, rng, k=3):
    """Three fattening candidates: bloat moves applied to the base
    program (code_bloat.py). Bloats add nodes while preserving
    behavior, so they are the code analogue of the math micro
    candidates (point edit / crossover / macro insert). Retries until
    k distinct candidates are found."""
    out = []
    seen = {render(base_prog)}
    names = list(BLOAT_FNS)
    for _ in range(24):
        if len(out) >= k:
            break
        rng.shuffle(names)
        for name in names:
            if len(out) >= k:
                break
            try:
                cand = BLOAT_FNS[name](base_prog, rng)
            except Exception:
                continue
            if cand is None:
                continue
            key = render(cand)
            if key not in seen:
                seen.add(key)
                out.append(cand)
    return out[:k]


# Micro stall guard (mirrors abc_tournament.micro_candidates_guarded,
# Claude 2026-11-10). Bloat moves are behavior-preserving by
# construction, so a code stall is unlikely — but a very short base
# can still produce a batch with no gate-passer (a bloat that does
# not apply, or a move that breaks scope), and the guard makes the
# fallback explicit instead of silent.
GUARD_EXTRA_DRAWS = 24  # stage 1: extra bloat draws


def code_micro_candidates_guarded(base_prog, rng, k=3):
    """code_micro_candidates plus the stall guard. Returns
    (cands, info). info['mode'] is explicit, never silent:
      'standard'    the standard batch already had a gate-passer
      'extension'   stage 1: extra bloat draws (rng)
      'enumeration' stage 2: each bloat function in fixed order
      'no_passer'   stage 3 FALLBACK: nothing passed; the original
                    batch is returned, the micro tournament will
                    have no eligible winner and the base stays
                    champion (micro accuracy None)
    Passers found by stages 1/2 REPLACE non-passers in the batch
    (passers first); the gate itself is untouched and the net still
    picks the winner among the 3 on its own prediction."""
    cands = code_micro_candidates(base_prog, rng, k)
    info = {"mode": "standard", "extra_draws": 0,
            "base_nodes": node_count(base_prog)}
    if len(cands) < k:
        # Not enough distinct candidates at all: pad with the base
        # itself (a valid gate-passer) so the tournament always has
        # 3 candidates to rank.
        while len(cands) < k:
            cands.append(base_prog)
    def passes(c):
        ok, _ = code_gate(base_prog, c)
        return ok
    if any(passes(c) for c in cands):
        return cands, info
    # Stage 1: extension — extra bloat draws.
    mode = "extension"
    for _ in range(GUARD_EXTRA_DRAWS):
        extra = code_micro_candidates(base_prog, rng, k=1)
        info["extra_draws"] += 1
        if extra and passes(extra[0]):
            cands = [extra[0]] + [c for c in cands
                                  if not passes(c)][:k - 1]
            # Fill to k with the passer and any other passers found.
            while len(cands) < k:
                cands.append(extra[0])
            info["mode"] = mode
            return cands[:k], info
    # Stage 2: enumeration — each bloat function in fixed order.
    mode = "enumeration"
    for name in sorted(BLOAT_FNS):
        try:
            cand = BLOAT_FNS[name](base_prog, rng)
        except Exception:
            continue
        if cand is not None and passes(cand):
            cands = [cand] + [c for c in cands if not passes(c)][:k - 1]
            while len(cands) < k:
                cands.append(cand)
            info["mode"] = mode
            return cands[:k], info
    # Stage 3: no passer — explicit fallback.
    info["mode"] = "no_passer"
    return cands, info


def code_macro_candidates(fat_prog, k=3, bank=None):
    """Three simplification candidates for the fat program: Coding D
    move results (all 8 moves) that pass the gate, sorted by
    complexity (lowest N first, then lowest L+B+D, then lowest D),
    distinct. If fewer than 3 simplification results pass, the fat
    program itself pads the list (unchanged: a valid gate-passer
    representing 'no simplification'). Banked macros are not separate
    candidates here — the moves ARE the macros (each simplification
    move is a bankable macro); the bank records their applications
    in the cycle, not in candidate generation."""
    results = []
    seen = set()
    for move in ALL_MOVE_NAMES:
        try:
            outs = move_results(fat_prog, move)
        except Exception:
            continue
        for cand in outs:
            key = render(cand)
            if key in seen:
                continue
            seen.add(key)
            ok, _ = code_gate(fat_prog, cand)
            if not ok:
                continue
            results.append((complexity_vector(cand), cand))
    results.sort(key=lambda vc: (vc[0][0], vc[0][1] + vc[0][2] + vc[0][3],
                                 vc[0][3]))
    out = [c for _, c in results[:k]]
    while len(out) < k:
        out.append(fat_prog)
    return out[:k]


# ---------------------------------------------------------------- tournament


class CodeABCTournament:
    """One code ABC tournament: three candidate programs compete, the
    net picks the winner. yardstick 'fat' picks the highest PREDICTED
    fat; 'lean' picks the highest PREDICTED lean. Only gate-passers
    are eligible. If none pass, the base remains champion (winner
    None). Mirrors the math ABCTournament."""

    def __init__(self, predictor):
        self.predictor = predictor

    def run(self, base_prog, candidates, yardstick, label=""):
        assert yardstick in ("fat", "lean")
        assert len(candidates) == 3, "a code ABC tournament has exactly 3 candidates"
        key = "pred_fat" if yardstick == "fat" else "pred_lean"
        # 1. The net predicts BEFORE any candidate is evaluated.
        reset = getattr(self.predictor, "reset", None)
        if callable(reset):
            reset()
        base_context = None
        if hasattr(self.predictor, "base_context"):
            base_context = self.predictor.base_context(base_prog)
        preds = [self.predictor.predict(c, base_prog, base_context)
                 for c in candidates]
        # 2. Evaluate all three (measurement, after prediction).
        evals = [evaluate_code_candidate(c, base_prog, label=f"{label}-{i}")
                 for i, c in enumerate(candidates)]
        base_vec = complexity_vector(base_prog)
        for e in evals:
            if yardstick == "lean":
                improves = e["pareto_improves_on_base"]
            else:
                improves = e["size"] > base_vec[0]
            e["bounty"] = code_bounty(e["gate_pass"], improves)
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
                    if all(i == j or dominates(evals[i]["vector"],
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
            "base_prog": base_prog,
            "candidates": list(candidates),
            "pred_fat": [p["pred_fat"] for p in preds],
            "pred_lean": [p["pred_lean"] for p in preds],
            "evals": evals,
            "eligible": eligible,
            "winner_idx": winner_idx,
            "winner_prog": candidates[winner_idx] if winner_idx is not None else None,
            "measured_best_idx": measured_best_idx,
            "accuracy": accuracy,
            "train_records": [],
        }


# ---------------------------------------------------------------- cycle


def run_code_fat_lean_cycle(base_prog, predictor, rng, rounds=4,
                            label="cycle", bank=None, family="mixed",
                            program_id="cycle", held_out_prog=None,
                            held_out_id=None):
    """One fat-then-lean cycle for code: each round runs a micro
    tournament (fat yardstick, picks the fattest program) then a macro
    tournament (lean yardstick, takes the fattest program and makes
    it lean). The next round starts from the lean champion. The macro
    tournament's simplification applications are recorded in the
    SimplifyBank (banked moves are the answer to 'does the tournament
    fill the bank'). Held-out verification (the 5th banking
    condition) is recorded each round against `held_out_prog` (a
    held-out-family challenge, defaulting to heldout_unused/C1 with
    the cycle seed) — without it, nothing can ever qualify, because
    qualifies() requires at least one held-out check. Returns a list
    of per-round records."""
    base = base_prog
    tournament = CodeABCTournament(predictor)
    if bank is None:
        bank = SimplifyBank()
    if held_out_prog is None:
        from code_bloat import generate_challenge as _gen
        held_out_prog, _ = _gen("C1", "heldout_unused", 999)
        held_out_id = held_out_id or "heldout_unused/C1/s999"
    records = []
    for rno in range(1, rounds + 1):
        # MICRO: fatten (guarded).
        micros, micro_gen = code_micro_candidates_guarded(base, rng, k=3)
        if len(micros) < 3:
            raise RuntimeError(f"round {rno}: only {len(micros)} micro candidates")
        micro = tournament.run(base, micros, "fat", label=f"{label}-r{rno}-micro")
        micro["generation"] = micro_gen
        fat_champ = micro["winner_prog"] if micro["winner_prog"] is not None else base
        fat_eval = evaluate_code_candidate(fat_champ, base, label=f"{label}-r{rno}-fat")
        # MACRO: lean the fattest program.
        macros = code_macro_candidates(fat_champ, k=3, bank=bank)
        macro = tournament.run(fat_champ, macros, "lean", label=f"{label}-r{rno}-macro")
        lean_champ = macro["winner_prog"] if macro["winner_prog"] is not None else fat_champ
        lean_eval = evaluate_code_candidate(lean_champ, fat_champ,
                                            label=f"{label}-r{rno}-lean")
        # Record the macro tournament's simplification applications in
        # the bank: for each macro candidate, find which move produced
        # it (by re-running the moves and matching renders), and record
        # the application with its before/after vectors and gate result.
        for cand, ev in zip(macros, macro["evals"]):
            move = _move_that_produced(fat_champ, cand)
            if move is None:
                continue
            # The bank only holds the 5 bankable simplification moves
            # (REMOVE_UNUSED, DEDUP_LET, CONSTANT_FOLD,
            # IDENTITY_REDUCE, BRANCH_FOLD); the G moves (INLINE_LET,
            # EXTRACT_CSE, BRANCH_HOIST) are not bank entries.
            if move not in ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                            "IDENTITY_REDUCE", "BRANCH_FOLD"):
                continue
            beh_ok = ev["gate_pass"]
            bank.record_application(move, complexity_vector(fat_champ),
                                    ev["vector"], beh_ok, beh_ok,
                                    family, f"{program_id}-r{rno}")
        # Held-out verification (banking condition 5): each bankable
        # move, applied to the held-out program, must preserve
        # behavior/scope AND dominate. Recorded before banking (a
        # move with no site on the held-out program gets no record,
        # as in run_code_simplify.py).
        from code_simplify_eval import verify_candidate as _verify
        held_vec = complexity_vector(held_out_prog)
        for move in ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                     "IDENTITY_REDUCE", "BRANCH_FOLD"):
            try:
                outs = move_results(held_out_prog, move)
            except Exception:
                continue
            if not outs:
                continue
            ok_all = True
            for cand in outs:
                ok, _ = _verify(held_out_prog, cand)
                if not ok or not dominates(complexity_vector(cand),
                                          held_vec):
                    ok_all = False
                    break
            bank.record_held_out(move, held_out_id, ok_all)
        for move in ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                     "IDENTITY_REDUCE", "BRANCH_FOLD"):
            bank.bank(move)
        # Train the net (no-op for the V1 CodePredictor).
        if hasattr(predictor, "train"):
            predictor.train([], round_actual=None)
        records.append({
            "round": rno,
            "base_in": base,
            "base_vector": complexity_vector(base),
            "micro": micro,
            "fat_champ": fat_champ,
            "fat_vector": complexity_vector(fat_champ),
            "fat_eval": fat_eval,
            "macro": macro,
            "lean_champ": lean_champ,
            "lean_vector": complexity_vector(lean_champ),
            "lean_eval": lean_eval,
            "bank_snapshot": bank.snapshot(),
        })
        base = lean_champ
    return records


def _move_that_produced(parent, cand):
    """Which Coding D move, applied to `parent`, produces `cand`
    (matched by render)? Returns the move name or None (e.g. the
    candidate is the parent itself, the no-simplification pad)."""
    target = render(cand)
    if render(parent) == target:
        return None
    for move in ALL_MOVE_NAMES:
        try:
            outs = move_results(parent, move)
        except Exception:
            continue
        for out in outs:
            if render(out) == target:
                return move
    return None
