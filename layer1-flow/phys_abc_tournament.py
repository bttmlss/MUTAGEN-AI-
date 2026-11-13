#!/usr/bin/env python3
"""phys_abc_tournament: Engine P's own micro and macro tournaments
(Adrian's directive, 2026-11-11: add more engine blocks and fill in
the strips table — physics is one of the missing domains).

This mirrors Engine G's code ABC tournaments
(code_abc_tournament.py) but for PHYSICS SEQUENCES instead of code
programs. The object is a mutation-function sequence (like the math
ABC tournament and like Engine P's own loop); the sequence is
evaluated on the 7 physics probes (PHYS1-7) by evaluate_phys from
run_engine_p.py, which is reused via import — the physics evaluation
logic (dimension layer M/L/T, per-probe pass/bounty, deriv
resolution) is NOT duplicated here.

The fat-then-lean cycle:

  MICRO (layer 1, fatten): the fat yardstick — pick the BIGGEST
  sequence among gate-passers. SIZE = N + L, where N is the summed
  final node count of the sequence's transformed physics expressions
  over all 7 probes and L is the sequence length (the math ABC size:
  len(seq) + summed final node counts). Candidates are small
  mutations of the base (mutation.generate_batch: point edit /
  crossover / macro insert).

  MACRO (layer 2, lean): the lean yardstick — simplify the fattest
  sequence. Candidates are drop-one variants of the fat champion
  (plus one single banked macro when the bank holds one, as in the
  math ABC macro phase). The measured-best is the candidate that
  Pareto-dominates all other eligible candidates on the physics
  complexity vector (N, L, D); if none dominates, the lowest N
  (tiebreak lowest L, then lowest D). The lean champion becomes the
  next base.

  Physics complexity vector (N, L, D), all summed/measured over the
  7 probes' final states:
    N = summed final node count (the physics expression size)
    L = sequence length (number of moves)
    D = summed tree depth of the final states
  Dimension terms are NOT in the vector: every probe has a fixed
  expected dimension (M/L/T), so a dimension count would be constant
  across candidates; dimensions enter through the GATE instead (see
  below), which is where they discriminate.

THE GATE (BOTH tournaments): the strict physics gate from
evaluate_phys — forward+alive AND dimensionally consistent AND (for
Deriv probes) deriv resolved, on ALL 7 probes. A candidate with
inconsistent dimensions on any probe fails the gate, whatever its
size. The gate is the physics evaluation itself, reused, not
re-implemented.

THE BASE — why the cycle does NOT start from Engine P's seed base:
Engine P's seed base ("DERIV_EXPAND", "EXPAND_POW", "COLLECT")
itself FAILS the strict gate (phys_score 0.619, pass 0.571,
deriv-resolved 0.667), and small mutations of it also fail (0/12
gate-pass in probe batches). Starting the cycle there would leave
every tournament winnerless and the base champion forever. The
cycle therefore starts from Engine P's gate-passing champion for
the seed (phys_base_for_seed: run_engine_p's final champion,
verified to pass the gate in-process). Mutations of a gate-passing
champion pass at 10-11/12, so the gate discriminates without
stalling. The stall guard below covers the batches that do fail.

SATURATION — read this before trusting the numbers:
Engine P is SATURATED at phys_score 1.0 for its champions, and the
saturation is structural, not a measurement artifact: gate-pass
IMPLIES phys_score exactly 1.0 (pass_rate 1.0, dim_ok 1.0,
deriv-resolved 1.0 by the gate's own definition), so phys_score
cannot discriminate among gate-passers at all. What discriminates
is (a) the GATE itself, among arbitrary candidates — most random
variants fail it (round-1 gate rates in Engine P were 0/24 and
1/24; mutations of the champion pass 10-11/12, i.e. the gate still
rejects 1-2 per dozen); and (b) SIZE / the (N, L, D) vector among
gate-passers — though even there the spread is thin, because most
gate-passing mutations leave the final physics expressions
unchanged (N = 49 for the seed-11 champion's mutants) and differ
only in sequence length and depth. The tournament is therefore
meaningful as a gate-plus-size contest, NOT as a physics-quality
contest: it cannot tell a "better physics" sequence from another
gate-passer, only a bigger/leaner one. That is reported, not hidden.

THE NET — fixed heuristic predictor for V1 (like Engine G's
CodePredictor): PhysPredictor predicts from the candidate
sequence's own structure ONLY, never by applying it to the probes:
  pred_fat  = len(expanded sequence)  (longer = fatter)
  pred_lean = -len(expanded sequence) (shorter = leaner)
It does NOT learn in V1 (train is a no-op, documented). This is
honest: the final node counts (N, D) require applying the sequence
to the probes, which IS the evaluation — a predictor that used them
would be peeking at the measurement. Sequence length is visible
pre-evaluation; the gate and the final sizes are not. Accuracy is
still meaningful: a longer sequence need not produce bigger final
expressions (a COLLECT can shrink them), and a shorter sequence
need not be Pareto-leanest (dropping a move can leave expressions
uncollected), so the length proxy can disagree with the measured
rule in both directions.

BOUNTY (physics tournament): 1.0 if the candidate passes the gate,
+0.5 if it also improves on the base (dominates the base vector for
lean, strictly bigger size for micro). Max 1.5 — the code scale,
not Engine P's 0..7 per-probe bounty, which is reported separately
as phys_bounty. Do not confuse the two.

BANK: a DiversePhysBank (run_engine_p.py) per cycle; each round,
gate-passing evaluated variants with kills==0 and fired prefix>=3
are offered to mint() (the Engine P pattern, min_fire 0.5). Engine
P's own loop never banked anything in 6 rounds x ~20 variants, so
bank=0 is the expected outcome here too — the cycle reports the
bank snapshot either way. The bank is uninstalled at the end of
the cycle (its PHYS* names are removed from the global MACROS, so
runs do not leak into each other); per-round snapshots in the
records preserve what banked.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from expr import depth, node_count
from fastmoves import apply_sequence_fast
from macro_bank import mint
from moves import VOCAB, expand_sequence
from mutation import DONOR_D0, generate_batch
from run_engine_p import (PHYS_ORDER, PHYS_SEEDS, DiversePhysBank,
                          build_phys7, evaluate_phys, run_engine_p)

# Engine P's seed base. Documented NOT a valid tournament base: it
# fails the strict gate (see module docstring). Kept as a named
# constant so tests can show the failure explicitly.
ENGINE_P_SEED_BASE = ("DERIV_EXPAND", "EXPAND_POW", "COLLECT")

BANK_MIN_FIRE = 0.5  # as in run_engine_p.run_round_phys


# ------------------------------------------------------------------ gate


def phys_gate(seq, probes, expected):
    """(ok, reason). The physics gate, reused from run_engine_p:
    evaluate_phys's all-7 gate (forward+alive AND dimensionally
    consistent AND deriv-resolved on every probe). The reason names
    the failing probes and which condition failed, so a rejection is
    auditable instead of silent."""
    ev = evaluate_phys(tuple(seq), probes, expected)
    if ev["gate"]:
        return True, None
    fails = []
    for p in PHYS_ORDER:
        per = ev["per"][p]
        bad = []
        if not per["pass"]:
            bad.append("pass")
        if not per["dim_ok"]:
            bad.append("dim")
        if not per["deriv_resolved"]:
            bad.append("deriv")
        if bad:
            fails.append(f"{p}:{','.join(bad)}")
    return False, "; ".join(fails)


def phys_bounty(gate_pass, improves):
    """Tournament bounty: 1.0 for passing the gate, +0.5 for
    improving on the base (dominates for lean, strictly bigger size
    for micro). The per-probe physics bounty (0..7) is reported
    separately as phys_bounty and is NOT this number."""
    if not gate_pass:
        return 0.0
    return 1.5 if improves else 1.0


# ------------------------------------------------------------------ complexity


def _final_states(seq, probes):
    """Final transformed expression per probe, by re-running the
    same traces evaluate_phys runs (same seeds, same flags) and
    reading the last state. This is SIZE measurement, not a second
    physics evaluation: the gate/physics numbers always come from
    evaluate_phys; this pass only reads node counts and depths."""
    out = {}
    for p in PHYS_ORDER:
        tr = apply_sequence_fast(probes[p].equation, list(seq),
                                 random.Random(PHYS_SEEDS[p]),
                                 track_idx=True, illegal="skip",
                                 hard_stop=True, render_states=True)
        out[p] = tr["states"][-1]
    return out


def phys_complexity_vector(seq, probes, expected):
    """(N, L, D): summed final node count over the 7 probes,
    sequence length, summed final tree depth over the 7 probes.
    `expected` is unused except for signature parity with the gate
    (the vector is size-only; dimensions are enforced by the gate)."""
    finals = _final_states(tuple(seq), probes)
    n = sum(node_count(f) for f in finals.values())
    d = sum(depth(f) for f in finals.values())
    return (n, len(tuple(seq)), d)


def dominates(vec_a, vec_b):
    """Pareto dominance on (N, L, D): all terms <= and at least one
    strictly <. Lower is leaner on every term."""
    return all(a <= b for a, b in zip(vec_a, vec_b)) and \
        any(a < b for a, b in zip(vec_a, vec_b))


def phys_base_for_seed(seed, probes, expected):
    """Engine P's gate-passing champion for `seed`: run_engine_p's
    final champion, verified in-process to pass the strict gate.
    Raises if the champion does not pass (the cycle must never start
    from a failing base — see module docstring). Deterministic under
    PYTHONHASHSEED=0."""
    r = run_engine_p(seed, probes, expected)
    base = tuple(r["final_champ"])
    ok, why = phys_gate(base, probes, expected)
    if not ok:
        raise RuntimeError(f"seed {seed}: Engine P champion fails "
                           f"the gate ({why}); cannot start cycle")
    return base


# ------------------------------------------------------------------ predictor


class PhysPredictor:
    """V1 physics predictor: a fixed heuristic, NOT a learned net.

    predict(seq, base_seq) returns pred_fat / pred_lean from the
    candidate sequence's own expanded length (visible
    pre-evaluation):
      pred_fat  = len(expanded sequence)
      pred_lean = -len(expanded sequence)
    train() is a no-op: the V1 predictor does not learn. A learned
    physics net (predicting gate-pass probability, or a Pareto rank)
    is a future step, not this build. The interface (predict / reset
    / train / base_context) mirrors CodePredictor so the tournament
    code is the same shape as Engine G's."""

    def __init__(self, probes=None, expected=None):
        # probes/expected are optional: only needed for base_context
        # (the base's measured physics context). predict() never
        # touches them — it uses the candidate's own sequence
        # structure only.
        self.probes = probes
        self.expected = expected

    def reset(self):
        """Called by the tournament at the start of each run (no state
        to reset in V1)."""
        pass

    def base_context(self, base_seq):
        """The base sequence's measured physics context (the physics
        analogue of the code predictor's base complexity vector).
        The base is the current champion, already evaluated in an
        earlier round, so this is not peeking at a candidate.
        Returns None when the predictor was built without probes."""
        if self.probes is None or self.expected is None:
            return None
        return evaluate_phys(tuple(base_seq), self.probes, self.expected)

    def predict(self, seq, base_seq, base_context=None):
        expanded = expand_sequence(list(seq))
        return {
            "pred_fat": float(len(expanded)),
            "pred_lean": float(-len(expanded)),
            "mean_vector": [float(len(expanded))],
            "pstate": None,
        }

    def train(self, train_records, round_actual=None):
        """No-op in V1: the fixed heuristic has nothing to train."""
        return {}


class PhysStubPredictor:
    """Deterministic predictor for tests: returns caller-supplied
    pred_fat / pred_lean per candidate index. Proves the tournament
    selection follows predictions, not measurement or chance. Mirrors
    the code StubPredictor."""

    def __init__(self, pred_fat, pred_lean=None):
        self.pred_fat = list(pred_fat)
        self.pred_lean = list(pred_lean) if pred_lean is not None else list(pred_fat)
        self._i = 0

    def reset(self):
        self._i = 0

    def base_context(self, base_seq):
        return None

    def predict(self, seq, base_seq, base_context=None):
        idx = getattr(self, "_i", 0)
        self._i = idx + 1
        return {
            "pred_fat": float(self.pred_fat[idx]),
            "pred_lean": float(self.pred_lean[idx]),
            "mean_vector": [5.5],
            "pstate": None,
        }

    def train(self, train_records, round_actual=None):
        return {}


# ------------------------------------------------------------------ evaluation


def evaluate_phys_candidate(seq, probes, expected, label="cand"):
    """Evaluate one physics candidate sequence: gate (the reused
    evaluate_phys all-7 gate), physics numbers (phys_score,
    per-probe bounty 0..7, pass/dim/deriv rates), complexity vector
    (N, L, D) and size N+L. Returns an eval dict mirroring the code
    evaluate_code_candidate shape."""
    seq = tuple(seq)
    ev = evaluate_phys(seq, probes, expected)
    vec = phys_complexity_vector(seq, probes, expected)
    ok, why = phys_gate(seq, probes, expected)
    assert ok == ev["gate"], "gate mismatch between phys_gate and evaluate_phys"
    return {
        "label": label,
        "seq": seq,
        "vector": vec,
        "size": vec[0] + vec[1],
        "gate_pass": ok,
        "gate_reason": why,
        "phys_score": ev["phys_score"],
        "phys_bounty": ev["bounty"],
        "pass_rate": ev["pass_rate"],
        "dim_ok": ev["dim_ok"],
        "deriv_resolved": ev["deriv_resolved"],
        "per_probe": {p: {"pass": ev["per"][p]["pass"],
                          "dim_ok": ev["per"][p]["dim_ok"],
                          "deriv_resolved": ev["per"][p]["deriv_resolved"],
                          "bounty": ev["per"][p]["bounty"]}
                      for p in PHYS_ORDER},
        "kills": ev["kills"],
        "prefix": ev["prefix"],
        "pareto_improves_on_base": None,  # filled in by the tournament
        "bounty": None,  # filled in by the tournament (yardstick-relative)
    }


# ------------------------------------------------------------------ candidates


def phys_micro_candidates(base_seq, donor_seq, rng, k=3):
    """Three fattening candidates: small mutations of the base via
    the loop's own generate_batch (point edit / crossover / macro
    insert). Retries until k distinct candidates are found."""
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


# Micro stall guard (mirrors abc_tournament.micro_candidates_guarded
# and code_abc_tournament.code_micro_candidates_guarded). Mutations
# of a gate-passing champion pass 10-11/12, so the guard rarely
# fires — but a bad batch of 3 with no gate-passer must not stall
# the cycle silently.
GUARD_EXTRA_DRAWS = 24  # stage 1: extra base-preserving draws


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


def phys_micro_candidates_guarded(base_seq, donor_seq, rng, k=3,
                                  probes=None, expected=None):
    """phys_micro_candidates plus the stall guard. Returns
    (cands, info). info['mode'] is explicit, never silent:
      'standard'    the standard batch already had a gate-passer
      'extension'   stage 1: extra base-preserving draws (rng)
      'enumeration' stage 2: each VOCAB move appended/prepended
      'no_passer'   stage 3 FALLBACK: nothing passed; the original
                    batch is returned, the micro tournament will
                    have no eligible winner and the base stays
                    champion (micro accuracy None)
    Passers found by stages 1/2 REPLACE non-passers in the batch
    (passers first); the gate itself is untouched and the net still
    picks the winner among the 3 on its own prediction."""
    base_seq = tuple(base_seq)
    cands = phys_micro_candidates(base_seq, donor_seq, rng, k)
    info = {"mode": "standard", "extra_draws": 0,
            "base_len": len(base_seq)}
    if len(cands) < k:
        while len(cands) < k:
            cands.append(base_seq)
    if probes is None:
        return cands, info

    def passes(c):
        return phys_gate(c, probes, expected)[0]

    if any(passes(c) for c in cands):
        return cands, info
    seen = set(cands) | {base_seq}
    found = []
    # Stage 1: rng-driven base-preserving extensions.
    for _ in range(GUARD_EXTRA_DRAWS):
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
    is always among them. Pads with drop-two variants if the
    sequence is short."""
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
    if len(out) < k and len(fat_seq) >= 3:
        for i in range(len(fat_seq)):
            for j in range(i + 1, len(fat_seq)):
                cand = tuple(x for t, x in enumerate(fat_seq)
                             if t not in (i, j))
                if cand and cand != fat_seq and cand not in out:
                    out.append(cand)
                if len(out) >= k:
                    break
            if len(out) >= k:
                break
    return out[:k]


def _banked_macros(fat_seq, drops, bank=None):
    """Banked macros as single-item sequences (math ABC macro phase:
    bank entries, highest punch first), distinct from the fat
    champion and from the drop-one variants. Empty while the bank
    is empty — Engine P's bank starts at 0."""
    fat_seq = tuple(fat_seq)
    names = []
    if bank is not None:
        names += sorted(bank.entries.keys(),
                        key=lambda n: -bank.entries[n]["punch"])
    out = []
    for name in names:
        cand = (name,)
        if cand != fat_seq and cand not in drops and cand not in out:
            out.append(cand)
    return out


def phys_macro_candidates(fat_seq, k=3, bank=None):
    """Macro candidates: simplifications of the fattest champion.
    Without a bank this is drop-one variants only (up to k). With
    bank entries, 2 drop-one + 1 banked macro (math ABC pattern).
    Pads with the fat champion itself (unchanged: a valid
    gate-passer representing 'no simplification') when drops run
    short, so the tournament always has k candidates."""
    fat_seq = tuple(fat_seq)
    drops = _drop_one_variants(fat_seq, k)
    banked = _banked_macros(fat_seq, drops, bank=bank)
    if banked and len(drops) >= 2:
        out = (drops[:2] + banked[:1])[:k]
    else:
        out = (drops + banked)[:k]
    out = list(out)
    while len(out) < k:
        out.append(fat_seq)
    return out[:k]


# ------------------------------------------------------------------ tournament


class PhysABCTournament:
    """One physics ABC tournament: three candidate sequences compete,
    the net picks the winner. yardstick 'fat' picks the highest
    PREDICTED fat; 'lean' picks the highest PREDICTED lean. Only
    gate-passers are eligible. If none pass, the base remains
    champion (winner None). Mirrors the code ABCTournament."""

    def __init__(self, predictor, probes, expected):
        self.predictor = predictor
        self.probes = probes
        self.expected = expected

    def run(self, base_seq, candidates, yardstick, label=""):
        assert yardstick in ("fat", "lean")
        assert len(candidates) == 3, "a physics ABC tournament has exactly 3 candidates"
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
        preds = [self.predictor.predict(c, base_seq, base_context)
                 for c in cands]
        # 2. Evaluate all three (measurement, after prediction).
        evals = [evaluate_phys_candidate(c, self.probes, self.expected,
                                         label=f"{label}-{i}")
                 for i, c in enumerate(cands)]
        base_vec = phys_complexity_vector(base_seq, self.probes,
                                          self.expected)
        base_size = base_vec[0] + base_vec[1]
        for e in evals:
            e["pareto_improves_on_base"] = dominates(e["vector"], base_vec)
            if yardstick == "lean":
                improves = e["pareto_improves_on_base"]
            else:
                improves = e["size"] > base_size
            e["bounty"] = phys_bounty(e["gate_pass"], improves)
        # 3. Eligibility: gate-passers only.
        eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
        # 4. Winner: best PREDICTED score among the eligible (ties -> lowest index).
        winner_idx = None
        if eligible:
            winner_idx = max(eligible, key=lambda i: (preds[i][key], -i))
        # 5. Prediction accuracy: 1.0 if the net's winner is also the
        #    measured-best eligible candidate, else 0.0.
        #    Fat: measured-best = biggest size (N+L). Lean:
        #    measured-best = the candidate that Pareto-dominates all
        #    other eligible candidates on (N, L, D), if one exists;
        #    else the lowest N (tiebreak lowest L, then lowest D).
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
                        key=lambda i: (evals[i]["vector"][0],
                                       evals[i]["vector"][1],
                                       evals[i]["vector"][2], i))
            accuracy = 1.0 if winner_idx == measured_best_idx else 0.0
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
            "train_records": [],
        }


# ------------------------------------------------------------------ cycle


def run_phys_fat_lean_cycle(base_seq, predictor, probes, expected,
                            donor_seq=DONOR_D0, rng=None, rounds=4,
                            label="cycle", bank=None, seed=11):
    """One fat-then-lean cycle for physics: each round runs a micro
    tournament (fat yardstick, picks the fattest sequence) then a
    macro tournament (lean yardstick, takes the fattest sequence and
    makes it lean). The next round starts from the lean champion.
    Each round, evaluated variants with kills==0 and fired prefix>=3
    are offered to the DiversePhysBank via mint() (the Engine P
    pattern); the per-round bank snapshot records what banked. The
    bank is uninstalled at the end of the cycle (its PHYS* names
    leave the global MACROS, so cycles do not leak into each other);
    snapshots in the records preserve the bank state. Returns a list
    of per-round records."""
    base = tuple(base_seq)
    if rng is None:
        rng = random.Random(seed)
    tournament = PhysABCTournament(predictor, probes, expected)
    if bank is None:
        bank = DiversePhysBank(cap=8, prefix="PHYS")
    bank.probes = probes
    records = []
    try:
        for rno in range(1, rounds + 1):
            # MICRO: fatten (guarded).
            micros, micro_gen = phys_micro_candidates_guarded(
                base, donor_seq, rng, k=3, probes=probes, expected=expected)
            if len(micros) < 3:
                raise RuntimeError(f"round {rno}: only {len(micros)} micro candidates")
            micro = tournament.run(base, micros, "fat",
                                   label=f"{label}-r{rno}-micro")
            micro["generation"] = micro_gen
            fat_champ = micro["winner_seq"] if micro["winner_seq"] is not None else base
            fat_eval = evaluate_phys_candidate(fat_champ, probes, expected,
                                               label=f"{label}-r{rno}-fat")
            # MACRO: lean the fattest sequence.
            macros = phys_macro_candidates(fat_champ, k=3, bank=bank)
            macro = tournament.run(fat_champ, macros, "lean",
                                   label=f"{label}-r{rno}-macro")
            lean_champ = macro["winner_seq"] if macro["winner_seq"] is not None else fat_champ
            lean_eval = evaluate_phys_candidate(lean_champ, probes, expected,
                                                label=f"{label}-r{rno}-lean")
            # Bank: offer fired prefixes of this round's evaluated
            # variants to mint() (Engine P pattern). A variant counts
            # if it killed nothing and its fired prefix is >= 3 long.
            pool = []
            for ev in micro["evals"] + macro["evals"]:
                if ev["kills"] == 0:
                    ex = expand_sequence(list(ev["seq"]))
                    L = min(ev["prefix"], len(ex))
                    if L >= 3:
                        pool.append(tuple(ex[:L]))
            banked = mint(pool, probes, bank, rno, min_fire=BANK_MIN_FIRE)
            # Train the net (no-op for the V1 PhysPredictor).
            if hasattr(predictor, "train"):
                predictor.train([], round_actual=None)
            records.append({
                "round": rno,
                "base_in": base,
                "base_vector": phys_complexity_vector(base, probes, expected),
                "micro": micro,
                "fat_champ": fat_champ,
                "fat_vector": fat_eval["vector"],
                "fat_eval": fat_eval,
                "macro": macro,
                "lean_champ": lean_champ,
                "lean_vector": lean_eval["vector"],
                "lean_eval": lean_eval,
                "banked_this_round": list(banked),
                "bank_snapshot": bank.snapshot(),
            })
            base = lean_champ
    finally:
        # The cycle owns the bank for the run (even a caller-passed
        # one: its entries live in the global MACROS and must not
        # leak into later runs). Snapshots in `records` preserve the
        # bank state.
        bank.uninstall()
    return records
