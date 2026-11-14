#!/usr/bin/env python3
"""Layer 3 (supermacro) — a tournament over entire MODELS (Adrian's
design, 2026-11-10).

The architecture, one level up:
  Layer 1 (micro): tournament over SEQUENCES (equations), fat.
  Layer 2 (macro): tournament over SEQUENCES, lean (profit).
  Layer 3 (supermacro): tournament over MODELS (entire nets).
  The models are lazy — they do not improve on their own — so the
  tournament forces them to get better, one level up from the
  sequence tournaments.

The layer-3 round (Adrian's words, restated):
  1. SPAWN many Mutagen models (variants of the base net).
  2. MUTATE an aspect of their brains (something that controls the
     neural net). The mutation is facilitated by our very own Mutagen
     model: the base policy picks a move, and that move's identity
     seeds the perturbation of the variant's weights.
  3. Each mutated model produces PRODUCTS. The products are the
     STRIP SEQUENCE SCORES: each model's scores on each domain/engine
     pair (the domain x domain table — the same strips as
     cross_domain_strips.py).
  4. Score those products on a MULTIDIMENSIONAL GRAPH where every
     axis represents an engine (one axis per engine: math, code, ...;
     calculus and physics are axes with "no data yet"). The graph is
     a gradient of colors, darkest = best.
  5. THE GATE: take a model's strip scores and compare them against
     the other variants of Mutagen. The model with the best scores
     (darkest on the gradient) passes the gate and wins. The winner
     becomes the next base model.

V1 SIMPLIFICATIONS (documented, not hidden):
  - THE BRAIN is the policy's weights (the MovePickerPolicy MLP
    parameters: W1, b1, W2, b2). The mutation is a Gaussian
    perturbation of those weights (sigma 0.1), seeded by the move the
    base policy picks. The move ONLY seeds/identifies the
    perturbation — there is NO mapping from move names to
    perturbation magnitudes (no claim that EXPAND_POW means a big
    perturbation and COLLECT a small one). A full "Mutagen
    transforms the brain as an expression" is NOT implemented: it is
    blocked on the expr language lacking clamp/log/tanh/softmax/
    matmul nodes (the "probes = the model's own architecture"
    direction, still open).
  - THE PRODUCTS are strip scores computed LIVE per variant: the
    variant runs the net-picks-the-move cycle on math
    (run_net_move_cycle) and a code-side net-move cycle built here
    (run_code_move_cycle, same shape: the policy picks code moves,
    the tournament picks the measured-best). The code cycle is new
    machinery in this file because no code-side net-move cycle
    existed — the code ABC tournament uses a fixed heuristic
    predictor, not a policy. The code state has the SAME 57-dim
    layout as the math state (pos, last-move one-hot, distinct,
    expanded, yardstick flag, base_len, base_bounty, base_size) so
    the SAME brain (same weights) runs on both engines; the state
    features are computed per-engine (math: expand_sequence; code:
    fraction of steps that changed the program).
  - THE CODE AXIS uses the variant's own live scores (gate-pass and
    win vs a shadow random policy, same as math). The cross-domain
    ZERO-SHOT scores (math-trained on code, code-trained on math)
    are NOT computed per variant in V1 — the variant's brain is
    trained on both engines during scoring, so a clean zero-shot
    split is not well-defined — and are reported instead as the
    BASELINE from cross_domain_net_results.json (math->code 0.0625,
    code->math 0.375) for comparison.
  - SCORING TRAINS the policy in place (REINFORCE in the cycles).
    The tournament scores variants that are then discarded except
    the winner, so in-place training is intended. The base is scored
    on a COPY each round, so the base itself is never trained by
    scoring; the winner's trained weights carry forward as the next
    base. The math cycle runs before the code cycle within one
    scoring call, so the code scores are measured on a brain already
    trained on math in that call (documented order effect).
  - The code cycle has no SimplifyBank (banking is a separate
    question from the tournament) and no shadow-random code baseline
    beyond the paired win rate.

Constraints (from the brief):
  - Do NOT modify any existing file. Reuse MovePickerPolicy,
    run_net_move_cycle, the gate, the Marketplace, VOCAB, the code
    gate/evaluation, and the code moves via import.
  - Do NOT rebuild the retired three-net ABC layer or the standalone
    arena (v1/v2/v3). Layer 3 is a tournament over MODELS in the
    live loop, not a rebuild of the arena.
  - Deterministic runs use PYTHONHASHSEED=0.
"""
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from code_abc_tournament import code_bounty, code_gate, evaluate_code_candidate
from code_bloat import BLOAT_FNS, generate_challenge
from code_complexity import complexity_vector, dominates
from code_simplify_moves import ALL_MOVE_NAMES, move_results
from expr import node_count, render
from moves import VOCAB
from mutation import SEED_M0
from net_picks_move import (
    MAX_LEN, N_ACTIONS, N_MOVES, STOP_IDX, MovePickerPolicy,
    UniformMovePolicy,
    _rewards, _train_on_tournament, base_stats_of, run_net_move_cycle,
    state_features,
)
from run_design_b import build_probes

# ---------------------------------------------------------------- constants

MUTATION_SIGMA = 0.1       # Gaussian perturbation scale on the weights
CODE_MAX_LEN = 3           # code builds apply at most 3 moves (M0 is 3)
CODE_MOVES = tuple(ALL_MOVE_NAMES)            # 8 simplification moves
BLOAT_NAMES = tuple(sorted(BLOAT_FNS.keys()))  # 9 bloat moves
ENGINES = ("math", "code")  # axes with data in V1; calculus and
                            # physics are axes with "no data yet"
CODE_CLEAN = "C1"           # base code program (same as the code ABC runs)
CODE_FAMILY = "mixed"


# ---------------------------------------------------------------- the brain

def copy_policy(policy):
    """Deep copy of a MovePickerPolicy (weights + Adam state)."""
    new = MovePickerPolicy(seed=0, hidden=policy.hidden, lr=policy.lr)
    new.params = {k: v.copy() for k, v in policy.params.items()}
    new._m = {k: v.copy() for k, v in policy._m.items()}
    new._v = {k: v.copy() for k, v in policy._v.items()}
    new._t = policy._t
    return new


def weights_equal(p1, p2):
    """True if two policies have identical weights (all four arrays)."""
    return all(np.array_equal(p1.params[k], p2.params[k])
               for k in p1.params)


def mutate_brain(base_policy, move_idx, sigma=MUTATION_SIGMA, rng_seed=0):
    """A mutated brain: the base's weights plus Gaussian noise, seeded
    by the move index. Deterministic given (base weights, move_idx,
    sigma, rng_seed). The new variant starts with fresh Adam state
    (zeros, t=0) — it is a new brain, not a continuation of the
    base's optimizer. The move ONLY seeds/identifies the perturbation;
    its magnitude is the fixed sigma for every move."""
    effective_seed = (int(rng_seed) * 1009 + int(move_idx) * 9176) % (2 ** 31)
    rs = np.random.RandomState(effective_seed)
    new = MovePickerPolicy(seed=0, hidden=base_policy.hidden,
                           lr=base_policy.lr)
    new.params = {k: v + sigma * rs.randn(*v.shape)
                  for k, v in base_policy.params.items()}
    new._m = {k: np.zeros_like(v) for k, v in new.params.items()}
    new._v = {k: np.zeros_like(v) for k, v in new.params.items()}
    new._t = 0
    return new


def _canonical_state(probes):
    """The state the base policy sees when it picks its mutation move:
    the empty partial, fat yardstick, and the seed sequence M0's
    measured stats. Fixed and documented — the move is sampled from
    the base's own distribution over M0, so the mutation is
    facilitated by Mutagen itself."""
    bstats = base_stats_of(SEED_M0, probes)
    return state_features((), "fat", bstats, MAX_LEN)


def spawn_variants(base_policy, n=4, seed=0, probes=None):
    """Spawn N mutated variants of the base policy. Each variant: the
    base policy samples a move (from the canonical M0 state, with a
    per-variant RNG), and that move's index seeds the Gaussian
    perturbation of the base's weights. Returns a list of dicts
    {policy, move, move_idx, rng_seed}. Deterministic given
    (base weights, n, seed)."""
    if probes is None:
        probes = build_probes()
    state = _canonical_state(probes)
    variants = []
    for i in range(n):
        rng = random.Random(seed * 1000 + i)
        action = int(base_policy.pick(state, rng, greedy=False))
        move = VOCAB[action] if action < len(VOCAB) else "STOP"
        rng_seed = seed * 1000003 + action * 9176 + i
        vp = mutate_brain(base_policy, action, rng_seed=rng_seed)
        variants.append({"policy": vp, "move": move, "move_idx": action,
                         "rng_seed": rng_seed})
    return variants


# ---------------------------------------------------------------- code side

def code_state_features(actions, changed, yardstick, base_prog,
                        max_len=CODE_MAX_LEN):
    """57-dim state for one code build step — the SAME layout as
    net_picks_move.state_features (pos, last-move one-hot over 50,
    distinct, expanded, yardstick flag, base_len, base_bounty,
    base_size) so the same brain runs on both engines. The one-hot
    width tracks N_MOVES (imported from net_picks_move), so this
    stays in step when VOCAB grows. The features
    are computed per-engine: 'expanded' is the fraction of steps so
    far that changed the program (the code analogue of the math
    expanded-singles count); base_len/base_size come from the base
    program's node count."""
    actions = tuple(actions)
    pos = len(actions) / float(max_len)
    last = np.zeros(N_MOVES)
    if actions and actions[-1] < N_MOVES:
        last[actions[-1]] = 1.0
    distinct = len(set(actions)) / float(max_len)
    expanded = changed / float(max_len)
    yflag = 0.0 if yardstick == "fat" else 1.0
    n = node_count(base_prog)
    return np.concatenate([
        np.array([pos]),
        last,
        np.array([distinct, expanded, yflag, n / 30.0, 0.0, n / 300.0]),
    ])


def _code_move_for_action(action, yardstick):
    """The code move a policy action maps to. Fat builds pick among
    the 9 bloat moves; lean builds pick among the 8 simplification
    moves. Action 50 is STOP (handled by the caller). Multiple
    actions map to the same move (51 actions, 8-9 moves); the
    policy's distribution over actions induces a distribution over
    moves. Documented mapping, no invented per-move meaning."""
    if yardstick == "fat":
        return BLOAT_NAMES[action % len(BLOAT_NAMES)]
    return CODE_MOVES[action % len(CODE_MOVES)]


def _apply_code_move(prog, move, yardstick, rng):
    """Apply one code move to a program. Fat: a bloat function
    (returns a program or None). Lean: a simplification move via
    move_results (returns a list; take the lowest-node-count result,
    the leanest). On no result / exception, the program is unchanged
    (a no-op step — the gate in the tournament still judges it)."""
    try:
        if yardstick == "fat":
            out = BLOAT_FNS[move](prog, rng)
            return prog if out is None else out
        outs = move_results(prog, move)
        if not outs:
            return prog
        return min(outs, key=lambda c: (node_count(c), render(c)))
    except Exception:
        return prog


def build_code_program(policy, base_prog, yardstick, max_len=CODE_MAX_LEN,
                       rng=None, greedy=False):
    """Build one code program step by step, entirely by the policy's
    move picks — the code analogue of build_sequence. Returns
    (program, steps) where steps is a list of (state, action) for
    REINFORCE. STOP is masked at step 0 (a program needs at least
    one move), exactly as in build_sequence."""
    if rng is None:
        rng = random.Random(0)
    reset = getattr(policy, "reset", None)
    if callable(reset):
        reset()
    prog = base_prog
    actions = []
    steps = []
    changed = 0
    for t in range(max_len):
        state = code_state_features(actions, changed, yardstick, base_prog,
                                    max_len)
        action = int(policy.pick(state, rng, greedy=greedy))
        if t == 0 and action == STOP_IDX:
            probs = np.asarray(policy.probs(state), dtype=float).copy()
            probs[STOP_IDX] = 0.0
            action = int(np.argmax(probs))
        if action == STOP_IDX:
            break
        move = _code_move_for_action(action, yardstick)
        new_prog = _apply_code_move(prog, move, yardstick, rng)
        if render(new_prog) != render(prog):
            changed += 1
        prog = new_prog
        steps.append((state, action))
        actions.append(action)
    return prog, steps


def _code_beats(net_eval, rand_eval, yardstick):
    """Paired win for code: 1.0 if the net champion beats the random
    champion, 0.5 on a tie (or when neither passes), 0.0 if worse.
    Fat: bigger node count wins. Lean: a Pareto-dominating program
    wins; otherwise lower node count wins. (The math _beats uses
    profit for lean; code has no profit, so the lean comparison is
    the Pareto/lowest-N rule, the same rule the code tournament
    itself uses for measured-best.)"""
    if net_eval is None and rand_eval is None:
        return 0.5
    if net_eval is None:
        return 0.0
    if rand_eval is None:
        return 1.0
    if yardstick == "fat":
        nv, rv = net_eval["size"], rand_eval["size"]
        if nv > rv:
            return 1.0
        if nv < rv:
            return 0.0
        return 0.5
    if dominates(net_eval["vector"], rand_eval["vector"]):
        return 1.0
    if dominates(rand_eval["vector"], net_eval["vector"]):
        return 0.0
    if net_eval["size"] < rand_eval["size"]:
        return 1.0
    if net_eval["size"] > rand_eval["size"]:
        return 0.0
    return 0.5


class CodeMoveTournament:
    """A tournament over 3 POLICY-BUILT code programs. No prediction
    step — the net already acted by picking the moves. The winner is
    the measured-best among gate-passers (fat: biggest node count;
    lean: the program that Pareto-dominates all other eligible
    candidates, if one exists, else the lowest node count) — the same
    measured-best rule as CodeABCTournament. If none pass, the
    tournament stalls and the base stays champion."""

    def run(self, base_prog, programs, yardstick, label=""):
        assert yardstick in ("fat", "lean")
        assert len(programs) == 3, "a tournament has exactly 3 programs"
        evals = [evaluate_code_candidate(p, base_prog, label=f"{label}-{i}")
                 for i, p in enumerate(programs)]
        base_vec = complexity_vector(base_prog)
        for e in evals:
            if yardstick == "lean":
                improves = e["pareto_improves_on_base"]
            else:
                improves = e["size"] > base_vec[0]
            e["bounty"] = code_bounty(e["gate_pass"], improves)
        eligible = [i for i, e in enumerate(evals) if e["gate_pass"]]
        winner_idx = None
        if eligible:
            if yardstick == "fat":
                winner_idx = max(eligible,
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
                    winner_idx = dom
                else:
                    winner_idx = min(eligible,
                                     key=lambda i: (evals[i]["size"], i))
        rewards = _rewards(evals, winner_idx)
        return {
            "label": label,
            "yardstick": yardstick,
            "base_prog": base_prog,
            "programs": list(programs),
            "evals": evals,
            "eligible": eligible,
            "winner_idx": winner_idx,
            "winner_prog": programs[winner_idx] if winner_idx is not None else None,
            "rewards": rewards,
            "gate_pass_count": len(eligible),
            "stall": winner_idx is None,
        }


def _random_code_programs(policy, base_prog, yardstick, max_len, rng, k=3):
    """k programs built by the shadow random policy (uniform)."""
    return [build_code_program(policy, base_prog, yardstick,
                               max_len=max_len, rng=rng)[0]
            for _ in range(k)]


def run_code_move_cycle(base_prog, policy, rng, rounds=4, label="cycle",
                        max_len=CODE_MAX_LEN):
    """Fat-then-lean code cycle where the NET picks the moves — the
    code analogue of run_net_move_cycle. Each round: micro (the net
    builds 3 bloat programs, fat yardstick) -> macro (the net builds
    3 simplification programs from the fat champion, lean yardstick).
    The lean champion becomes the next base. A shadow uniform-random
    policy builds 3 from the same base in each tournament for the
    paired comparison. Returns a list of per-round records with the
    same fields as run_net_move_cycle (micro/macro gate-pass counts
    out of 3, micro/macro win vs random, stall flags)."""
    base = base_prog
    tourney = CodeMoveTournament()
    rand_policy = UniformMovePolicy()
    records = []
    for rno in range(1, rounds + 1):
        # MICRO: the net builds 3 bloat programs (fat yardstick).
        micro_built = [build_code_program(policy, base, "fat",
                                          max_len=max_len, rng=rng)
                       for _ in range(3)]
        micro = tourney.run(base, [p for p, _ in micro_built], "fat",
                            label=f"{label}-r{rno}-micro")
        _train_on_tournament(policy, micro_built, micro)
        fat_champ = micro["winner_prog"] if micro["winner_prog"] is not None else base
        fat_eval = (micro["evals"][micro["winner_idx"]]
                    if micro["winner_idx"] is not None else
                    evaluate_code_candidate(base, base))
        if fat_eval.get("bounty") is None:
            # Stall fallback: the base evaluated against itself. The
            # bounty is None until the tournament fills it in, so fill
            # it here (gate-pass, no improvement on itself).
            fat_eval["bounty"] = code_bounty(fat_eval["gate_pass"], False)
        rand_micro_progs = _random_code_programs(rand_policy, base, "fat",
                                                 max_len, rng)
        rand_micro = tourney.run(base, rand_micro_progs, "fat",
                                 label=f"{label}-r{rno}-rand-micro")
        rand_fat_eval = (rand_micro["evals"][rand_micro["winner_idx"]]
                         if rand_micro["winner_idx"] is not None else None)
        micro_win = _code_beats(
            micro["evals"][micro["winner_idx"]] if micro["winner_idx"] is not None else None,
            rand_fat_eval, "fat")
        # MACRO: the net builds 3 simplification programs (lean).
        macro_built = [build_code_program(policy, fat_champ, "lean",
                                          max_len=max_len, rng=rng)
                       for _ in range(3)]
        macro = tourney.run(fat_champ, [p for p, _ in macro_built], "lean",
                            label=f"{label}-r{rno}-macro")
        _train_on_tournament(policy, macro_built, macro)
        lean_champ = macro["winner_prog"] if macro["winner_prog"] is not None else fat_champ
        lean_eval = (macro["evals"][macro["winner_idx"]]
                     if macro["winner_idx"] is not None else fat_eval)
        rand_macro_progs = _random_code_programs(rand_policy, fat_champ,
                                                 "lean", max_len, rng)
        rand_macro = tourney.run(fat_champ, rand_macro_progs, "lean",
                                 label=f"{label}-r{rno}-rand-macro")
        rand_lean_eval = (rand_macro["evals"][rand_macro["winner_idx"]]
                          if rand_macro["winner_idx"] is not None else None)
        macro_win = _code_beats(
            macro["evals"][macro["winner_idx"]] if macro["winner_idx"] is not None else None,
            rand_lean_eval, "lean")
        records.append({
            "round": rno,
            "base_in": render(base),
            "base_vector": list(complexity_vector(base)),
            "fat_champ": render(fat_champ),
            "fat_size": int(fat_eval["size"]),
            "fat_bounty": float(fat_eval["bounty"]),
            "fat_gate": bool(fat_eval["gate_pass"]),
            "micro_gate_pass": int(micro["gate_pass_count"]),
            "micro_stall": bool(micro["stall"]),
            "micro_win": float(micro_win),
            "rand_micro_gate_pass": int(rand_micro["gate_pass_count"]),
            "lean_champ": render(lean_champ),
            "lean_size": int(lean_eval["size"]),
            "lean_bounty": float(lean_eval["bounty"]),
            "lean_gate": bool(lean_eval["gate_pass"]),
            "macro_gate_pass": int(macro["gate_pass_count"]),
            "macro_stall": bool(macro["stall"]),
            "macro_win": float(macro_win),
            "rand_macro_gate_pass": int(rand_macro["gate_pass_count"]),
        })
        base = lean_champ
    return records


# ---------------------------------------------------------------- strip scores

def score_variant(policy, seeds=(11, 22), math_rounds=4, code_rounds=4):
    """A variant's PRODUCTS: its strip sequence scores. The variant
    runs the net-picks-the-move cycle on math and the code-side
    net-move cycle on code. Returns strip scores in [0,1]:
      math_gate_pass / math_win  (math cycle, both seeds)
      code_gate_pass / code_win  (code cycle, both seeds)
      math_axis = mean(math_gate_pass, math_win)
      code_axis = mean(code_gate_pass, code_win)
      mean = mean(math_axis, code_axis)  — the variant's point on the
        multidimensional graph, one axis per engine.
    Gate-pass is the mean gate-pass count out of 3 per tournament
    (micro+macro, all rounds, all seeds). Win is the mean paired win
    vs the shadow random policy (0/0.5/1 per tournament). NOTE: this
    TRAINS the policy in place (REINFORCE in the cycles). The math
    cycle runs before the code cycle, so the code scores are measured
    on a brain already trained on math in this call (documented
    order effect). Calculus and physics are axes with no data yet."""
    probes = build_probes()
    math_recs = []
    for s in seeds:
        rng = random.Random(s)
        math_recs += run_net_move_cycle(SEED_M0, policy, probes, rng,
                                        rounds=math_rounds,
                                        label=f"v-s{s}", max_len=MAX_LEN)
    n_m = len(math_recs)
    math_gp = sum(r["micro_gate_pass"] + r["macro_gate_pass"]
                  for r in math_recs) / (6.0 * n_m) if n_m else 0.0
    math_win = sum(r["micro_win"] + r["macro_win"]
                   for r in math_recs) / (2.0 * n_m) if n_m else 0.0
    code_recs = []
    for s in seeds:
        rng = random.Random(s)
        bloated, _ = generate_challenge(CODE_CLEAN, CODE_FAMILY, s)
        code_recs += run_code_move_cycle(bloated, policy, rng,
                                         rounds=code_rounds,
                                         label=f"v-code-s{s}")
    n_c = len(code_recs)
    code_gp = sum(r["micro_gate_pass"] + r["macro_gate_pass"]
                  for r in code_recs) / (6.0 * n_c) if n_c else 0.0
    code_win = sum(r["micro_win"] + r["macro_win"]
                   for r in code_recs) / (2.0 * n_c) if n_c else 0.0
    math_axis = (math_gp + math_win) / 2.0
    code_axis = (code_gp + code_win) / 2.0
    return {
        "math_gate_pass": round(math_gp, 4),
        "math_win": round(math_win, 4),
        "code_gate_pass": round(code_gp, 4),
        "code_win": round(code_win, 4),
        "math_axis": round(math_axis, 4),
        "code_axis": round(code_axis, 4),
        "mean": round((math_axis + code_axis) / 2.0, 4),
        "math_records": math_recs,
        "code_records": code_recs,
    }


def strip_scores_jsonable(scores):
    """The strip scores without the (large) per-round records."""
    return {k: v for k, v in scores.items()
            if k not in ("math_records", "code_records")}


# ---------------------------------------------------------------- ranking

def rank_variants(scored):
    """Rank variants by mean strip score, best first. The gradient:
    darkest = best. darkness = the mean strip score in [0,1]; the
    gray hex is 0 (black) at 1.0 and 255 (white) at 0.0. Returns the
    ranked list of dicts (each with mean, darkness, gray_hex)."""
    ranked = sorted(scored, key=lambda v: v["scores"]["mean"], reverse=True)
    out = []
    for v in ranked:
        m = float(v["scores"]["mean"])
        g = int(round(255 * (1.0 - m)))
        out.append(dict(v, mean=m, darkness=m,
                        gray_hex="#%02x%02x%02x" % (g, g, g)))
    return out


# ---------------------------------------------------------------- tournament

def supermacro_tournament(base_policy, variants=4, seed=0, seeds=(11, 22),
                          math_rounds=4, code_rounds=4):
    """One layer-3 round: spawn N variants from the base, score each
    (and the base, on a copy, so the base itself is never trained by
    scoring), rank them on the multidimensional graph, and apply THE
    GATE: the variant with the best strip scores (darkest on the
    gradient, highest mean) passes the gate and wins. Returns the
    round record (base scores, variants, ranking, winner, margin)."""
    base_scores = score_variant(copy_policy(base_policy), seeds=seeds,
                                math_rounds=math_rounds,
                                code_rounds=code_rounds)
    spawned = spawn_variants(base_policy, n=variants, seed=seed)
    scored = []
    for v in spawned:
        s = score_variant(v["policy"], seeds=seeds,
                          math_rounds=math_rounds, code_rounds=code_rounds)
        scored.append({"move": v["move"], "move_idx": v["move_idx"],
                       "rng_seed": v["rng_seed"], "policy": v["policy"],
                       "scores": s})
    ranked = rank_variants(scored)
    winner = ranked[0]
    margin = (round(winner["mean"] - ranked[1]["mean"], 4)
              if len(ranked) > 1 else None)
    return {
        "base_scores": strip_scores_jsonable(base_scores),
        "variants": [{
            "move": v["move"], "move_idx": v["move_idx"],
            "scores": strip_scores_jsonable(v["scores"]),
            "mean": v["mean"], "darkness": v["darkness"],
            "gray_hex": v["gray_hex"],
        } for v in ranked],
        "winner_move": winner["move"],
        "winner_mean": winner["mean"],
        "winner_scores": strip_scores_jsonable(winner["scores"]),
        "margin": margin,
        "winner_policy": winner["policy"],
    }


def run_supermacro_cycle(base_policy, rounds=2, variants=4, seed=0,
                         seeds=(11, 22), math_rounds=4, code_rounds=4):
    """Multiple layer-3 rounds. The winner of each round becomes the
    base of the next round (its TRAINED weights — the winner was
    trained during scoring, and that training carries forward).
    Returns a list of per-round records (with the winner's policy
    kept in-memory under 'winner_policy' for the next round; callers
    that serialize must drop it)."""
    base = base_policy
    round_records = []
    for rno in range(1, rounds + 1):
        rec = supermacro_tournament(base, variants=variants,
                                    seed=seed * 100 + rno, seeds=seeds,
                                    math_rounds=math_rounds,
                                    code_rounds=code_rounds)
        rec["round"] = rno
        round_records.append(rec)
        base = rec["winner_policy"]
    return round_records
