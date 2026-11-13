#!/usr/bin/env python3
"""code_mutation: batch generation for the CODE shipped loop
(code_loop.py). Point edit / crossover / macro insert for code
programs.

Reuses, via import (never redefined):
- the 8 code move names (code_simplify_moves.ALL_MOVE_NAMES) and
  move_results() — the loop's entire move vocabulary;
- code_micro_candidates (code_abc_tournament) as the crossover
  DONOR pool: bloated variants of the base (behavior-preserving by
  construction, gate-checked here anyway);
- code_macro_candidates' sort key (lowest N, then lowest L+B+D,
  then lowest D) for picking one variant per stock move.

CROSSOVER (new — code had none: its "crossover" was only a docstring
comment in code_abc_tournament.py). A crossover splices two parent
programs' Let-bindings / subexpressions. Three splice mechanisms,
tried in rng order, each candidate gate-checked against the round
base (behavior_ok + scope_ok — the gate is the arbiter of
"preserving behavior+scope", exactly as in the rest of the engine):
  1. dead-binding splice: replace the VALUE of an unused Let binding
     in the recipient with a donor subexpression. The binding is
     unused, so the recipient's behavior cannot change through it
     (the value is dropped by Let-inlining in behavior_ok); the
     donor subexpression's free variables must already be free in
     the recipient, so no name can leak in unbound.
  2. Let-node swap: replace a whole Let node in the recipient with
     a Let node from the donor, alpha-renamed to a fresh binding
     name (rename_bound_var) so it cannot shadow or capture
     anything in the recipient.
  3. general subexpression splice: replace a random subexpression
     of the recipient with a random donor subexpression (free-vars
     filtered as in (1)). This is the classic crossover; most such
     swaps change behavior and are rejected by the gate — only a
     gate-passing child is ever returned.
A crossover child is priced as one market item, ("CROSSOVER",): the
market tracks it like a move (base 1.0, +0.2/use), so spamming
crossovers inflates their price like any other move.

CHAINS (multi-move point edits): enumerated exhaustively, not
sampled. A base program has very few simplification sites (seed-11
C1/mixed has 3 point edits total), so random pair sampling finds
nothing; every ordered pair of moves (including same-move pairs)
is tried with first-result application, and every working pair is
extended by one move into triples. First-result application makes a
move sequence a PURE FUNCTION of (base, seq): the crunch step can
re-apply a champion's sequence and reproduce the champion exactly.
That determinism is load-bearing for crunch (code_loop.py).

MACRO INSERT: apply one banked loop-bank combo (a CRUNCH<n> entry:
a tuple of code moves) to the base, first-result per step. The
variant's sequence is the single item (name,) — priced as the
macro's own price, mirroring math (a macro item costs its own
price, not its expansion).

MICRO BATCH (code_micro_batch): point edits (every result of every
move) + chains (pairs/triples, shuffled, capped) + crossovers (one
attempted child per donor) + macro inserts (one per live bank
entry). Deduplicated by render, shuffled, truncated to k. k is a
CAP, not a floor: a lean base may yield fewer than k distinct
variants, and the batch is whatever it is (reported, not padded
with the base — a pad would be a free gate-passer with an empty
sequence and would win on profit by construction).

MACRO VARIANTS (code_macro_variants): single-macro variants only —
one per stock move (its best gate-passing result, lowest N first)
plus one per banked CRUNCH<n> combo. Generation-time gate filter,
like code_macro_candidates: a move with no gate-passing result on
this base contributes no variant.
"""
import itertools
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from expr import Let, node_count, preorder_nodes, render, replace_at_path
from code_abc_tournament import code_gate, code_micro_candidates
from code_complexity import complexity_vector
from code_simplify_moves import (
    ALL_MOVE_NAMES, all_var_names, free_vars, fresh_var_name,
    move_results, rename_bound_var)

# The market item name a crossover child is priced under.
CROSSOVER = "CROSSOVER"

# How many candidates of each splice kind crossover() tries per call.
CROSSOVER_TRIES = 8


# ---------------------------------------------------------------- apply


def apply_move_sequence(prog, seq, rng=None):
    """Apply moves in `seq` to `prog` in order. Each step takes the
    FIRST result when rng is None (deterministic: seq is then a pure
    function of (prog, seq) — the crunch step relies on this), or
    rng.choice(results) when a rng is given. Returns the resulting
    program, or None when any step has no site."""
    cur = prog
    for move in seq:
        try:
            outs = move_results(cur, move)
        except Exception:
            return None
        if not outs:
            return None
        cur = outs[0] if rng is None else rng.choice(outs)
    return cur


# ---------------------------------------------------------------- point edit


def point_edit_variants(prog):
    """Every single-move result on `prog`: [(child, (move,))]. All
    results of all 8 moves (a move can have several sites)."""
    out = []
    for move in ALL_MOVE_NAMES:
        try:
            outs = move_results(prog, move)
        except Exception:
            continue
        for child in outs:
            if render(child) != render(prog):
                out.append((child, (move,)))
    return out


def chain_variants(prog, rng, max_chains=8):
    """Multi-move chains: every ordered pair of moves (including
    same-move pairs) applied first-result, plus triples extending
    each working pair by one move. Shuffled with rng, capped at
    max_chains. Returns [(child, seq)] with len(seq) >= 2 and at
    least... no distinct-type requirement here — the crunch step
    applies that filter, not generation."""
    pairs = []
    for m1, m2 in itertools.product(ALL_MOVE_NAMES, repeat=2):
        child = apply_move_sequence(prog, (m1, m2))
        if child is not None and render(child) != render(prog):
            pairs.append(((m1, m2), child))
    triples = []
    for (m1, m2), inter in pairs:
        for m3 in ALL_MOVE_NAMES:
            child = apply_move_sequence(inter, (m3,))
            if child is not None and render(child) != render(inter):
                triples.append(((m1, m2, m3), child))
    pool = pairs + triples
    rng.shuffle(pool)
    return [(child, seq) for seq, child in pool[:max_chains]]


# ---------------------------------------------------------------- crossover


def _free_vars_ok(donor_node, recipient):
    """True iff every free variable of the donor subexpression is
    already free in the recipient (so splicing it in cannot
    introduce an unbound name)."""
    return free_vars(donor_node) <= free_vars(recipient)


def dead_binding_splices(recipient, donor):
    """All dead-binding splice children: for each unused Let binding
    in the recipient, replace its value with a donor subexpression
    (free-vars filtered). Deterministic order (preorder). The
    recipient's behavior cannot change through an unused binding;
    the gate still checks every child before use."""
    out = []
    donor_nodes = [n for _, n in preorder_nodes(donor)
                   if node_count(n) >= 1]
    for path, node in preorder_nodes(recipient):
        if node._rank != 6:
            continue
        if node.var in free_vars(node.body):
            continue  # binding is used; not dead
        for dnode in donor_nodes:
            if not _free_vars_ok(dnode, recipient):
                continue
            child = replace_at_path(
                recipient, path, Let(node.var, dnode, node.body))
            if render(child) != render(recipient):
                out.append(child)
    return out


def let_swaps(recipient, donor):
    """All Let-node swap children: each donor Let node, alpha-renamed
    to a fresh binding name, replacing each recipient Let node.
    Deterministic order (preorder). Renaming is what keeps the swap
    from shadowing or capturing; the gate still checks each child."""
    out = []
    used = all_var_names(recipient) | all_var_names(donor)
    donor_lets = [n for _, n in preorder_nodes(donor) if n._rank == 6]
    recip_lets = [(p, n) for p, n in preorder_nodes(recipient)
                  if n._rank == 6]
    for dlet in donor_lets:
        fresh = fresh_var_name(used, base="t")
        renamed = rename_bound_var(dlet, dlet.var, fresh)
        used = used | {fresh}
        for path, _ in recip_lets:
            child = replace_at_path(recipient, path, renamed)
            if render(child) != render(recipient):
                out.append(child)
    return out


def general_splices(recipient, donor, rng, n=8):
    """n random general splices: a random recipient subexpression
    replaced by a random donor subexpression (free-vars filtered).
    Most fail the gate; the caller filters."""
    recip_sites = [(p, node) for p, node in preorder_nodes(recipient)]
    donor_nodes = [node for _, node in preorder_nodes(donor)
                   if _free_vars_ok(node, recipient)]
    out = []
    for _ in range(n):
        if not recip_sites or not donor_nodes:
            break
        path, _ = rng.choice(recip_sites)
        dnode = rng.choice(donor_nodes)
        child = replace_at_path(recipient, path, dnode)
        if render(child) != render(recipient):
            out.append(child)
    return out


def crossover(prog_a, prog_b, base_prog, rng, tries=CROSSOVER_TRIES):
    """Splice parents prog_a (recipient) and prog_b (donor). Tries
    dead-binding splices, Let-node swaps and general splices (in
    rng-shuffled mechanism order), gate-checking each candidate
    against base_prog. Returns (child, ("CROSSOVER",)) for the first
    gate-passing child, or None when no tried splice passes. Both
    parents are expected to gate-pass vs base_prog themselves (the
    caller guarantees that for donors; the recipient is the base or
    a gate-passing variant)."""
    cands = []
    cands.extend(dead_binding_splices(prog_a, prog_b))
    cands.extend(let_swaps(prog_a, prog_b))
    cands.extend(general_splices(prog_a, prog_b, rng, n=tries))
    rng.shuffle(cands)
    for child in cands[:tries * 3]:
        ok, _ = code_gate(base_prog, child)
        if ok:
            return child, (CROSSOVER,)
    return None


# ---------------------------------------------------------------- batches


def code_micro_batch(base, rng, k, bank):
    """Free variants from `base` for the micro phase: point edits +
    chains + crossovers (donors are bloated variants of the base) +
    macro inserts (one per live bank entry). Deduplicated by render,
    shuffled, truncated to k (k is a cap, not a floor). Returns
    [(prog, seq)] where seq is the move sequence that produced the
    variant (("CROSSOVER",) for crossovers, (name,) for macro
    inserts)."""
    pool = []
    seen = {render(base)}

    def _add(prog, seq):
        key = render(prog)
        if key not in seen:
            seen.add(key)
            pool.append((prog, seq))

    for child, seq in point_edit_variants(base):
        _add(child, seq)
    for child, seq in chain_variants(base, rng):
        _add(child, seq)
    try:
        donors = code_micro_candidates(base, rng, k=3)
    except Exception:
        donors = []
    for donor in donors:
        got = crossover(base, donor, base, rng)
        if got is not None:
            _add(got[0], got[1])
    if bank is not None:
        for name, entry in list(bank.entries.items()):
            child = apply_move_sequence(base, entry["combo"])
            if child is not None:
                _add(child, (name,))
    rng.shuffle(pool)
    return pool[:k]


def _macro_sort_key(vec):
    """code_macro_candidates' order: lowest N, then lowest L+B+D,
    then lowest D."""
    return (vec[0], vec[1] + vec[2] + vec[3], vec[3])


def code_macro_variants(base, bank):
    """Single-macro variants only: one per stock move (its best
    gate-passing result) plus one per banked CRUNCH<n> combo.
    Returns [(prog, seq, name)] with seq a single item. A move or
    combo with no gate-passing result on this base contributes no
    variant (generation-time gate filter, like
    code_macro_candidates)."""
    out = []
    seen = {render(base)}
    for move in ALL_MOVE_NAMES:
        try:
            outs = move_results(base, move)
        except Exception:
            continue
        passing = []
        for child in outs:
            if render(child) == render(base):
                continue
            ok, _ = code_gate(base, child)
            if ok:
                passing.append(child)
        if not passing:
            continue
        passing.sort(key=lambda c: _macro_sort_key(complexity_vector(c)))
        best = passing[0]
        key = render(best)
        if key not in seen:
            seen.add(key)
            out.append((best, (move,), move))
    if bank is not None:
        for name, entry in list(bank.entries.items()):
            child = apply_move_sequence(base, entry["combo"])
            if child is None:
                continue
            if render(child) == render(base):
                continue
            ok, _ = code_gate(base, child)
            if not ok:
                continue
            key = render(child)
            if key not in seen:
                seen.add(key)
                out.append((child, (name,), name))
    return out
