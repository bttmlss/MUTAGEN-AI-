#!/usr/bin/env python3
"""code_simplify_moves: the Coding D mutation vocabulary (Stage 2).

Four NEW moves, defined exactly per Adrian's revised spec (2026-11-10).
They live HERE ONLY — do NOT add them to moves.py (that would change
the shipped loop's vocabulary). The four existing G moves are reused
via moves.apply_step (see g_move_results); they are not reimplemented.

  REMOVE_UNUSED    Let(x,e,b) -> b
                   guards: x not free in b; e is TOTAL (see is_total).
  DEDUP_LET        Let(x,e,Let(y,e,b)) -> Let(x,e,Let(y,Var(x),b))
                   guards: the two e are canonically identical; x not
                   free in the inner e (capture guard); y != x.
  CONSTANT_FOLD    Add(Const(a),Const(b)) -> Const(a+b);
                   Mul(Const(a),Const(b)) -> Const(a*b)
                   (generalized: all constant terms/factors in an
                   Add/Mul fold into one).
  IDENTITY_REDUCE  Add(x,0) -> x; Mul(x,1) -> x (and the mirrored forms)
                   (generalized: one identity element removed from an
                   Add/Mul of any arity).

  BRANCH_FOLD (exact definition; the move itself already exists in G):
                   IfPos(c,a,a) -> a, branches compared by CANONICAL
                   (normalized) form, as the existing G move does.

Each move function takes a tree and returns a LIST of results (one per
site; empty when the move has no site). Results are built with the RAW
replace_at_path — deliberately NOT normalized. That matters: normalize()
folds Add(Const,Const) and Add(x,0) on sight, so a normalized tree has
no CONSTANT_FOLD or IDENTITY_REDUCE site. The new moves must do exactly
their stated rewrite and leave the tree unnormalized, so their sites
survive until they are applied. (The G moves, applied via apply_step,
do normalize — that is their existing behavior, and the loop treats
G-move candidates and new-move candidates as independent branches.)

FLATTEN_BINDINGS is deliberately excluded: no well-defined
complexity-reducing rewrite exists for it.

Totality (Adrian, spec section 6): removing an unused binding means
its value is never evaluated, so the value must be GUARANTEED TOTAL
(cannot raise on any input), not merely pure. In this language the
only operations that can raise are the Call builtins exp (overflow)
and float (overflow on huge ints); min/max/round on ints are total,
and integer Add/Mul/Pow never raise (exponents are capped at 4 by
validation). is_total() therefore returns False iff the tree contains
an exp or float Call anywhere. The same consideration applies when
eliminating a conditional whose condition would otherwise be
evaluated — BRANCH_FOLD keeps the condition out of the result only
when both branches are the same value, so the condition is never
evaluated in the result either way; the guard there is structural
equality of the branches, not totality of the condition.
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from expr import (Add, Call, Const, IfPos, Let, Mul, Var, normalize,
                  preorder_nodes, replace_at_path, symbols_of)

# ---------------------------------------------------------------- helpers


def is_total(e):
    """True iff evaluating e cannot raise on any input.

    The only raising operations in this language are the Call
    builtins exp (OverflowError past ~709) and float (OverflowError
    on huge ints). min/max/round on ints are total; integer
    Add/Mul/Pow never raise. A Deriv is evaluated by differentiating
    symbolically first, and differentiation of an exp-free tree is
    exp-free, so "no exp/float Call anywhere" is closed under it.
    """
    for _, node in preorder_nodes(e):
        if node._rank == 8 and node.name in ("exp", "float"):
            return False
    return True


def free_vars(e):
    """Free variables of e (Let-bound names excluded from the body)."""
    return symbols_of(e)


def fresh_var_name(used, base="t"):
    """First name of the form base+i not in `used`."""
    i = 0
    while f"{base}{i}" in used:
        i += 1
    return f"{base}{i}"


def all_var_names(tree):
    """Every variable name occurring in `tree`, bound or free (Var
    names, Let binding names, Deriv variables). Used to pick a fresh
    name that cannot collide with anything in the tree."""
    out = set()
    for _, node in preorder_nodes(tree):
        r = node._rank
        if r == 1:
            out.add(node.name)
        elif r == 5:
            out.add(node.var)
        elif r == 6:
            out.add(node.var)
    return out


def rename_free(e, old, new):
    """Rename FREE occurrences of Var(old) in e to Var(new). Does not
    descend into the body of a Let that binds `old` (those occurrences
    belong to that binding); does rename inside Let values (enclosing
    scope) and inside the bodies of Lets binding other names. A Deriv
    whose differentiation variable is `old` is left untouched (its
    occurrences belong to the Deriv)."""
    r = e._rank
    if r == 0:
        return e
    if r == 1:
        return Var(new) if e.name == old else e
    if r == 2:
        return Add(tuple(rename_free(t, old, new) for t in e.terms))
    if r == 3:
        return Mul(tuple(rename_free(f, old, new) for f in e.factors))
    if r == 4:
        return Pow(rename_free(e.base, old, new), e.exp)
    if r == 5:
        if e.var == old:
            return e
        from expr import Deriv
        return Deriv(e.var, rename_free(e.expr, old, new))
    if r == 6:
        if e.var == old:
            # This Let binds old: its body belongs to it (leave it),
            # its value is in the enclosing scope (rename there).
            return Let(e.var, rename_free(e.val, old, new), e.body)
        return Let(e.var, rename_free(e.val, old, new),
                   rename_free(e.body, old, new))
    if r == 7:
        return IfPos(rename_free(e.cond, old, new),
                     rename_free(e.then_br, old, new),
                     rename_free(e.else_br, old, new))
    if r == 8:
        return Call(e.name,
                    tuple(rename_free(a, old, new) for a in e.args))
    raise TypeError(f"not an expression: {e!r}")


def rename_bound_var(node, old, new):
    """Rename the bound variable `old` of the Let node `node` to `new`.
    `node` must be Let(old, val, body). The value is untouched (its
    `old` refers to an outer binding, not this one); the body's free
    occurrences of `old` — the ones this binding owns — become `new`.
    The caller must pick `new` fresh w.r.t. the whole tree."""
    if node._rank != 6 or node.var != old:
        raise ValueError(f"rename_bound_var needs Let({old}, ...), got {node!r}")
    return Let(new, node.val, rename_free(node.body, old, new))


# ---------------------------------------------------------------- new moves


def remove_unused(tree):
    """REMOVE_UNUSED: Let(x,e,b) -> b, for every Let whose bound name
    is unused in the body and whose value is total. Returns a list of
    results (one per site), or [] when there is no site."""
    out = []
    for path, node in preorder_nodes(tree):
        if node._rank != 6:
            continue
        x, e, b = node.var, node.val, node.body
        if x in free_vars(b):
            continue
        if not is_total(e):
            continue
        out.append(replace_at_path(tree, path, b))
    return out


def _dedup_at(node, used):
    """The DEDUP_LET rewrite for one nested-Let node, or None.

    node = Let(x, e1, Let(y, e2, b)). Fires iff:
      - e1 and e2 are canonically identical (normalized comparison);
      - x does not occur free in e2. This is the CAPTURE GUARD: e2 is
        evaluated in the scope where x is bound, while e1 is evaluated
        in the enclosing scope. If e2 mentions x, the two values differ
        (e2's x is the outer binding, e1's x is whatever x means
        further out), and replacing e2 with Var(x) would silently
        change the value. A naive implementation that only checks
        e1 == e2 gets this wrong.
      - y != x. If the inner binding shadows the outer one, rename the
        inner binding to a fresh name first (fresh variable names
        where necessary), then apply the rewrite.
    """
    x, e1, body = node.var, node.val, node.body
    if body._rank != 6:
        return None
    y, e2, b = body.var, body.val, body.body
    if y == x:
        w = fresh_var_name(used)
        body = rename_bound_var(body, x, w)
        y, e2, b = body.var, body.val, body.body
    if normalize(e1) != normalize(e2):
        return None
    if x in free_vars(e2):
        return None
    return Let(x, e1, Let(y, Var(x), b))


def dedup_let(tree):
    """DEDUP_LET: Let(x,e,Let(y,e,b)) -> Let(x,e,Let(y,Var(x),b)).
    Returns a list of results (one per site), or [] with no site."""
    used = all_var_names(tree)
    out = []
    for path, node in preorder_nodes(tree):
        if node._rank != 6 or node.body._rank != 6:
            continue
        new_sub = _dedup_at(node, used)
        if new_sub is not None:
            out.append(replace_at_path(tree, path, new_sub))
    return out


def _fold_constants(node):
    """Constant-fold one Add/Mul node, or None if it has fewer than
    two constant operands. All constant terms/factors fold into one
    (Add: sum; Mul: product, with 0 collapsing the product and 1
    dropping out). Value-preserving by integer arithmetic."""
    if node._rank == 2:
        consts = [t for t in node.terms if t._rank == 0]
        others = [t for t in node.terms if t._rank != 0]
        if len(consts) < 2:
            return None
        s = sum(c.n for c in consts)
        new_terms = ([Const(s)] if s != 0 else []) + others
        if not new_terms:
            return Const(0)
        if len(new_terms) == 1:
            return new_terms[0]
        return Add(tuple(new_terms))
    if node._rank == 3:
        consts = [f for f in node.factors if f._rank == 0]
        others = [f for f in node.factors if f._rank != 0]
        if len(consts) < 2:
            return None
        p = 1
        for c in consts:
            p *= c.n
        if p == 0:
            return Const(0)
        new_factors = ([Const(p)] if p != 1 else []) + others
        if not new_factors:
            return Const(1)
        if len(new_factors) == 1:
            return new_factors[0]
        return Mul(tuple(new_factors))
    return None


def constant_fold(tree):
    """CONSTANT_FOLD: Add(Const(a),Const(b)) -> Const(a+b);
    Mul(Const(a),Const(b)) -> Const(a*b). Returns a list of results
    (one per site), or [] with no site."""
    out = []
    for path, node in preorder_nodes(tree):
        if node._rank not in (2, 3):
            continue
        folded = _fold_constants(node)
        if folded is not None:
            out.append(replace_at_path(tree, path, folded))
    return out


def _reduce_identity(node):
    """Identity-reduce one Add/Mul node, or None if it has no identity
    element: Add loses one Const(0) term; Mul loses one Const(1)
    factor. Add(x,1) and Mul(x,0) are NOT identities and never fire."""
    if node._rank == 2:
        for i, t in enumerate(node.terms):
            if t._rank == 0 and t.n == 0:
                rest = list(node.terms)
                del rest[i]
                if not rest:
                    return Const(0)
                if len(rest) == 1:
                    return rest[0]
                return Add(tuple(rest))
        return None
    if node._rank == 3:
        for i, f in enumerate(node.factors):
            if f._rank == 0 and f.n == 1:
                rest = list(node.factors)
                del rest[i]
                if not rest:
                    return Const(1)
                if len(rest) == 1:
                    return rest[0]
                return Mul(tuple(rest))
        return None
    return None


def identity_reduce(tree):
    """IDENTITY_REDUCE: Add(x,0) -> x; Mul(x,1) -> x (and the mirrored
    forms). Returns a list of results (one per site), or [] with no
    site. Respects the evaluator's numeric semantics: only the exact
    identities 0 for Add and 1 for Mul are removed."""
    out = []
    for path, node in preorder_nodes(tree):
        if node._rank not in (2, 3):
            continue
        reduced = _reduce_identity(node)
        if reduced is not None:
            out.append(replace_at_path(tree, path, reduced))
    return out


def branch_fold(tree):
    """BRANCH_FOLD (exact definition): IfPos(c,a,a) -> a, where the two
    branches are compared by CANONICAL (normalized) form — the same
    fix the existing G move uses, so branches that are equal in value
    but differ in term order still fold. Returns a list of results
    (one per site), or [] with no site."""
    out = []
    for path, node in preorder_nodes(tree):
        if node._rank != 7:
            continue
        if normalize(node.then_br) == normalize(node.else_br):
            out.append(replace_at_path(tree, path, normalize(node.then_br)))
    return out


# ---------------------------------------------------------------- move tables


# The four new moves (this file only).
NEW_MOVE_NAMES = ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                  "IDENTITY_REDUCE")
_NEW_MOVE_FNS = {
    "REMOVE_UNUSED": remove_unused,
    "DEDUP_LET": dedup_let,
    "CONSTANT_FOLD": constant_fold,
    "IDENTITY_REDUCE": identity_reduce,
}

# The four existing G moves, reused via moves.apply_step (not
# reimplemented here). BRANCH_FOLD's exact definition is pinned above
# as branch_fold(); the G move is the same rewrite.
G_MOVE_NAMES = ("INLINE_LET", "EXTRACT_CSE", "BRANCH_HOIST", "BRANCH_FOLD")

# Moves whose primary effect is simplification (the ones a bridge must
# newly enable). EXTRACT_CSE is excluded: it is the expander, not a
# simplifier.
SIMPLIFY_MOVE_NAMES = ("REMOVE_UNUSED", "DEDUP_LET", "CONSTANT_FOLD",
                       "IDENTITY_REDUCE", "BRANCH_FOLD", "INLINE_LET",
                       "BRANCH_HOIST")

ALL_MOVE_NAMES = NEW_MOVE_NAMES + G_MOVE_NAMES


def new_move_results(tree, move_name):
    """All results of one new move on `tree` (possibly [])."""
    fn = _NEW_MOVE_FNS.get(move_name)
    if fn is None:
        raise ValueError(f"not a new move: {move_name}")
    return fn(tree)


def g_move_results(tree, move_name):
    """All results of one existing G move on `tree`, via
    moves.apply_step (the G move's own implementation, including its
    normalization). Results that leave the tree unchanged are dropped.
    Possibly []."""
    if move_name not in G_MOVE_NAMES:
        raise ValueError(f"not a G move: {move_name}")
    from moves import apply_step, enumerate_legal_actions
    out = []
    for action in enumerate_legal_actions(tree):
        if action[0] != move_name:
            continue
        try:
            r = apply_step(tree, action)
        except Exception:
            continue
        if r is not None and r != tree:
            out.append(r)
    return out


def move_results(tree, move_name):
    """All results of any Coding D move (new or G) on `tree`."""
    if move_name in _NEW_MOVE_FNS:
        return new_move_results(tree, move_name)
    return g_move_results(tree, move_name)


def count_sites(tree, move_name):
    """Number of sites where `move_name` can fire on `tree`."""
    return len(move_results(tree, move_name))


def simplification_site_counts(tree):
    """{move_name: site count} for every simplification move. Used by
    the bridge criterion: a bridge must take at least one of these
    counts from 0 to >= 1."""
    return {m: count_sites(tree, m) for m in SIMPLIFY_MOVE_NAMES}
