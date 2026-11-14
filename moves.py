#!/usr/bin/env python3
"""Restart PEMDAS move layer: the SAME operation vocabulary as before
(7 single moves + MACRO2 + MACRO3), applied to a clone's own equation
instead of to the task's algebra expression, PLUS the lexicon first
batch (2026-11-05): 4 new primitives (DIFF_SQUARES, SUM_CUBES,
DIFF_CUBES, FACTOR_QUADRATIC) and 3 new macros (MACRO4, MACRO5,
MACRO6) — 11 singles + 5 macros total. PLUS the lexicon second
batch (2026-11-05): 2 new primitives (POW_PRODUCT, POW_POW) and 2
new macros (MACRO7, MACRO8) — 13 singles + 7 macros total. PLUS the
lexicon third batch (2026-11-05): 2 new primitives (EXPAND_SQUARE,
FACTOR_SQUARE) and 2 new macros (MACRO9, MACRO10) — 15 singles + 9
macros total. Batch 3 is "moves that fit": EXPAND_SQUARE's pattern
Pow(Add, 2) occurs in E0/E2, and FACTOR_SQUARE's perfect-square
trinomial arises from expanding a squared sum, so both fire on the
equations the model actually works on (unlike Batch 2's POW_PRODUCT /
POW_POW, whose patterns never occur). PLUS the lexicon fourth batch
(2026-11-05): 2 new primitives (EXPAND_PRODUCT, EXPAND_SQUARE_PROD)
and 2 new macros (MACRO11, MACRO12) — 17 singles + 11 macros total.
Batch 4 is "more operations": the model used the Batch 2/3 moves
only in a minority of micro-champ rounds and never banked or crowned
them, so it likely did not find them useful — give it more tools, but
only ones whose patterns occur (gap analysis first): EXPAND_PRODUCT's
pattern Mul(>=2 Add) occurs on E1 and in transformed forms, and
EXPAND_SQUARE_PROD's pattern Mul(Add, Pow(Add,2)) occurs on E0 itself
and 536 times across micro-champ traces. Rejected after measurement:
SPLIT_SUM (normalize flattens nested Adds, so it would be a no-op),
GROUP_FACTOR (0 hits), two-variable non-square quadratics (0 hits),
EXPAND_CUBE / Pow(Add,3) (0 hits), combining powers of the same base
with different exponents (0 hits, even though COMBINE_POW does not
handle x^2*x^3), non-monic quadratics (0 hits), conjugate products
(9 hits, but already covered by EXPAND_PRODUCT). PLUS the lexicon
sixth batch (2026-11-13): 6 core + 3 stretch division/fraction
singles (FACTOR_COMMON, REDUCE_FRAC, CANCEL_POW, DIV_POW_EXPAND,
SPLIT_DENOM, MUL_FRAC, FLIP_DIV, ADD_FRAC, ZERO_DIV) — 39 singles +
11 macros total. Batch 6 is "more moves" on the existing Div node:
every move proved to fire on a real normalized tree (the Batch 5
lesson — no dead weight). The shared-Var/factor half of
FACTOR_COMMON is already FACTOR, so FACTOR_COMMON ships as the
numeric-GCD half only (2x+4 -> 2(x+2)). POW_ZERO / MUL_ONE /
ADD_ZERO not added: normalize collapses MUL_ONE and ADD_ZERO, and
Pow(x, 0) survives normalize but no move or probe ever builds it, so
POW_ZERO would be unreachable dead weight.

Semantics mirror the old stage0_audit move layer (same site/param
numbering: k = index into that move's site list in preorder, p =
param index). One stated adaptation: ADD_CANCEL is generalized. The
old layer inserted a pair from a FIXED task-variable vocab (a, b,
a^2, b^2, a*b); the restart layer builds its pair from the equation's
OWN symbols, because the restart's equations are the model's own, not
the task's. Everything else (including normalize's refusal to cancel
x + (-x), which COLLECT then cancels) matches the old layer.
"""

import itertools
import math
import random
from typing import List, Optional, Tuple

from expr import (
    Add,
    Call,
    Const,
    Deriv,
    Div,
    IfPos,
    Let,
    Mul,
    Pow,
    Var,
    MAX_EXP,
    differentiate,
    factor_tokens_of_term,
    normalize,
    preorder_nodes,
    render,
    substitute,
    replace_at_path,
    sort_key,
    split_term,
    symbols_of,
)

MOVE_ORDER = (
    "DISTRIBUTE",
    "FACTOR",
    "EXPAND_POW",
    "COMBINE_POW",
    "COLLECT",
    "SPLIT_COEFF",
    "ADD_CANCEL",
    "DIFF_SQUARES",
    "SUM_CUBES",
    "DIFF_CUBES",
    "FACTOR_QUADRATIC",
    "POW_PRODUCT",
    "POW_POW",
    "EXPAND_SQUARE",
    "FACTOR_SQUARE",
    "EXPAND_PRODUCT",
    "EXPAND_SQUARE_PROD",
    "EXP_MERGE",
    "EXP_SPLIT",
    "EXP_POW",
    # Batch 5 (2026-11-13): 6 pure-algebra singles + 4 division singles.
    "COMMUTE_ADD",
    "COMMUTE_MUL",
    "ASSOCIATE_ADD",
    "ASSOCIATE_MUL",
    "COMPLETE_SQUARE",
    "POW_ONE",
    "SPLIT_DIV",
    "CANCEL_COMMON",
    "DIV_ONE",
    "MERGE_DIV",
    # Batch 6 (2026-11-13): 6 core + 3 stretch division/fraction singles.
    "FACTOR_COMMON",
    "REDUCE_FRAC",
    "CANCEL_POW",
    "DIV_POW_EXPAND",
    "SPLIT_DENOM",
    "MUL_FRAC",
    "FLIP_DIV",
    "ADD_FRAC",
    "ZERO_DIV",
)

SINGLES = set(MOVE_ORDER)

MACROS = {
    "MACRO2": ("EXPAND_POW", "DISTRIBUTE"),
    "MACRO3": ("EXPAND_POW", "DISTRIBUTE", "ADD_CANCEL"),
    "MACRO4": ("EXPAND_POW", "DISTRIBUTE", "DISTRIBUTE"),
    "MACRO5": ("DISTRIBUTE", "FACTOR"),
    "MACRO6": ("FACTOR", "COLLECT"),
    "MACRO7": ("POW_PRODUCT", "DISTRIBUTE"),
    "MACRO8": ("POW_POW", "EXPAND_POW"),
    "MACRO9": ("EXPAND_SQUARE", "COLLECT"),
    "MACRO10": ("FACTOR_SQUARE", "EXPAND_POW"),
    "MACRO11": ("EXPAND_PRODUCT", "COLLECT"),
    "MACRO12": ("EXPAND_SQUARE_PROD", "COLLECT"),
}

VOCAB = tuple(MOVE_ORDER) + tuple(MACROS.keys())

# Algebra only. Calculus and coding moves are not in this vocabulary.
DRAW_BANK = VOCAB

# NEW_MOVES (2026-11-05, "reward valid sequences" fix): the Batch 2/3/4
# singles. A sequence/macro "contains a new move" if its EXPANDED
# singles (via expand_sequence) contain any of these. Used by the
# new-move exception in macro_bank.verify_combo (fire-rate floor) and
# run_macro_bank.evaluate (macro-gate threshold).
# PLUS Batch 5 (2026-11-13): the 10 new singles, same exception.
# PLUS Batch 6 (2026-11-13): the 9 new singles, same exception.
NEW_MOVES = frozenset({"POW_PRODUCT", "POW_POW", "EXPAND_SQUARE", "FACTOR_SQUARE",
                       "EXPAND_PRODUCT", "EXPAND_SQUARE_PROD",
                       "EXP_MERGE", "EXP_SPLIT", "EXP_POW",
                       "COMMUTE_ADD", "COMMUTE_MUL", "ASSOCIATE_ADD",
                       "ASSOCIATE_MUL", "COMPLETE_SQUARE", "POW_ONE",
                       "SPLIT_DIV", "CANCEL_COMMON", "DIV_ONE", "MERGE_DIV",
                       "FACTOR_COMMON", "REDUCE_FRAC", "CANCEL_POW",
                       "DIV_POW_EXPAND", "SPLIT_DENOM", "MUL_FRAC",
                       "FLIP_DIV", "ADD_FRAC", "ZERO_DIV"})

Action = Tuple[str, int, int]  # (move name, site index k, param index p)


def _distribute_sites(root):
    sites = []
    for path, node in preorder_nodes(root):
        if isinstance(node, Mul) and any(isinstance(f, Add) for f in node.factors):
            sites.append((path, node))
    return sites


def _factor_sites(root):
    sites = []
    for path, node in preorder_nodes(root):
        if isinstance(node, Add):
            counts = {}
            for t in node.terms:
                for f in set(factor_tokens_of_term(t)):
                    counts[f] = counts.get(f, 0) + 1
            if any(cnt >= 2 for cnt in counts.values()):
                sites.append((path, node))
    return sites


def _expand_pow_sites(root):
    # Only powers with exponent >= 2 are meaningful expansions.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Pow) and node.exp >= 2]


def _combine_pow_sites(root):
    sites = []
    for path, node in preorder_nodes(root):
        if isinstance(node, Mul):
            counts = {}
            for f in node.factors:
                if not isinstance(f, Const):
                    counts[f] = counts.get(f, 0) + 1
            if any(cnt >= 2 for cnt in counts.values()):
                sites.append((path, node))
    return sites


def _collect_sites(root):
    sites = []
    for path, node in preorder_nodes(root):
        if isinstance(node, Add):
            groups = {}
            for t in node.terms:
                _, mon = split_term(t)
                if mon:
                    groups[mon] = groups.get(mon, 0) + 1
            if any(cnt >= 2 for cnt in groups.values()):
                sites.append((path, node))
    return sites


def _split_coeff_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Mul) and node.factors
            and isinstance(node.factors[0], Const)
            and abs(node.factors[0].n) >= 2]


def _add_cancel_candidates(site):
    """Small terms built from the site's OWN symbols (generalized
    vocab). Mirrors the old layer's cap of 5 candidates."""
    cands = []
    seen = set()
    syms = sorted(symbols_of(site))
    if syms:
        cands.append(Var(syms[0]))
        seen.add(Var(syms[0]))
    for t in site.terms:
        _, mon = split_term(t)
        if not mon:
            continue
        u = mon[0] if len(mon) == 1 else Mul(tuple(mon))
        if u not in seen:
            seen.add(u)
            cands.append(u)
    cands.sort(key=sort_key)
    return cands[:5]


def _add_cancel_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add)]


def _diff_squares_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add) and _diff_squares_pairs(node)]


def _sum_cubes_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add) and _sum_cubes_pairs(node)]


def _diff_cubes_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add) and _diff_cubes_pairs(node)]


def _factor_quadratic_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add) and _quadratic_pairs(node)]


def _pow_product_sites(root):
    # A power over a product, exponent >= 2 (same floor as
    # EXPAND_POW, so (x*y)^1 never yields the degenerate x^1*y^1).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Pow) and node.exp >= 2
            and isinstance(node.base, Mul)]


def _pow_pow_sites(root):
    # A power over a power. No exponent floor: (x^m)^1 collapses to
    # x^m, a genuine simplification. Capped at m*n <= MAX_EXP (4):
    # a collapse past the exponent ceiling would fail validate()
    # and read as a kill in the loop, so the site is only offered
    # when its result is valid.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Pow) and isinstance(node.base, Pow)
            and node.base.exp * node.exp <= MAX_EXP]


def _expand_square_sites(root):
    # A squared sum: Pow(Add(a, b), 2) with exactly two terms in the
    # Add. (a-b)^2 is the same shape (b is the negative term).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Pow) and node.exp == 2
            and isinstance(node.base, Add) and len(node.base.terms) == 2]


def _square_term_root(t):
    """Root of a square term, or None. A term is a square term iff
    |coeff| is a perfect square and every monomial factor carries an
    even total exponent. Handles Pow(x, 2) and Mul(x, x) alike (the
    trinomial's squares arrive in both forms: EXPAND_SQUARE writes
    Pow, raw EXPAND_POW + DISTRIBUTE leaves Mul(x, x))."""
    c, mon = split_term(t)
    if c == 0:
        return None
    r = math.isqrt(abs(c))
    if r * r != abs(c):
        return None
    exps = {}
    for f in mon:
        if isinstance(f, Pow):
            base, e = f.base, f.exp
        else:
            base, e = f, 1
        exps[base] = exps.get(base, 0) + e
    if any(e % 2 != 0 for e in exps.values()):
        return None
    factors = []
    if r != 1:
        factors.append(Const(r))
    for base, e in sorted(exps.items(), key=lambda kv: sort_key(kv[0])):
        e2 = e // 2
        factors.append(Pow(base, e2) if e2 > 1 else base)
    if not factors:
        return Const(1)
    if len(factors) == 1:
        return factors[0]
    return normalize(Mul(tuple(factors)))


def _abs_term(t):
    """Strip a leading -1 factor: abs(-x) -> x, abs(x) -> x. Square
    terms are only defined up to sign ((-x)^2 == x^2), so roots are
    compared by absolute value."""
    if isinstance(t, Mul) and len(t.factors) == 2 \
            and isinstance(t.factors[0], Const) and t.factors[0].n == -1:
        return t.factors[1]
    return t


def _factor_square_matches(site):
    """[(root_a, root_b, sign, idx_a, idx_mid, idx_b)] for
    FACTOR_SQUARE: the Add has exactly 3 terms, two of them square
    terms with distinct roots a and b, and the third is +/-2ab
    (coefficient sign decides (a+b)^2 vs (a-b)^2). One entry per
    distinct (root_a, root_b, sign), first occurrence in term order,
    sorted by (sort_key(root_a), sort_key(root_b), sign)."""
    if len(site.terms) != 3:
        return []
    roots = []
    for i, t in enumerate(site.terms):
        r = _square_term_root(t)
        if r is not None:
            roots.append((_abs_term(r), i))
    out = {}
    for x in range(len(roots)):
        for y in range(x + 1, len(roots)):
            ra, ia = roots[x]
            rb, ib = roots[y]
            if ra == rb:
                continue
            if sort_key(ra) <= sort_key(rb):
                a, b, iaa, ibb = ra, rb, ia, ib
            else:
                a, b, iaa, ibb = rb, ra, ib, ia
            mid_idx = next(i for i in range(3) if i not in (iaa, ibb))
            mid = site.terms[mid_idx]
            cm, monm = split_term(mid)
            ce, mone = split_term(normalize(Mul((Const(2), a, b))))
            if monm != mone or abs(cm) != abs(ce):
                continue
            sign = 1 if cm > 0 else -1
            key = (a, b, sign)
            if key not in out:
                out[key] = (iaa, mid_idx, ibb)
    return [(a, b, s, ia, im, ib)
            for (a, b, s), (ia, im, ib) in sorted(
                out.items(),
                key=lambda kv: (sort_key(kv[0][0]), sort_key(kv[0][1]), kv[0][2]))]


def _factor_square_sites(root):
    # An Add with exactly 3 terms forming a perfect-square trinomial.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add) and _factor_square_matches(node)]


def _expand_product_sites(root):
    # A product of two or more sums: Mul with >=2 Add factors.
    # DISTRIBUTE handles one Add factor at a time; this expands all
    # of them at once. Occurs on E1 (3*(dc+ng)*(lift-dh)) and in
    # transformed forms (EXPAND_POW creates (a+b)*(a+b) products).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Mul)
            and sum(1 for f in node.factors if isinstance(f, Add)) >= 2]


def _expand_square_prod_sites(root):
    # A product containing a squared sum: Mul with >=1 Add factor
    # and >=1 Pow(Add, 2) factor. Occurs on E0 itself
    # ((wg+wh)*(dc+ng)^2) and 536 times across micro-champ traces.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Mul)
            and any(isinstance(f, Add) for f in node.factors)
            and any(isinstance(f, Pow) and isinstance(f.base, Add)
                    and len(f.base.terms) == 2 and f.exp == 2
                    for f in node.factors)]


def _deriv_expand_sites(root):
    # A Deriv node anywhere in the tree: d/dvar(expr). The DERIV_EXPAND
    # move replaces it with the computed derivative (value-preserving:
    # the derivative is evaluated, not changed). Calculus probe
    # (2026-11-07, Adrian's go — step 3).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Deriv)]


def _deriv_term_info(term):
    """(var, coeff, inner) if term is a simple derivative term, else None.
    A simple derivative term is a bare Deriv d/dvar(inner), or a Mul of
    one Const and one Deriv (e.g. 2*d/dx(A), -d/dx(B)). Engine E
    (2026-11-09, Muse-built after Claude timed out)."""
    if isinstance(term, Deriv):
        return (term.var, 1, term.expr)
    if isinstance(term, Mul) and len(term.factors) == 2:
        c = None
        d = None
        for f in term.factors:
            if isinstance(f, Const):
                c = f.n
            elif isinstance(f, Deriv):
                d = f
            else:
                return None
        if c is not None and d is not None:
            return (d.var, c, d.expr)
    return None


def _deriv_merge_pairs(site):
    """Pairs (var, i, j) of term indices in an Add whose terms are simple
    derivative terms with the same var. Sorted by (i, j)."""
    infos = [_deriv_term_info(t) for t in site.terms]
    out = []
    for i in range(len(infos)):
        if infos[i] is None:
            continue
        for j in range(i + 1, len(infos)):
            if infos[j] is None:
                continue
            if infos[i][0] == infos[j][0]:
                out.append((infos[i][0], i, j))
    return out


def _deriv_merge_sites(root):
    # An Add with >=2 simple derivative terms sharing a var: they can
    # be merged into one Deriv by linearity. Engine E (2026-11-09).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add) and _deriv_merge_pairs(node)]


def _deriv_lift_info(term):
    """(var, exp, sign) if term is a monomial c*u^exp that lifts to
    d/du(sign*u^(exp+1)), else None. The term must be a Mul with one
    Const factor c and one non-Const factor that is a Var (exp=1) or a
    Pow(Var, exp) with exp in {1,2,3}, and |c| == exp+1 (so the lift
    is the exact power-rule inverse, integer-exact, value-preserving).
    sign is +1 if c>0, -1 if c<0. Engine E (2026-11-09)."""
    if not isinstance(term, Mul):
        return None
    c = None
    other = []
    for f in term.factors:
        if isinstance(f, Const):
            if c is not None:
                return None
            c = f.n
        else:
            other.append(f)
    if c is None or len(other) != 1:
        return None
    f = other[0]
    if isinstance(f, Var):
        var, exp = f.name, 1
    elif isinstance(f, Pow) and isinstance(f.base, Var) and 1 <= f.exp <= 3:
        var, exp = f.base.name, f.exp
    else:
        return None
    if abs(c) != exp + 1:
        return None
    return (var, exp, 1 if c > 0 else -1)


def _deriv_lift_sites(root):
    # A Mul term that is an exact monomial derivative (see
    # _deriv_lift_info). Engine E (2026-11-09).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Mul) and _deriv_lift_info(node) is not None]


# ------------------------------------------------------- code moves (Engine G)
def _inline_let_sites(root):
    # A Let node anywhere in the tree: INLINE_LET substitutes its val
    # for its var in its body and removes the Let. Engine G (2026-11-09).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Let)]


def _cse_candidates(site):
    """Repeated subtrees of `site` worth naming: count >= 2, nodes >= 3.
    Returns the subtrees sorted by sort_key (deterministic). Engine G."""
    from expr import node_count
    counts = {}
    for _, n in preorder_nodes(site):
        if node_count(n) >= 3:
            counts[n] = counts.get(n, 0) + 1
    rep = [n for n, c in counts.items() if c >= 2 and n is not site]
    rep.sort(key=sort_key)
    return rep


def _extract_cse_sites(root):
    # Any node (Add/Mul/root) containing a repeated subtree worth naming.
    # Engine G (2026-11-09).
    out = []
    for path, node in preorder_nodes(root):
        if isinstance(node, (Add, Mul)) and _cse_candidates(node):
            out.append((path, node))
    if not out and _cse_candidates(root):
        out.append(((), root))
    return out


def _branch_hoist_common(site):
    """Common term/factor shared by both branches of an IfPos, for
    BRANCH_HOIST. Returns a sorted list of ('add', term) or ('mul',
    factor) entries. Engine G (2026-11-09)."""
    out = []
    t, e = site.then_br, site.else_br
    if isinstance(t, Add) and isinstance(e, Add) and len(t.terms) >= 2 and len(e.terms) >= 2:
        common = sorted(set(t.terms) & set(e.terms), key=sort_key)
        out.extend(("add", c) for c in common)
    if isinstance(t, Mul) and isinstance(e, Mul) and len(t.factors) >= 2 and len(e.factors) >= 2:
        common = sorted(set(t.factors) & set(e.factors), key=sort_key)
        out.extend(("mul", c) for c in common)
    return out


def _branch_hoist_sites(root):
    # An IfPos whose branches share a common Add term or Mul factor.
    # Engine G (2026-11-09).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, IfPos) and _branch_hoist_common(node)]


def _branch_fold_sites(root):
    # An IfPos whose branches are equal by CANONICAL (normalized) form.
    # THE FIX (2026-11-09, Gemini's CODE2 catch): comparing raw AST
    # equality fails when the branches have the same value but different
    # term order (e.g. EXPAND_SQUARE gives 2*a*b + a^2 + b^2 while the
    # written else-branch is a^2 + 2*a*b + b^2). Normalizing both first
    # puts them in the same canonical order, so the fold fires.
    out = []
    for path, node in preorder_nodes(root):
        if isinstance(node, IfPos):
            if normalize(node.then_br) == normalize(node.else_br):
                out.append((path, node))
    return out


# ------------------------------------------------------- exp moves (2026-11-09)
def _exp_merge_sites(root):
    # A Mul with >=2 Call("exp") factors: exp(a)*exp(b) -> exp(a+b).
    # Value-preserving: the product of exponentials is the exponential
    # of the sum.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Mul)
            and sum(1 for f in node.factors
                    if isinstance(f, Call) and f.name == "exp") >= 2]


def _exp_split_sites(root):
    # A Call("exp") whose arg is an Add with >=2 terms: exp(a+b) ->
    # exp(a)*exp(b). Value-preserving: the exponential of a sum is the
    # product of the exponentials.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Call) and node.name == "exp"
            and len(node.args) == 1 and isinstance(node.args[0], Add)]


def _exp_pow_sites(root):
    # A Pow whose base is Call("exp") and whose exponent is an int >= 2:
    # (exp(a))^n -> exp(n*a). Value-preserving: (exp(a))^n = exp(n*a).
    # Capped at n <= MAX_EXP (4), so the result always validates.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Pow) and isinstance(node.base, Call)
            and node.base.name == "exp" and node.exp >= 2]


# ------------------------------------------------------- batch 5 moves (2026-11-13)
def _commute_add_sites(root):
    # An Add with >= 2 terms: swap two adjacent terms. NOTE: normalize
    # sorts terms by sort_key, so the swapped tree normalizes back to
    # the original -- this move fires but never changes the tree
    # (changed=False). A legal no-op, kept because the batch asked
    # for reorder moves; the net can pick it but it cannot move the
    # equation forward.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add)]


def _commute_mul_sites(root):
    # Same as COMMUTE_ADD, for products (normalize sorts factors).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Mul)]


def _associate_add_sites(root):
    # An Add with >= 3 terms: regroup (a+b)+c -> a+(b+c). NOTE:
    # normalize flattens nested Adds, so the regrouped tree
    # normalizes back to the original -- a legal no-op (see
    # COMMUTE_ADD).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add) and len(node.terms) >= 3]


def _associate_mul_sites(root):
    # Same as ASSOCIATE_ADD, for products (normalize flattens nested Muls).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Mul) and len(node.factors) >= 3]


def _complete_square_pairs(site):
    """[(x, b)] for COMPLETE_SQUARE: the site is an Add of exactly 2
    terms forming a monic quadratic x^2 + b*x with b even and nonzero
    (Const is int-only, so b/2 must stay an integer). Sorted by
    (sort_key(x), b)."""
    if len(site.terms) != 2:
        return []
    x = None
    b = None
    for t in site.terms:
        c, mon = split_term(t)
        if len(mon) == 1 and isinstance(mon[0], Pow) and mon[0].exp == 2 \
                and isinstance(mon[0].base, Var) and c == 1:
            if x is not None:
                return []
            x = mon[0].base
        elif len(mon) == 1 and isinstance(mon[0], Var) and c != 0:
            if b is not None:
                return []
            b = (mon[0], c)
        else:
            return []
    if x is None or b is None:
        return []
    if b[0] != x:
        return []
    if b[1] % 2 != 0:
        return []
    return [(x, b[1])]


def _complete_square_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add) and _complete_square_pairs(node)]


def _pow_one_sites(root):
    # A Pow with exponent 1. NOTE: normalize collapses Pow(x, 1) to x,
    # so no normalized tree ever contains this site -- the move is
    # vacuous on every tree the loop actually sees. It only fires on
    # hand-built unnormalized trees.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Pow) and node.exp == 1]


def _split_div_sites(root):
    # A Div whose numerator is an Add with >= 2 terms: (a+b)/c ->
    # a/c + b/c.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Div) and isinstance(node.num, Add)
            and len(node.num.terms) >= 2]


def _cancel_common_sites(root):
    # A Div whose numerator is a Mul containing the denominator as an
    # exact factor: (a*b)/a -> b.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Div) and isinstance(node.num, Mul)
            and node.den in node.num.factors]


def _div_one_sites(root):
    # A Div with denominator 1: a/1 -> a.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Div) and isinstance(node.den, Const)
            and node.den.n == 1]


def _merge_div_pairs(site):
    """[den] for MERGE_DIV: denominators shared by >= 2 Div terms of
    an Add (a/c + b/c -> (a+b)/c). Sorted by sort_key."""
    dens = {}
    for t in site.terms:
        if isinstance(t, Div):
            dens[t.den] = dens.get(t.den, 0) + 1
    return sorted([d for d, cnt in dens.items() if cnt >= 2], key=sort_key)


def _merge_div_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add) and _merge_div_pairs(node)]


# ------------------------------------------------------- batch 6 moves (2026-11-13)
def _factor_common_gcd(site):
    """GCD of all term coefficients of an Add, or None if <= 1.
    The shared-Var/factor half of factoring a sum is already FACTOR
    (which pulls one shared token); this is the numeric half only:
    2x+4 -> 2(x+2). FACTOR has no site on 2x+4 (the tokens 2 and 4
    differ), so the two moves are disjoint there."""
    g = 0
    for t in site.terms:
        c, _mon = split_term(t)
        g = math.gcd(g, abs(c))
    return g if g > 1 else None


def _factor_common_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add) and _factor_common_gcd(node) is not None]


def _reduce_frac_sites(root):
    # A Div of two Consts with gcd > 1 that normalize does NOT fold
    # (b does not divide a): 6/4 -> 3/2. Div(4,2) folds to 2, so it
    # never reaches a site. b == 0 is invalid, never in a valid tree.
    sites = []
    for path, node in preorder_nodes(root):
        if isinstance(node, Div) and isinstance(node.num, Const) \
                and isinstance(node.den, Const) and node.den.n != 0:
            a, b = node.num.n, node.den.n
            if math.gcd(abs(a), abs(b)) > 1 and a % b != 0:
                sites.append((path, node))
    return sites


def _cancel_pow_info(site):
    """(base, n, m) for CANCEL_POW, or None. Numerator Pow(b, n),
    n >= 2; denominator Pow(b, m) with 1 <= m < n, or the base b
    itself (m == 1). The division version of COMBINE_POW (which
    only handles products); CANCEL_COMMON needs a Mul numerator,
    so the two are disjoint."""
    if not isinstance(site.num, Pow) or site.num.exp < 2:
        return None
    b, n = site.num.base, site.num.exp
    den = site.den
    if isinstance(den, Pow) and den.base == b:
        m = den.exp
    elif den == b:
        m = 1
    else:
        return None
    if m < 1 or m >= n:
        return None
    return (b, n, m)


def _cancel_pow_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Div) and _cancel_pow_info(node) is not None]


def _div_pow_expand_sites(root):
    # A power over a fraction, exponent >= 2: (x/2)^2 -> x^2/4.
    # The Div version of POW_PRODUCT (which needs a Mul base).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Pow) and node.exp >= 2
            and isinstance(node.base, Div)]


def _split_denom_sites(root):
    # A Div whose denominator is a Mul: x/(2*y) -> (x/2)/y. NOT
    # SPLIT_DIV (which splits the numerator).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Div) and isinstance(node.den, Mul)]


def _mul_frac_pairs(site):
    """[(i, j)] of Div-factor index pairs in a Mul, i < j."""
    divs = [i for i, f in enumerate(site.factors) if isinstance(f, Div)]
    return [(divs[a], divs[b]) for a in range(len(divs))
            for b in range(a + 1, len(divs))]


def _mul_frac_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Mul) and _mul_frac_pairs(node)]


def _flip_div_sites(root):
    # A reciprocal of a fraction: 1/(x/2) -> 2/x.
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Div) and isinstance(node.num, Const)
            and node.num.n == 1 and isinstance(node.den, Div)]


def _add_frac_pairs(site):
    """[(i, j)] of Div-term index pairs in an Add whose denominators
    DIFFER. MERGE_DIV already covers like denominators (b == d)."""
    divs = [i for i, t in enumerate(site.terms) if isinstance(t, Div)]
    out = []
    for a in range(len(divs)):
        for b in range(a + 1, len(divs)):
            if site.terms[divs[a]].den != site.terms[divs[b]].den:
                out.append((divs[a], divs[b]))
    return out


def _add_frac_sites(root):
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Add) and _add_frac_pairs(node)]


def _zero_div_sites(root):
    # A zero numerator over anything: 0/x -> 0. normalize does NOT
    # fold Div(0, x) (the denominator is not a Const), so the site
    # survives on normalized trees. Reachable: MERGE_DIV on x/y +
    # (-x)/y gives (x - x)/y, and COLLECT cancels the numerator to
    # 0, leaving Div(0, y).
    return [(path, node) for path, node in preorder_nodes(root)
            if isinstance(node, Div) and isinstance(node.num, Const)
            and node.num.n == 0]


def _fresh_let_name(root):
    """First t0, t1, ... not already a symbol in root. Engine G."""
    used = symbols_of(root)
    i = 0
    while f"t{i}" in used:
        i += 1
    return f"t{i}"


def _remove_one(items, target):
    """Remove exactly one occurrence of `target` from the tuple/list."""
    out = list(items)
    out.remove(target)
    return out


def _replace_subtree(e, old, new):
    """Replace every occurrence of subtree `old` in e with `new`.
    (Used by EXTRACT_CSE; does not descend into a Let that binds a
    variable named the same as a Var inside `old` — but `old` is a
    value subtree, not a variable, so plain replacement is correct.)"""
    if e == old:
        return new
    r = e._rank
    if r == 2:
        return normalize(Add(tuple(_replace_subtree(t, old, new) for t in e.terms)))
    if r == 3:
        return normalize(Mul(tuple(_replace_subtree(f, old, new) for f in e.factors)))
    if r == 4:
        return normalize(Pow(_replace_subtree(e.base, old, new), e.exp))
    if r == 5:
        return normalize(Deriv(e.var, _replace_subtree(e.expr, old, new)))
    if r == 6:
        return Let(e.var, _replace_subtree(e.val, old, new),
                   _replace_subtree(e.body, old, new))
    if r == 7:
        return normalize(IfPos(_replace_subtree(e.cond, old, new),
                               _replace_subtree(e.then_br, old, new),
                               _replace_subtree(e.else_br, old, new)))
    if r == 8:
        return normalize(Call(e.name,
                              tuple(_replace_subtree(a, old, new) for a in e.args)))
    if r == 9:
        return normalize(Div(_replace_subtree(e.num, old, new),
                             _replace_subtree(e.den, old, new)))
    return e


_SITES = {
    "DISTRIBUTE": _distribute_sites,
    "FACTOR": _factor_sites,
    "EXPAND_POW": _expand_pow_sites,
    "COMBINE_POW": _combine_pow_sites,
    "COLLECT": _collect_sites,
    "SPLIT_COEFF": _split_coeff_sites,
    "ADD_CANCEL": _add_cancel_sites,
    "DIFF_SQUARES": _diff_squares_sites,
    "SUM_CUBES": _sum_cubes_sites,
    "DIFF_CUBES": _diff_cubes_sites,
    "FACTOR_QUADRATIC": _factor_quadratic_sites,
    "POW_PRODUCT": _pow_product_sites,
    "POW_POW": _pow_pow_sites,
    "EXPAND_SQUARE": _expand_square_sites,
    "FACTOR_SQUARE": _factor_square_sites,
    "EXPAND_PRODUCT": _expand_product_sites,
    "EXPAND_SQUARE_PROD": _expand_square_prod_sites,
    "DERIV_EXPAND": _deriv_expand_sites,
    "DERIV_MERGE": _deriv_merge_sites,
    "DERIV_LIFT": _deriv_lift_sites,
    "INLINE_LET": _inline_let_sites,
    "EXTRACT_CSE": _extract_cse_sites,
    "BRANCH_HOIST": _branch_hoist_sites,
    "BRANCH_FOLD": _branch_fold_sites,
    "EXP_MERGE": _exp_merge_sites,
    "EXP_SPLIT": _exp_split_sites,
    "EXP_POW": _exp_pow_sites,
    "COMMUTE_ADD": _commute_add_sites,
    "COMMUTE_MUL": _commute_mul_sites,
    "ASSOCIATE_ADD": _associate_add_sites,
    "ASSOCIATE_MUL": _associate_mul_sites,
    "COMPLETE_SQUARE": _complete_square_sites,
    "POW_ONE": _pow_one_sites,
    "SPLIT_DIV": _split_div_sites,
    "CANCEL_COMMON": _cancel_common_sites,
    "DIV_ONE": _div_one_sites,
    "MERGE_DIV": _merge_div_sites,
    "FACTOR_COMMON": _factor_common_sites,
    "REDUCE_FRAC": _reduce_frac_sites,
    "CANCEL_POW": _cancel_pow_sites,
    "DIV_POW_EXPAND": _div_pow_expand_sites,
    "SPLIT_DENOM": _split_denom_sites,
    "MUL_FRAC": _mul_frac_sites,
    "FLIP_DIV": _flip_div_sites,
    "ADD_FRAC": _add_frac_sites,
    "ZERO_DIV": _zero_div_sites,
}


def _params_for(move, site):
    """Param values for one site, in the same order the old layer used."""
    if move == "DISTRIBUTE":
        return [i for i, f in enumerate(site.factors) if isinstance(f, Add)]
    if move == "FACTOR":
        counts = {}
        for t in site.terms:
            for f in set(factor_tokens_of_term(t)):
                counts[f] = counts.get(f, 0) + 1
        return sorted([f for f, cnt in counts.items() if cnt >= 2], key=sort_key)
    if move == "EXPAND_POW":
        return [0]
    if move == "DERIV_EXPAND":
        return [0]
    if move == "DERIV_MERGE":
        return _deriv_merge_pairs(site)
    if move == "DERIV_LIFT":
        return [0]
    if move == "INLINE_LET":
        return [0]
    if move == "EXTRACT_CSE":
        return _cse_candidates(site)
    if move == "BRANCH_HOIST":
        return _branch_hoist_common(site)
    if move == "BRANCH_FOLD":
        return [0]
    if move == "EXP_MERGE":
        return [0]
    if move == "EXP_SPLIT":
        return [0]
    if move == "EXP_POW":
        return [0]
    if move == "COMMUTE_ADD":
        return list(range(len(site.terms) - 1))
    if move == "COMMUTE_MUL":
        return list(range(len(site.factors) - 1))
    if move == "ASSOCIATE_ADD":
        return list(range(len(site.terms) - 1))
    if move == "ASSOCIATE_MUL":
        return list(range(len(site.factors) - 1))
    if move == "COMPLETE_SQUARE":
        return _complete_square_pairs(site)
    if move == "POW_ONE":
        return [0]
    if move == "SPLIT_DIV":
        return [0]
    if move == "CANCEL_COMMON":
        return [0]
    if move == "DIV_ONE":
        return [0]
    if move == "MERGE_DIV":
        return _merge_div_pairs(site)
    if move == "FACTOR_COMMON":
        return [0]
    if move == "REDUCE_FRAC":
        return [0]
    if move == "CANCEL_POW":
        return [0]
    if move == "DIV_POW_EXPAND":
        return [0]
    if move == "SPLIT_DENOM":
        return list(range(len(site.den.factors)))
    if move == "MUL_FRAC":
        return _mul_frac_pairs(site)
    if move == "FLIP_DIV":
        return [0]
    if move == "ADD_FRAC":
        return _add_frac_pairs(site)
    if move == "ZERO_DIV":
        return [0]
    if move == "COMBINE_POW":
        counts = {}
        for f in site.factors:
            if not isinstance(f, Const):
                counts[f] = counts.get(f, 0) + 1
        return sorted([f for f, cnt in counts.items() if cnt >= 2], key=sort_key)
    if move == "COLLECT":
        groups = {}
        for t in site.terms:
            _, mon = split_term(t)
            if mon:
                groups[mon] = groups.get(mon, 0) + 1
        return sorted([mon for mon, cnt in groups.items() if cnt >= 2],
                      key=lambda mon: tuple(sort_key(x) for x in mon))
    if move == "SPLIT_COEFF":
        c_abs = abs(site.factors[0].n)
        return list(range(1, min(2, c_abs // 2) + 1))
    if move == "ADD_CANCEL":
        return list(range(len(_add_cancel_candidates(site))))
    if move == "DIFF_SQUARES":
        return _diff_squares_pairs(site)
    if move == "SUM_CUBES":
        return _sum_cubes_pairs(site)
    if move == "DIFF_CUBES":
        return _diff_cubes_pairs(site)
    if move == "FACTOR_QUADRATIC":
        return _quadratic_pairs(site)
    if move == "POW_PRODUCT":
        return [0]
    if move == "POW_POW":
        return [0]
    if move == "EXPAND_SQUARE":
        return [0]
    if move == "FACTOR_SQUARE":
        return _factor_square_matches(site)
    if move == "EXPAND_PRODUCT":
        return [0]
    if move == "EXPAND_SQUARE_PROD":
        return [i for i, f in enumerate(site.factors)
                if isinstance(f, Pow) and isinstance(f.base, Add)
                and len(f.base.terms) == 2 and f.exp == 2]
    raise ValueError(f"unknown move {move}")


def enumerate_legal_actions(root):
    """All legal (name, k, p) actions, in MOVE_ORDER, sites preorder."""
    actions = []
    for move in MOVE_ORDER:
        sites = _SITES[move](root)
        for k, (_, site) in enumerate(sites):
            for p in range(len(_params_for(move, site))):
                actions.append((move, k, p))
    return actions


def legal_names(root):
    return sorted({a[0] for a in enumerate_legal_actions(root)})


def _remove_one_factor(t, f):
    c, mon = split_term(t)
    if isinstance(f, Const):
        if f.n == -1 and c < 0:
            new_c = -c
            return normalize(Mul((Const(new_c),) + mon)) if mon else Const(new_c)
        if f.n > 1 and abs(c) % f.n == 0:
            new_c = c // f.n
            return normalize(Mul((Const(new_c),) + mon)) if mon else Const(new_c)
        raise ValueError(f"Const factor {f} not in term {t}")
    mon_list = list(mon)
    mon_list.remove(f)
    return normalize(Mul((Const(c),) + tuple(mon_list))) if mon_list else Const(c)


def _icbrt(n):
    """Exact integer cube root of n >= 0, or None if not a perfect cube."""
    if n < 0:
        return None
    lo, hi = 0, n
    while lo <= hi:
        mid = (lo + hi) // 2
        m3 = mid ** 3
        if m3 == n:
            return mid
        if m3 < n:
            lo = mid + 1
        else:
            hi = mid - 1
    return None


def _square_root_of_term(t):
    """(root, sign) if t is a square term, else None. A term is a
    square term iff |coeff| is a perfect square (coeff != 0) and every
    monomial factor is a Pow with an even exponent >= 2. A bare Var is
    NOT a square factor. root is the expression whose square is
    |term|; sign is +1 if the coefficient is positive, else -1."""
    c, mon = split_term(t)
    if c == 0:
        return None
    r = math.isqrt(abs(c))
    if r * r != abs(c):
        return None
    factors = []
    if r != 1:
        factors.append(Const(r))
    for f in mon:
        if not (isinstance(f, Pow) and f.exp >= 2 and f.exp % 2 == 0):
            return None
        e2 = f.exp // 2
        factors.append(Pow(f.base, e2) if e2 > 1 else f.base)
    if not factors:
        root = Const(1)
    elif len(factors) == 1:
        root = factors[0]
    else:
        root = normalize(Mul(tuple(factors)))
    return (root, 1 if c > 0 else -1)


def _cube_root_of_term(t):
    """(root, sign) if t is a cube term, else None. Same pattern as
    _square_root_of_term with cubes: |coeff| a perfect cube and every
    monomial factor a Pow with exponent >= 3 divisible by 3."""
    c, mon = split_term(t)
    if c == 0:
        return None
    r = _icbrt(abs(c))
    if r is None:
        return None
    factors = []
    if r != 1:
        factors.append(Const(r))
    for f in mon:
        if not (isinstance(f, Pow) and f.exp >= 3 and f.exp % 3 == 0):
            return None
        e3 = f.exp // 3
        factors.append(Pow(f.base, e3) if e3 > 1 else f.base)
    if not factors:
        root = Const(1)
    elif len(factors) == 1:
        root = factors[0]
    else:
        root = normalize(Mul(tuple(factors)))
    return (root, 1 if c > 0 else -1)


def _diff_squares_pairs(site):
    """[(plus_root, minus_root, plus_idx, minus_idx)] for DIFF_SQUARES:
    one entry per distinct (plus_root, minus_root), first occurrence
    in term order, sorted by (sort_key(plus_root), sort_key(minus_root))."""
    plus, minus = [], []
    for i, t in enumerate(site.terms):
        sq = _square_root_of_term(t)
        if sq is None:
            continue
        root, sign = sq
        (plus if sign > 0 else minus).append((root, i))
    pairs = {}
    for pr, pi in plus:
        for mr, mi in minus:
            if (pr, mr) not in pairs:
                pairs[(pr, mr)] = (pi, mi)
    return [(pr, mr, pi, mi)
            for (pr, mr), (pi, mi) in sorted(
                pairs.items(),
                key=lambda kv: (sort_key(kv[0][0]), sort_key(kv[0][1])))]


def _sum_cubes_pairs(site):
    """[(root_a, root_b, idx_a, idx_b)] for SUM_CUBES: two DISTINCT
    +cube terms, root_a <= root_b by sort_key (the identity is
    symmetric in a, b), first occurrence in term order, sorted by
    (sort_key(root_a), sort_key(root_b))."""
    roots = []
    for i, t in enumerate(site.terms):
        cb = _cube_root_of_term(t)
        if cb is None:
            continue
        root, sign = cb
        if sign > 0:
            roots.append((root, i))
    pairs = {}
    for a in range(len(roots)):
        for b in range(a + 1, len(roots)):
            ra, ia = roots[a]
            rb, ib = roots[b]
            if sort_key(ra) <= sort_key(rb):
                key, idx = (ra, rb), (ia, ib)
            else:
                key, idx = (rb, ra), (ib, ia)
            if key not in pairs:
                pairs[key] = idx
    return [(ra, rb, ia, ib)
            for (ra, rb), (ia, ib) in sorted(
                pairs.items(),
                key=lambda kv: (sort_key(kv[0][0]), sort_key(kv[0][1])))]


def _diff_cubes_pairs(site):
    """[(plus_root, minus_root, plus_idx, minus_idx)] for DIFF_CUBES:
    same shape as _diff_squares_pairs, with cube roots."""
    plus, minus = [], []
    for i, t in enumerate(site.terms):
        cb = _cube_root_of_term(t)
        if cb is None:
            continue
        root, sign = cb
        (plus if sign > 0 else minus).append((root, i))
    pairs = {}
    for pr, pi in plus:
        for mr, mi in minus:
            if (pr, mr) not in pairs:
                pairs[(pr, mr)] = (pi, mi)
    return [(pr, mr, pi, mi)
            for (pr, mr), (pi, mi) in sorted(
                pairs.items(),
                key=lambda kv: (sort_key(kv[0][0]), sort_key(kv[0][1])))]


def _quadratic_pairs(site):
    """[(x, r, s)] for FACTOR_QUADRATIC, sorted by r. Empty unless the
    site is an Add of exactly 3 terms forming a monic quadratic
    x^2 + b*x + c (b, c != 0) with at least one integer (r, s) with
    r + s == b and r*s == c. Pairs are deduped with r <= s."""
    if len(site.terms) != 3:
        return []
    x = None
    lin = None  # (var, coeff)
    c = None
    for t in site.terms:
        coeff, mon = split_term(t)
        if (isinstance(t, Pow) and t.exp == 2 and isinstance(t.base, Var)
                and coeff == 1):
            if x is not None:
                return []
            x = t.base
        elif len(mon) == 1 and isinstance(mon[0], Var) and coeff != 0:
            if lin is not None:
                return []
            lin = (mon[0], coeff)
        elif isinstance(t, Const) and t.n != 0:
            if c is not None:
                return []
            c = t.n
        else:
            return []
    if x is None or lin is None or c is None:
        return []
    if lin[0] != x:
        return []
    b = lin[1]
    pairs = set()
    ac = abs(c)
    d = 1
    while d * d <= ac:
        if ac % d == 0:
            for r in (d, -d, ac // d, -(ac // d)):
                if r != 0 and c % r == 0:
                    s = c // r
                    if r + s == b and r <= s:
                        pairs.add((r, s))
        d += 1
    return [(x, r, s) for r, s in sorted(pairs)]


def apply_step(root, step):
    """Apply one (name, k, p) step; None if illegal. Mirrors old semantics."""
    move, k, p = step
    if step not in enumerate_legal_actions(root):
        return None
    sites = _SITES[move](root)
    path, site = sites[k]
    if move == "DISTRIBUTE":
        add_indices = [i for i, f in enumerate(site.factors) if isinstance(f, Add)]
        target_idx = add_indices[p]
        target_add = site.factors[target_idx]
        other = site.factors[:target_idx] + site.factors[target_idx + 1:]
        new_sub = Add(tuple(Mul(other + (s,)) for s in target_add.terms))
    elif move == "FACTOR":
        counts = {}
        for t in site.terms:
            for f in set(factor_tokens_of_term(t)):
                counts[f] = counts.get(f, 0) + 1
        common = sorted([f for f, cnt in counts.items() if cnt >= 2], key=sort_key)
        f = common[p]
        matched, rest = [], []
        for t in site.terms:
            if f in set(factor_tokens_of_term(t)):
                matched.append(_remove_one_factor(t, f))
            else:
                rest.append(t)
        inner = Add(tuple(matched)) if len(matched) > 1 else matched[0]
        factored = Mul((f, inner))
        new_terms = rest + [factored]
        new_sub = Add(tuple(new_terms)) if len(new_terms) > 1 else new_terms[0]
    elif move == "EXPAND_POW":
        new_sub = Mul(tuple(site.base for _ in range(site.exp)))
    elif move == "DERIV_EXPAND":
        # Replace d/dvar(expr) with the computed derivative. Value-
        # preserving: the derivative is evaluated, not changed.
        new_sub = differentiate(site.expr, site.var)
    elif move == "DERIV_MERGE":
        # Linearity: d/dv(A) + c*d/dv(B) -> d/dv(A + c*B). Merge two
        # simple derivative terms with the same var into one Deriv.
        # Value-preserving: the derivative of a sum is the sum of the
        # derivatives. Engine E (2026-11-09).
        var, i, j = _deriv_merge_pairs(site)[p]
        _, c1, inner1 = _deriv_term_info(site.terms[i])
        _, c2, inner2 = _deriv_term_info(site.terms[j])
        s1 = Mul((Const(c1), inner1)) if c1 != 1 else inner1
        s2 = Mul((Const(c2), inner2)) if c2 != 1 else inner2
        merged = Deriv(var, Add((s1, s2)))
        new_terms = [t for k, t in enumerate(site.terms) if k != i and k != j]
        new_terms.append(merged)
        new_sub = Add(tuple(new_terms)) if len(new_terms) > 1 else new_terms[0]
    elif move == "DERIV_LIFT":
        # Exact power-rule inverse: c*u^exp -> d/du(sign*u^(exp+1)),
        # where |c| == exp+1. E.g. 2*x -> d/dx(x^2), 3*x^2 -> d/dx(x^3).
        # Value-preserving and integer-exact. Engine E (2026-11-09).
        var, exp, sign = _deriv_lift_info(site)
        inner = Pow(Var(var), exp + 1)
        if sign < 0:
            inner = Mul((Const(-1), inner))
        new_sub = Deriv(var, inner)
    elif move == "INLINE_LET":
        # Beta-reduction: let v = val in body -> body[v := val].
        # Value-preserving (substitute is capture-avoiding). Engine G.
        new_sub = substitute(site.body, site.var, site.val)
    elif move == "EXTRACT_CSE":
        # Name a repeated subtree S: wrap the site in Let(t_k, S, body)
        # where body has every S replaced by Var(t_k). Value-preserving
        # (naming a subexpression does not change its value). Engine G.
        # The fresh name is derived from the whole root's symbols.
        s = _cse_candidates(site)[p]
        name = _fresh_let_name(root)
        body = _replace_subtree(site, s, Var(name))
        new_sub = Let(name, s, body)
    elif move == "BRANCH_HOIST":
        # IfPos(c, Add(A,B), Add(A,C)) -> Add(A, IfPos(c,B,C)); same for
        # Mul. Value-preserving by case analysis on c. Engine G.
        kind, common = _branch_hoist_common(site)[p]
        t, e = site.then_br, site.else_br
        if kind == "add":
            t_rest = _remove_one(t.terms, common)
            e_rest = _remove_one(e.terms, common)
            t_new = Add(tuple(t_rest)) if len(t_rest) > 1 else t_rest[0]
            e_new = Add(tuple(e_rest)) if len(e_rest) > 1 else e_rest[0]
            new_sub = Add((common, IfPos(site.cond, t_new, e_new)))
        else:
            t_rest = _remove_one(t.factors, common) if isinstance(t, Mul) else t
            e_rest = _remove_one(e.factors, common) if isinstance(e, Mul) else e
            t_new = Mul(tuple(t_rest)) if len(t_rest) > 1 else t_rest[0]
            e_new = Mul(tuple(e_rest)) if len(e_rest) > 1 else e_rest[0]
            new_sub = Mul((common, IfPos(site.cond, t_new, e_new)))
    elif move == "BRANCH_FOLD":
        # IfPos(c, A, A) -> A (branches equal by canonical form).
        # Value-preserving (both branches are A). Engine G.
        new_sub = normalize(site.then_br)
    elif move == "COMBINE_POW":
        counts = {}
        for f in site.factors:
            if not isinstance(f, Const):
                counts[f] = counts.get(f, 0) + 1
        rep = sorted([f for f, cnt in counts.items() if cnt >= 2], key=sort_key)[p]
        used = 0
        new_factors = []
        for f in site.factors:
            if f == rep and used < 4:
                used += 1
            else:
                new_factors.append(f)
        new_factors.append(Pow(rep, used))
        new_sub = Mul(tuple(new_factors))
    elif move == "COLLECT":
        groups = {}
        for t in site.terms:
            _, mon = split_term(t)
            if mon:
                groups[mon] = groups.get(mon, 0) + 1
        rep_mons = sorted(
            [mon for mon, cnt in groups.items() if cnt >= 2],
            key=lambda mon: tuple(sort_key(x) for x in mon),
        )
        target_mon = rep_mons[p]
        c_sum = 0
        new_terms = []
        for t in site.terms:
            c, mon = split_term(t)
            if mon == target_mon:
                c_sum += c
            else:
                new_terms.append(t)
        if c_sum != 0:
            new_terms.append(Mul((Const(c_sum),) + target_mon))
        new_sub = Add(tuple(new_terms)) if new_terms else Const(0)
    elif move == "SPLIT_COEFF":
        c = site.factors[0].n
        rest = site.factors[1:]
        # p indexes the value list [1..min(2, |c|//2)] (same index
        # convention as every other move; the old layer used the
        # value itself as p, which is NOT the convention here).
        vals = list(range(1, min(2, abs(c) // 2) + 1))
        c1 = (1 if c > 0 else -1) * vals[p]
        c2 = c - c1
        new_sub = Add((Mul((Const(c1),) + rest), Mul((Const(c2),) + rest)))
    elif move == "ADD_CANCEL":
        u = _add_cancel_candidates(site)[p]
        new_sub = Add(site.terms + (u, Mul((Const(-1), u))))
    elif move == "DIFF_SQUARES":
        pr, mr, pi, mi = _diff_squares_pairs(site)[p]
        a, b = pr, mr
        diff = Add((a, Mul((Const(-1), b))))
        summ = Add((a, b))
        factored = Mul((diff, summ))
        new_terms = [t for j, t in enumerate(site.terms) if j != pi and j != mi]
        new_terms.append(factored)
        new_sub = Add(tuple(new_terms)) if len(new_terms) > 1 else new_terms[0]
    elif move == "SUM_CUBES":
        ra, rb, ia, ib = _sum_cubes_pairs(site)[p]
        a, b = ra, rb
        sum_ab = Add((a, b))
        quad = Add((Mul((a, a)),
                    Mul((Const(-1), Mul((a, b)))),
                    Mul((b, b))))
        factored = Mul((sum_ab, quad))
        new_terms = [t for j, t in enumerate(site.terms) if j != ia and j != ib]
        new_terms.append(factored)
        new_sub = Add(tuple(new_terms)) if len(new_terms) > 1 else new_terms[0]
    elif move == "DIFF_CUBES":
        pr, mr, pi, mi = _diff_cubes_pairs(site)[p]
        a, b = pr, mr
        diff = Add((a, Mul((Const(-1), b))))
        quad = Add((Mul((a, a)), Mul((a, b)), Mul((b, b))))
        factored = Mul((diff, quad))
        new_terms = [t for j, t in enumerate(site.terms) if j != pi and j != mi]
        new_terms.append(factored)
        new_sub = Add(tuple(new_terms)) if len(new_terms) > 1 else new_terms[0]
    elif move == "FACTOR_QUADRATIC":
        x, r, s = _quadratic_pairs(site)[p]
        new_sub = Mul((Add((x, Const(r))), Add((x, Const(s)))))
    elif move == "POW_PRODUCT":
        # (a*b*...)^n -> a^n * b^n * ... (each factor keeps the
        # exponent; normalize folds Const factors, e.g. (2*x)^2
        # -> 4*x^2). Value-preserving: each factor is raised, not
        # the product as a whole, so the product of the powers
        # equals the power of the product.
        new_sub = Mul(tuple(Pow(f, site.exp) for f in site.base.factors))
    elif move == "POW_POW":
        # (a^m)^n -> a^(m*n). The site list is capped at m*n <=
        # MAX_EXP (4), so the result always validates; a collapse
        # past the ceiling is never offered (see _pow_pow_sites).
        inner = site.base
        new_sub = Pow(inner.base, inner.exp * site.exp)
    elif move == "EXPAND_SQUARE":
        # (a+b)^2 -> a^2 + 2ab + b^2 in one step. normalize folds
        # constants, so (x+2)^2 -> x^2 + 4*x + 4 and (a-b)^2 (b the
        # negative term) gets the -2ab middle term. The squares use
        # the absolute term ((-x)^2 == x^2), so the b^2 term comes
        # out clean. Value-preserving: it is the square of the
        # same sum.
        a, b = site.base.terms
        new_sub = Add((Pow(_abs_term(a), 2), Mul((Const(2), a, b)),
                       Pow(_abs_term(b), 2)))
    elif move == "FACTOR_SQUARE":
        # a^2 +/- 2ab + b^2 -> (a +/- b)^2. The sign comes from the
        # middle term's coefficient. Inverse of EXPAND_SQUARE and a
        # compression move (3 terms -> 1 power).
        a, b, sign, _ia, _im, _ib = _factor_square_matches(site)[p]
        inner = Add((a, b)) if sign > 0 else Add((a, Mul((Const(-1), b))))
        new_sub = Pow(inner, 2)
    elif move == "EXPAND_PRODUCT":
        # (a+b)(c+d)... -> ac+ad+bc+bd... in one step: the Cartesian
        # product of all Add factors' terms, each multiplied by the
        # non-Add factors. DISTRIBUTE does one Add factor at a time;
        # this does all of them. Value-preserving: multinomial
        # expansion. No new powers are created (terms are only
        # multiplied), so no MAX_EXP concern.
        adds = [f for f in site.factors if isinstance(f, Add)]
        other = [f for f in site.factors if not isinstance(f, Add)]
        terms = []
        for combo in itertools.product(*[a.terms for a in adds]):
            terms.append(Mul(tuple(other) + combo))
        new_sub = Add(tuple(terms))
    elif move == "EXPAND_SQUARE_PROD":
        # (a+b)*(c+d)^2 -> expand the square into its trinomial,
        # then distribute the remaining factors over it, in one
        # step. E.g. (wg+wh)*(dc+ng)^2 -> (wg+wh)*dc^2 +
        # (wg+wh)*2*dc*ng + (wg+wh)*ng^2. Value-preserving: it is
        # EXPAND_SQUARE followed by DISTRIBUTE. The square's terms
        # use the absolute term ((-x)^2 == x^2), as in EXPAND_SQUARE.
        sq_idx = [i for i, f in enumerate(site.factors)
                  if isinstance(f, Pow) and isinstance(f.base, Add)
                  and len(f.base.terms) == 2 and f.exp == 2]
        target = site.factors[sq_idx[p]]
        a, b = target.base.terms
        tri = (Pow(_abs_term(a), 2), Mul((Const(2), a, b)),
               Pow(_abs_term(b), 2))
        other = [f for j, f in enumerate(site.factors) if j != sq_idx[p]]
        new_sub = Add(tuple(Mul(tuple(other) + (t,)) for t in tri))
    elif move == "EXP_MERGE":
        # exp(a)*exp(b) -> exp(a+b). Value-preserving: the product of
        # exponentials is the exponential of the sum. Merges the first
        # two exp factors (p == 0, the only param).
        exps = [f for f in site.factors
                if isinstance(f, Call) and f.name == "exp"]
        a, b = exps[0].args[0], exps[1].args[0]
        merged = Call("exp", (normalize(Add((a, b))),))
        rest = []
        skipped = 0
        for f in site.factors:
            if isinstance(f, Call) and f.name == "exp" and skipped < 2:
                skipped += 1
            else:
                rest.append(f)
        new_factors = rest + [merged]
        new_sub = Mul(tuple(new_factors)) if len(new_factors) > 1 else new_factors[0]
    elif move == "EXP_SPLIT":
        # exp(a+b) -> exp(a)*exp(b). Value-preserving: the exponential
        # of a sum is the product of the exponentials.
        terms = site.args[0].terms
        new_sub = Mul(tuple(Call("exp", (t,)) for t in terms))
    elif move == "EXP_POW":
        # (exp(a))^n -> exp(n*a). Value-preserving: (exp(a))^n = exp(n*a).
        # n <= MAX_EXP (4), so the result always validates.
        new_sub = Call("exp", (normalize(Mul((Const(site.exp), site.base.args[0]))),))
    elif move == "COMMUTE_ADD":
        # Swap adjacent terms. NOTE: normalize re-sorts, so the result
        # is the original tree (a legal no-op; see _commute_add_sites).
        terms = list(site.terms)
        terms[p], terms[p + 1] = terms[p + 1], terms[p]
        new_sub = Add(tuple(terms))
    elif move == "COMMUTE_MUL":
        # Swap adjacent factors. NOTE: normalize re-sorts (legal no-op).
        factors = list(site.factors)
        factors[p], factors[p + 1] = factors[p + 1], factors[p]
        new_sub = Mul(tuple(factors))
    elif move == "ASSOCIATE_ADD":
        # Regroup at split p: terms[:p+1] | terms[p+1:]. NOTE: normalize
        # flattens nested Adds, so the result is the original tree
        # (a legal no-op; see _associate_add_sites).
        left = site.terms[:p + 1]
        right = site.terms[p + 1:]
        l = Add(left) if len(left) > 1 else left[0]
        r = Add(right) if len(right) > 1 else right[0]
        new_sub = Add((l, r))
    elif move == "ASSOCIATE_MUL":
        # Regroup at split p. NOTE: normalize flattens (legal no-op).
        left = site.factors[:p + 1]
        right = site.factors[p + 1:]
        l = Mul(left) if len(left) > 1 else left[0]
        r = Mul(right) if len(right) > 1 else right[0]
        new_sub = Mul((l, r))
    elif move == "COMPLETE_SQUARE":
        # x^2 + b*x -> (x + b/2)^2 - (b/2)^2, b even. Exact: b//2 is
        # an integer, so no fraction ever appears.
        x, b = _complete_square_pairs(site)[p]
        half = b // 2
        new_sub = Add((Pow(Add((x, Const(half))), 2),
                       Const(-(half * half))))
    elif move == "POW_ONE":
        # x^1 -> x.
        new_sub = site.base
    elif move == "SPLIT_DIV":
        # (a+b)/c -> a/c + b/c.
        new_sub = Add(tuple(Div(t, site.den) for t in site.num.terms))
    elif move == "CANCEL_COMMON":
        # (a*b)/a -> b: drop the first factor equal to the denominator.
        factors = list(site.num.factors)
        factors.remove(site.den)
        new_sub = Mul(tuple(factors))
    elif move == "DIV_ONE":
        # a/1 -> a.
        new_sub = site.num
    elif move == "MERGE_DIV":
        # a/c + b/c -> (a+b)/c.
        den = _merge_div_pairs(site)[p]
        nums, rest = [], []
        for t in site.terms:
            if isinstance(t, Div) and t.den == den:
                nums.append(t.num)
            else:
                rest.append(t)
        new_terms = rest + [Div(Add(tuple(nums)), den)]
        new_sub = Add(tuple(new_terms)) if len(new_terms) > 1 else new_terms[0]
    elif move == "FACTOR_COMMON":
        # 2x+4 -> 2(x+2): divide every term's coefficient by the
        # gcd g. Exact: g divides each coefficient by construction.
        g = _factor_common_gcd(site)
        new_terms = []
        for t in site.terms:
            c, mon = split_term(t)
            nc = c // g
            new_terms.append(normalize(Mul((Const(nc),) + mon))
                             if mon else Const(nc))
        new_sub = Mul((Const(g), Add(tuple(new_terms))))
    elif move == "REDUCE_FRAC":
        # 6/4 -> 3/2: divide both Consts by their gcd. The site
        # excludes b | a, so the result never folds to a Const.
        a, b = site.num.n, site.den.n
        g = math.gcd(abs(a), abs(b))
        new_sub = Div(Const(a // g), Const(b // g))
    elif move == "CANCEL_POW":
        # x^3/x^2 -> x, x^3/x -> x^2. normalize collapses Pow(b, 1)
        # to b at the end of apply_step.
        b, n, m = _cancel_pow_info(site)
        new_sub = Pow(b, n - m)
    elif move == "DIV_POW_EXPAND":
        # (x/2)^2 -> x^2/4. normalize folds Const powers (2^2 -> 4).
        new_sub = Div(Pow(site.base.num, site.exp),
                      Pow(site.base.den, site.exp))
    elif move == "SPLIT_DENOM":
        # x/(2*y) -> (x/2)/y: p picks which denominator factor is
        # divided out first; the rest stays the denominator.
        factors = site.den.factors
        f = factors[p]
        rest = factors[:p] + factors[p + 1:]
        den2 = Mul(rest) if len(rest) > 1 else rest[0]
        new_sub = Div(Div(site.num, f), den2)
    elif move == "MUL_FRAC":
        # (x/2)*(y/3) -> (x*y)/6: merge the p-th pair of Div
        # factors; any other factors stay.
        i, j = _mul_frac_pairs(site)[p]
        di, dj = site.factors[i], site.factors[j]
        merged = Div(Mul((di.num, dj.num)), Mul((di.den, dj.den)))
        rest = [f for k, f in enumerate(site.factors)
                if k != i and k != j]
        factors = rest + [merged]
        new_sub = Mul(tuple(factors)) if len(factors) > 1 else factors[0]
    elif move == "FLIP_DIV":
        # 1/(x/2) -> 2/x: swap the inner fraction's sides.
        new_sub = Div(site.den.den, site.den.num)
    elif move == "ADD_FRAC":
        # x/2 + y/3 -> (3x+2y)/6: cross-multiply the p-th pair of
        # Div terms (unlike denominators only); other terms stay.
        i, j = _add_frac_pairs(site)[p]
        di, dj = site.terms[i], site.terms[j]
        num = Add((Mul((di.num, dj.den)), Mul((dj.num, di.den))))
        den = Mul((di.den, dj.den))
        combined = Div(num, den)
        rest = [t for k, t in enumerate(site.terms)
                if k != i and k != j]
        terms = rest + [combined]
        new_sub = Add(tuple(terms)) if len(terms) > 1 else terms[0]
    elif move == "ZERO_DIV":
        # 0/x -> 0.
        new_sub = Const(0)
    else:
        raise ValueError(f"unknown move {move}")
    return normalize(replace_at_path(root, path, new_sub))


def expand_sequence(seq):
    """Expand macro items to their constituent singles; singles pass through."""
    out = []
    for item in seq:
        if item in MACROS:
            out.extend(MACROS[item])
        else:
            out.append(item)
    return out


def apply_sequence(expr, seq, rng):
    """Apply a mutation-function sequence to an equation.

    Each item expands (macros to singles); each single picks one legal
    action via the seeded rng. The trace stops at the first single with
    no legal action (stopped=True). Steps that apply but leave the
    equation unchanged are recorded with changed=False and do NOT stop
    the trace. Returns a trace dict with rendered states for reporting.
    """
    states = [expr]
    steps = []
    stopped = False
    stopped_at = None
    cur = expr
    for item in seq:
        if stopped:
            break
        for single in expand_sequence([item]):
            actions = [a for a in enumerate_legal_actions(cur) if a[0] == single]
            if not actions:
                stopped = True
                stopped_at = (item, single)
                break
            action = rng.choice(actions)
            try:
                new = apply_step(cur, action)
            except Exception:
                stopped = True
                stopped_at = (item, single, "exception")
                break
            if new is None:
                stopped = True
                stopped_at = (item, single, "apply_none")
                break
            steps.append({
                "item": item, "move": single, "k": action[1], "p": action[2],
                "changed": new != cur,
            })
            cur = new
            states.append(cur)
    return {
        "states": states,
        "rendered": [render(s) for s in states],
        "steps": steps,
        "stopped": stopped,
        "stopped_at": stopped_at,
    }
