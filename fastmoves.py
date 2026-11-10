#!/usr/bin/env python3
"""fastmoves: bit-identical fast path for moves.apply_sequence, plus two
OPT-IN application policies (skip-illegal, novelty-guided choice).
"""
import itertools
import random
from functools import lru_cache

from expr import (Add, Call, Const, IfPos, Let, Mul, Pow, Var, MAX_EXP, _C0, _CM1, _const, _var,
                  MASK_ADD, MASK_MUL, MASK_POW, MASK_DERIV, MASK_LET, MASK_IFPOS,
                  MASK_EXP_POW, MASK_DISTRIBUTE, MASK_POW_PROD, MASK_POW_POW,
                  MASK_EXP_SQ, MASK_EXP_PROD, MASK_EXP_SQ_PROD, MASK_SPLIT_COEFF,
                  _nodes_with_mask, _factor_tokens_tuple, _symbols_frozenset,
                  differentiate, norm_add, norm_deriv, norm_mul, norm_pow, normalize,
                  render, replace_and_normalize, replace_at_path, sort_key,
                  split_term, factor_tokens_of_term, substitute)
from moves import (MACROS, _SITES, _params_for, _add_cancel_candidates,
                   _remove_one_factor, _diff_squares_pairs,
                   _sum_cubes_pairs, _diff_cubes_pairs, _quadratic_pairs,
                   _factor_square_matches, _abs_term,
                   _deriv_merge_pairs, _deriv_lift_info, _deriv_term_info,
                   _cse_candidates, _branch_hoist_common, _fresh_let_name,
                   _remove_one, _replace_subtree,
                   expand_sequence)

MOVE_REQ_MASK = {
    "ADD_CANCEL": MASK_ADD,
    "FACTOR": MASK_ADD,
    "COLLECT": MASK_ADD,
    "DIFF_SQUARES": MASK_ADD,
    "SUM_CUBES": MASK_ADD,
    "DIFF_CUBES": MASK_ADD,
    "FACTOR_QUADRATIC": MASK_ADD,
    "FACTOR_SQUARE": MASK_ADD,
    "COMBINE_POW": MASK_MUL,
    "SPLIT_COEFF": MASK_SPLIT_COEFF,
    "DISTRIBUTE": MASK_DISTRIBUTE,
    "EXPAND_PRODUCT": MASK_EXP_PROD,
    "EXPAND_SQUARE_PROD": MASK_EXP_SQ_PROD,
    "EXPAND_POW": MASK_EXP_POW,
    "POW_PRODUCT": MASK_POW_PROD,
    "POW_POW": MASK_POW_POW,
    "EXPAND_SQUARE": MASK_EXP_SQ,
    "DERIV_EXPAND": MASK_DERIV,
    "DERIV_MERGE": MASK_ADD | MASK_DERIV,
    "DERIV_LIFT": MASK_MUL | MASK_POW,
    "INLINE_LET": MASK_LET,
    "BRANCH_HOIST": MASK_IFPOS,
    "BRANCH_FOLD": MASK_IFPOS,
    "EXP_MERGE": MASK_MUL,
    "EXP_POW": MASK_POW,
}

_EXACT_MASK_MOVES = {
    "ADD_CANCEL": MASK_ADD,
    "DERIV_EXPAND": MASK_DERIV,
    "EXPAND_POW": MASK_EXP_POW,
    "POW_PRODUCT": MASK_POW_PROD,
    "POW_POW": MASK_POW_POW,
    "EXPAND_SQUARE": MASK_EXP_SQ,
    "DISTRIBUTE": MASK_DISTRIBUTE,
    "EXPAND_PRODUCT": MASK_EXP_PROD,
    "EXPAND_SQUARE_PROD": MASK_EXP_SQ_PROD,
    "SPLIT_COEFF": MASK_SPLIT_COEFF,
}


@lru_cache(maxsize=1 << 16)
def _mon_to_mul(mon):
    return Mul(mon)


@lru_cache(maxsize=1 << 17)
def _add_cancel_cached(site):
    """Fast cached _add_cancel_candidates (identical to moves._add_cancel_candidates)."""
    cands = []
    seen = set()
    syms = _symbols_frozenset(site)
    if syms:
        v0 = _var(min(syms))
        cands.append(v0)
        seen.add(v0)
    for t in site.terms:
        _, mon = split_term(t)
        if not mon:
            continue
        u = mon[0] if len(mon) == 1 else _mon_to_mul(mon)
        if u not in seen:
            seen.add(u)
            cands.append(u)
    cands.sort(key=sort_key)
    return tuple(cands[:5])


@lru_cache(maxsize=1 << 17)
def _site_params(move, site):
    """Cached tuple of parameters for (move, site)."""
    if move == "DISTRIBUTE":
        return tuple(i for i, f in enumerate(site.factors) if f._rank == 2)
    if move == "FACTOR":
        counts = {}
        for t in site.terms:
            for f in set(_factor_tokens_tuple(t)):
                counts[f] = counts.get(f, 0) + 1
        common = [f for f, cnt in counts.items() if cnt >= 2]
        if not common:
            return ()
        common.sort(key=sort_key)
        return tuple(common)
    if move in ("EXPAND_POW", "DERIV_EXPAND", "POW_PRODUCT", "POW_POW", "EXPAND_SQUARE", "EXPAND_PRODUCT"):
        return (0,)
    if move == "DERIV_LIFT":
        # Single param, but ONLY if this Mul is actually liftable (else
        # the fast path would offer DERIV_LIFT on non-liftable Muls and
        # diverge from the slow path).
        return (0,) if _deriv_lift_info(site) is not None else ()
    if move == "DERIV_MERGE":
        return tuple(_deriv_merge_pairs(site))
    if move == "INLINE_LET":
        return (0,)
    if move == "BRANCH_FOLD":
        # Only offer the fold when the branches are equal by CANONICAL
        # (normalized) form — the CODE2 fix. Otherwise the fast path
        # would offer BRANCH_FOLD on unequal branches and diverge from
        # the slow path.
        return (0,) if normalize(site.then_br) == normalize(site.else_br) else ()
    if move == "BRANCH_HOIST":
        return tuple(_branch_hoist_common(site))
    if move == "EXTRACT_CSE":
        return tuple(_cse_candidates(site))
    if move == "COMBINE_POW":
        counts = {}
        for f in site.factors:
            if f._rank != 0:
                counts[f] = counts.get(f, 0) + 1
        rep = [f for f, cnt in counts.items() if cnt >= 2]
        if not rep:
            return ()
        rep.sort(key=sort_key)
        return tuple(rep)
    if move == "COLLECT":
        groups = {}
        for t in site.terms:
            _, mon = split_term(t)
            if mon:
                groups[mon] = groups.get(mon, 0) + 1
        rep_mons = [mon for mon, cnt in groups.items() if cnt >= 2]
        if not rep_mons:
            return ()
        rep_mons.sort(key=lambda mon: tuple(sort_key(x) for x in mon))
        return tuple(rep_mons)
    if move == "SPLIT_COEFF":
        c_abs = abs(site.factors[0].n)
        return (1,) if c_abs // 2 == 1 else (1, 2)
    if move == "ADD_CANCEL":
        return _add_cancel_cached(site)
    if move == "DIFF_SQUARES":
        return tuple(_diff_squares_pairs(site))
    if move == "SUM_CUBES":
        return tuple(_sum_cubes_pairs(site))
    if move == "DIFF_CUBES":
        return tuple(_diff_cubes_pairs(site))
    if move == "FACTOR_QUADRATIC":
        return tuple(_quadratic_pairs(site))
    if move == "FACTOR_SQUARE":
        return tuple(_factor_square_matches(site))
    if move == "EXPAND_SQUARE_PROD":
        return tuple(
            i for i, f in enumerate(site.factors)
            if f._rank == 4 and (f._self_mask & 256)
        )
    return tuple(_params_for(move, site))


@lru_cache(maxsize=1 << 17)
def _sites(move, root):
    """Fast site finder using 12-bit subtree masks to prune non-matching subtrees in O(1)."""
    req = MOVE_REQ_MASK.get(move, 0)
    if req and not (root._mask & req):
        return ()
    exact = _EXACT_MASK_MOVES.get(move)
    if exact is not None:
        return _nodes_with_mask(root, exact)
    if move in ("COMBINE_POW", "DERIV_LIFT"):
        return tuple(pn for pn in _nodes_with_mask(root, MASK_MUL) if _site_params(move, pn[1]))
    if move == "INLINE_LET":
        return tuple(pn for pn in _nodes_with_mask(root, MASK_LET) if _site_params(move, pn[1]))
    if move in ("BRANCH_HOIST", "BRANCH_FOLD"):
        return tuple(pn for pn in _nodes_with_mask(root, MASK_IFPOS) if _site_params(move, pn[1]))
    if move in ("FACTOR", "COLLECT", "DIFF_SQUARES", "SUM_CUBES", "DIFF_CUBES", "FACTOR_QUADRATIC", "FACTOR_SQUARE", "DERIV_MERGE"):
        return tuple(pn for pn in _nodes_with_mask(root, MASK_ADD) if _site_params(move, pn[1]))
    return tuple(_SITES[move](root))


@lru_cache(maxsize=1 << 17)
def _nparams(move, site):
    """Cached parameter count for (move, site)."""
    if move in ("EXPAND_POW", "DERIV_EXPAND", "POW_PRODUCT", "POW_POW", "EXPAND_SQUARE", "EXPAND_PRODUCT",
                "INLINE_LET"):
        return 1
    if move == "BRANCH_FOLD":
        return 1 if normalize(site.then_br) == normalize(site.else_br) else 0
    if move == "DERIV_LIFT":
        return 1 if _deriv_lift_info(site) is not None else 0
    return len(_site_params(move, site))


@lru_cache(maxsize=1 << 17)
def _actions_tuple(root, move):
    """Cached tuple of all legal (move, k, p) actions for (root, move)."""
    req = MOVE_REQ_MASK.get(move, 0)
    if req and not (root._mask & req):
        return ()
    sites = _sites(move, root)
    if not sites:
        return ()
    if move in ("EXPAND_POW", "DERIV_EXPAND", "DERIV_LIFT", "POW_PRODUCT", "POW_POW", "EXPAND_SQUARE", "EXPAND_PRODUCT",
                "INLINE_LET", "BRANCH_FOLD"):
        return tuple((move, k, 0) for k in range(len(sites)))
    out = []
    for k, (_, site) in enumerate(sites):
        for p in range(len(_site_params(move, site))):
            out.append((move, k, p))
    return tuple(out)


def actions_for(root, move):
    """All legal (move, k, p) for ONE move type."""
    return list(_actions_tuple(root, move))


@lru_cache(maxsize=1 << 18)
def apply_unchecked(root, move, k, p):
    """Same rewrite as moves.apply_step for an action known to be
    legal (it came from actions_for). Cached on (root, move, k, p)."""
    sites = _sites(move, root)
    path, site = sites[k]
    if move == "DISTRIBUTE":
        target_idx = _site_params("DISTRIBUTE", site)[p]
        target_add = site.factors[target_idx]
        other = site.factors[:target_idx] + site.factors[target_idx + 1:]
        norm_sub = norm_add([norm_mul(other + (s,)) for s in target_add.terms])
    elif move == "FACTOR":
        f = _site_params("FACTOR", site)[p]
        matched, rest = [], []
        for t in site.terms:
            if f in _factor_tokens_tuple(t):
                matched.append(_remove_one_factor(t, f))
            else:
                rest.append(t)
        inner = norm_add(matched) if len(matched) > 1 else matched[0]
        factored = norm_mul((f, inner))
        new_terms = rest + [factored]
        norm_sub = norm_add(new_terms) if len(new_terms) > 1 else new_terms[0]
    elif move == "EXPAND_POW":
        norm_sub = norm_mul([site.base] * site.exp)
    elif move == "COMBINE_POW":
        rep = _site_params("COMBINE_POW", site)[p]
        used = 0
        new_factors = []
        for f in site.factors:
            if f == rep and used < 4:
                used += 1
            else:
                new_factors.append(f)
        new_factors.append(norm_pow(rep, used))
        norm_sub = norm_mul(new_factors)
    elif move == "COLLECT":
        target_mon = _site_params("COLLECT", site)[p]
        c_sum = 0
        new_terms = []
        for t in site.terms:
            c, mon = split_term(t)
            if mon == target_mon:
                c_sum += c
            else:
                new_terms.append(t)
        if c_sum != 0:
            new_terms.append(norm_mul((_const(c_sum),) + target_mon))
        norm_sub = norm_add(new_terms) if new_terms else _C0
    elif move == "SPLIT_COEFF":
        c = site.factors[0].n
        rest = site.factors[1:]
        val = _site_params("SPLIT_COEFF", site)[p]
        c1 = (1 if c > 0 else -1) * val
        c2 = c - c1
        norm_sub = norm_add((norm_mul((_const(c1),) + rest), norm_mul((_const(c2),) + rest)))
    elif move == "ADD_CANCEL":
        u = _site_params("ADD_CANCEL", site)[p]
        norm_sub = norm_add(site.terms + (u, norm_mul((_CM1, u))))
    elif move == "DIFF_SQUARES":
        pr, mr, pi, mi = _site_params("DIFF_SQUARES", site)[p]
        a, b = pr, mr
        diff = norm_add((a, norm_mul((_CM1, b))))
        summ = norm_add((a, b))
        factored = norm_mul((diff, summ))
        new_terms = [t for j, t in enumerate(site.terms) if j != pi and j != mi]
        new_terms.append(factored)
        norm_sub = norm_add(new_terms) if len(new_terms) > 1 else new_terms[0]
    elif move == "SUM_CUBES":
        ra, rb, ia, ib = _site_params("SUM_CUBES", site)[p]
        a, b = ra, rb
        sum_ab = norm_add((a, b))
        quad = norm_add((norm_mul((a, a)),
                         norm_mul((_CM1, norm_mul((a, b)))),
                         norm_mul((b, b))))
        factored = norm_mul((sum_ab, quad))
        new_terms = [t for j, t in enumerate(site.terms) if j != ia and j != ib]
        new_terms.append(factored)
        norm_sub = norm_add(new_terms) if len(new_terms) > 1 else new_terms[0]
    elif move == "DIFF_CUBES":
        pr, mr, pi, mi = _site_params("DIFF_CUBES", site)[p]
        a, b = pr, mr
        diff = norm_add((a, norm_mul((_CM1, b))))
        quad = norm_add((norm_mul((a, a)), norm_mul((a, b)), norm_mul((b, b))))
        factored = norm_mul((diff, quad))
        new_terms = [t for j, t in enumerate(site.terms) if j != pi and j != mi]
        new_terms.append(factored)
        norm_sub = norm_add(new_terms) if len(new_terms) > 1 else new_terms[0]
    elif move == "FACTOR_QUADRATIC":
        x, r, s = _site_params("FACTOR_QUADRATIC", site)[p]
        norm_sub = norm_mul((norm_add((x, _const(r))), norm_add((x, _const(s)))))
    elif move == "POW_PRODUCT":
        norm_sub = norm_mul([norm_pow(f, site.exp) for f in site.base.factors])
    elif move == "POW_POW":
        inner = site.base
        norm_sub = norm_pow(inner.base, inner.exp * site.exp)
    elif move == "EXPAND_SQUARE":
        a, b = site.base.terms
        norm_sub = norm_add((norm_pow(_abs_term(a), 2), norm_mul((_const(2), a, b)),
                             norm_pow(_abs_term(b), 2)))
    elif move == "FACTOR_SQUARE":
        a, b, sign, _ia, _im, _ib = _site_params("FACTOR_SQUARE", site)[p]
        inner = norm_add((a, b)) if sign > 0 else norm_add((a, norm_mul((_CM1, b))))
        norm_sub = norm_pow(inner, 2)
    elif move == "EXPAND_PRODUCT":
        adds = [f for f in site.factors if f._rank == 2]
        other = [f for f in site.factors if f._rank != 2]
        t_other = tuple(other)
        terms = [norm_mul(t_other + combo) for combo in itertools.product(*[a.terms for a in adds])]
        norm_sub = norm_add(terms)
    elif move == "EXPAND_SQUARE_PROD":
        target_idx = _site_params("EXPAND_SQUARE_PROD", site)[p]
        target = site.factors[target_idx]
        a, b = target.base.terms
        tri = (norm_pow(_abs_term(a), 2), norm_mul((_const(2), a, b)),
               norm_pow(_abs_term(b), 2))
        other = tuple(f for j, f in enumerate(site.factors) if j != target_idx)
        norm_sub = norm_add([norm_mul(other + (t,)) for t in tri])
    elif move == "DERIV_EXPAND":
        norm_sub = differentiate(site.expr, site.var)
    elif move == "DERIV_MERGE":
        var, i, j = _site_params("DERIV_MERGE", site)[p]
        _, c1, inner1 = _deriv_term_info(site.terms[i])
        _, c2, inner2 = _deriv_term_info(site.terms[j])
        s1 = norm_mul((_const(c1), inner1)) if c1 != 1 else inner1
        s2 = norm_mul((_const(c2), inner2)) if c2 != 1 else inner2
        merged = norm_deriv(var, norm_add((s1, s2)))
        new_terms = [t for k, t in enumerate(site.terms) if k != i and k != j]
        new_terms.append(merged)
        norm_sub = norm_add(new_terms) if len(new_terms) > 1 else new_terms[0]
    elif move == "DERIV_LIFT":
        var, exp, sign = _deriv_lift_info(site)
        inner = norm_pow(_var(var), exp + 1)
        if sign < 0:
            inner = norm_mul((_CM1, inner))
        norm_sub = norm_deriv(var, inner)
    elif move == "INLINE_LET":
        norm_sub = normalize(substitute(site.body, site.var, site.val))
    elif move == "EXTRACT_CSE":
        s = _site_params("EXTRACT_CSE", site)[p]
        name = _fresh_let_name(root)
        body = _replace_subtree(site, s, _var(name))
        norm_sub = Let(name, s, body)
    elif move == "BRANCH_HOIST":
        kind, common = _site_params("BRANCH_HOIST", site)[p]
        t, e = site.then_br, site.else_br
        if kind == "add":
            t_rest = _remove_one(t.terms, common)
            e_rest = _remove_one(e.terms, common)
            t_new = norm_add(t_rest) if len(t_rest) > 1 else t_rest[0]
            e_new = norm_add(e_rest) if len(e_rest) > 1 else e_rest[0]
            norm_sub = norm_add((common, IfPos(site.cond, t_new, e_new)))
        else:
            t_rest = _remove_one(t.factors, common)
            e_rest = _remove_one(e.factors, common)
            t_new = norm_mul(t_rest) if len(t_rest) > 1 else t_rest[0]
            e_new = norm_mul(e_rest) if len(e_rest) > 1 else e_rest[0]
            norm_sub = norm_mul((common, IfPos(site.cond, t_new, e_new)))
    elif move == "BRANCH_FOLD":
        norm_sub = normalize(site.then_br)
    elif move == "EXP_MERGE":
        # exp(a)*exp(b) -> exp(a+b). Merges the first two exp factors
        # (p == 0, the only param). Same rewrite as moves.apply_step.
        exps = [f for f in site.factors
                if isinstance(f, Call) and f.name == "exp"]
        a, b = exps[0].args[0], exps[1].args[0]
        merged = Call("exp", (norm_add((a, b)),))
        rest = []
        skipped = 0
        for f in site.factors:
            if isinstance(f, Call) and f.name == "exp" and skipped < 2:
                skipped += 1
            else:
                rest.append(f)
        new_factors = rest + [merged]
        norm_sub = norm_mul(new_factors) if len(new_factors) > 1 else new_factors[0]
    elif move == "EXP_SPLIT":
        # exp(a+b) -> exp(a)*exp(b). Same rewrite as moves.apply_step.
        norm_sub = norm_mul([Call("exp", (t,)) for t in site.args[0].terms])
    elif move == "EXP_POW":
        # (exp(a))^n -> exp(n*a). Same rewrite as moves.apply_step.
        norm_sub = Call("exp", (norm_mul((_const(site.exp), site.base.args[0])),))
    else:
        raise ValueError(f"unknown move {move}")
    return replace_and_normalize(root, path, norm_sub)


def apply_sequence_fast(expr, seq, rng, policy="random", illegal="stop",
                        bank=None, max_nodes=None, track_idx=False,
                        hard_stop=False, render_states=True):
    """Drop-in for moves.apply_sequence returning the SAME trace dict."""
    from expr import MAX_DEPTH, MAX_NODES
    states = [expr]
    steps = []
    stopped = False
    stopped_at = None
    skipped = []
    cur = expr
    visited = {expr} if policy != "random" else None
    for idx, item in enumerate(seq):
        if stopped:
            break
        for single in expand_sequence([item]):
            req = MOVE_REQ_MASK.get(single, 0)
            if req and not (cur._mask & req):
                if illegal == "skip":
                    skipped.append((item, single))
                    continue
                stopped = True
                stopped_at = (item, single)
                break
            actions = _actions_tuple(cur, single)
            if not actions:
                if illegal == "skip":
                    skipped.append((item, single))
                    continue
                stopped = True
                stopped_at = (item, single)
                break
            if policy == "random":
                action = actions[rng._randbelow(len(actions))]
                try:
                    new = apply_unchecked(cur, *action)
                except Exception:
                    stopped = True
                    stopped_at = (item, single, "exception")
                    break
            else:  # novel
                cands = []
                for a in actions:
                    try:
                        n = apply_unchecked(cur, *a)
                    except Exception:
                        continue
                    if max_nodes is not None and n._nc > max_nodes:
                        continue
                    tier = 0 if n in visited else (1 if (bank is not None and n in bank) else 2)
                    cands.append((tier, a, n))
                if not cands:
                    if illegal == "skip":
                        skipped.append((item, single))
                        continue
                    stopped = True
                    stopped_at = (item, single)
                    break
                best = max(c[0] for c in cands)
                pool = [c for c in cands if c[0] == best]
                _, action, new = rng.choice(pool)
                visited.add(new)
            step = {"item": item, "move": single, "k": action[1],
                    "p": action[2], "changed": new != cur}
            if track_idx:
                step["idx"] = idx
            steps.append(step)
            cur = new
            states.append(cur)
            if hard_stop and (cur._nc > MAX_NODES or cur._dp > MAX_DEPTH):
                stopped = True
                stopped_at = (item, single, "oversize")
                break
    result = {
        "states": states,
        "rendered": [render(s) for s in states] if render_states else None,
        "steps": steps,
        "stopped": stopped,
        "stopped_at": stopped_at,
    }
    if illegal == "skip":
        result["skipped"] = skipped
    return result
