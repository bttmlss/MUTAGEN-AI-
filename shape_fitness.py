#!/usr/bin/env python3
"""Shape fitness, ported from the Algebraic Morphogenesis game
(game-review-v3/src/engine/algebraEngine.ts, v3 formula).
"""
from functools import lru_cache
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from expr import (Add, Const, Mul, Pow, Var, MASK_ADD, MASK_EXP_POW,
                  _nodes_with_mask, depth, node_count, split_term)
from moves import MACROS, expand_sequence


def _js_round(x):
    """JS Math.round for non-negative x (round half up)."""
    return int(math.floor(x + 0.5))


@lru_cache(maxsize=1 << 16)
def extract_term_descriptors(root):
    """Top-level additive terms of an expr tree, with the shape features
    the game reads off each term. Mirrors the game's extractTermDescriptors."""
    raw_terms = root.terms if root._rank == 2 else (root,)
    out = []
    for t in raw_terms:
        coeff, mon = split_term(t)
        sign = -1 if coeff < 0 else 1
        if coeff >= 0:
            pos = t
        else:
            a = abs(coeff)
            if len(mon) == 0:
                pos = Const(a)
            elif a == 1:
                pos = mon[0] if len(mon) == 1 else Mul(tuple(mon))
            else:
                pos = Mul((Const(a),) + tuple(mon))
        term_depth = max(1, pos._dp)
        factor_count = max(1, len(pos.factors)) if pos._rank == 3 else 1
        power_order = 1
        if pos._mask & MASK_EXP_POW:
            for _p, n in _nodes_with_mask(pos, MASK_EXP_POW):
                if n.exp > power_order:
                    power_order = n.exp
        # Any Add node below the term root (a bracketed sum inside it).
        is_factored_group = bool(pos._child_mask & MASK_ADD)
        add_factor_count = (
            sum(1 for f in pos.factors if f._rank == 2)
            if pos._rank == 3 else 0
        )
        is_symmetric_pair = (
            power_order == 2
            or power_order == 4
            or add_factor_count >= 2
            or (pos._rank == 4 and pos.exp % 2 == 0)
        )
        out.append({
            "sign": sign,
            "depth": term_depth,
            "factor_count": factor_count,
            "power_order": power_order,
            "is_factored_group": is_factored_group,
            "is_symmetric_pair": is_symmetric_pair,
            "node_count": t._nc,
        })
    return out


def compute_shape_metrics(expr, terms, initial_node_count, preset="BALANCED"):
    """Shape fitness of one equation, given its term descriptors."""
    nc = expr._nc
    term_count = len(terms)
    max_depth = expr._dp
    factored = sum(1 for t in terms if t["is_factored_group"])
    symmetric = sum(1 for t in terms if t["is_symmetric_pair"])
    total_factors = sum(t["factor_count"] for t in terms)
    if expr._child_mask & MASK_ADD:
        adds = _nodes_with_mask(expr, MASK_ADD)
        internal_add = (len(adds) - 1) if expr._rank == 2 else len(adds)
    else:
        internal_add = 0

    excess_nodes = max(0, nc - (initial_node_count + 5))
    node_saved = max(0, initial_node_count - nc)
    unfactored = max(0, term_count - factored)
    raw_compact = (78 - unfactored * 8.5 + factored * 6.5
                   + node_saved * 3.5 - excess_nodes * 2.5)
    compactness = _js_round(max(10, min(99, raw_compact)))

    sym_ratio = symmetric / max(1, term_count)
    factored_ratio = factored / max(1, term_count)
    neg_terms = sum(1 for t in terms if t["sign"] == -1)
    raw_symmetry = (34 + sym_ratio * 24 + factored_ratio * 24
                    + factored * 7 + internal_add * 5.5 - neg_terms * 7.5)
    symmetry = _js_round(max(12, min(99, raw_symmetry)))

    avg_depth = sum(t["depth"] for t in terms) / max(1, term_count)
    raw_layering = (18 + max_depth * 8.5 + avg_depth * 6.5
                    + internal_add * 7.5 + factored * 7.5)
    layering = _js_round(max(12, min(99, raw_layering)))

    raw_sprawl = (18 + term_count * 11 + total_factors * 4.2
                  + min(40, max(-15, (nc - initial_node_count) * 2.0)))
    sprawl = _js_round(max(12, min(99, raw_sprawl)))

    if preset == "BALANCED":
        total = _js_round(compactness * 0.38 + symmetry * 0.37 + layering * 0.25)
    elif preset == "COMPACT":
        total = _js_round(compactness * 0.65 + symmetry * 0.25 + layering * 0.10)
    elif preset == "DEEP_ARMOR":
        total = _js_round(layering * 0.60 + symmetry * 0.25 + compactness * 0.15)
    elif preset == "MULTI_LIMB":
        total = _js_round(sprawl * 0.65 + symmetry * 0.20 + layering * 0.15)
    else:
        total = _js_round(compactness * 0.38 + symmetry * 0.37 + layering * 0.25)

    return {
        "node_count": nc,
        "initial_node_count": initial_node_count,
        "term_count": term_count,
        "max_depth": max_depth,
        "factored_organ_count": factored,
        "symmetric_organ_count": symmetric,
        "compactness": compactness,
        "symmetry": symmetry,
        "layering": layering,
        "sprawl": sprawl,
        "total_fitness": max(10, min(99, total)),
    }


@lru_cache(maxsize=1 << 16)
def shape_fitness_of_result(final_expr, initial_node_count, preset="BALANCED"):
    """Shape fitness of one resulting equation (after a sequence ran)."""
    terms = extract_term_descriptors(final_expr)
    return compute_shape_metrics(final_expr, terms, initial_node_count, preset)


_MEAN_SHAPE_CACHE = {}


def mean_shape_fitness(seq, probes, preset="BALANCED"):
    """Mean (and min) BALANCED shape-fitness of the equations a sequence
    produces on the 7 gate probes."""
    from fastmoves import apply_sequence_fast
    from run_design_b import PROBE_TEST_SEEDS
    from run_macro_bank import PROBE_ORDER
    ex_seq = tuple(expand_sequence(list(seq)))
    key = (ex_seq, tuple((p, probes[p].equation) for p in PROBE_ORDER), preset)
    cached = _MEAN_SHAPE_CACHE.get(key)
    if cached is not None:
        return cached[0], cached[1], dict(cached[2])
    per = {}
    for p in PROBE_ORDER:
        probe = probes[p]
        tr = apply_sequence_fast(probe.equation, list(ex_seq),
                                 random.Random(PROBE_TEST_SEEDS[p]),
                                 track_idx=False, hard_stop=True,
                                 render_states=False)
        final = tr["states"][-1]
        m = shape_fitness_of_result(final, probe.equation and _initial_nodes(probe),
                                    preset)
        per[p] = m["total_fitness"]
    vals = list(per.values())
    res = (sum(vals) / len(vals), min(vals), per)
    if len(_MEAN_SHAPE_CACHE) > 100000:
        _MEAN_SHAPE_CACHE.clear()
    _MEAN_SHAPE_CACHE[key] = res
    return res[0], res[1], dict(per)


def _initial_nodes(probe):
    return probe.equation._nc
