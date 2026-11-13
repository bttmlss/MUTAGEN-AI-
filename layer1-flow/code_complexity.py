#!/usr/bin/env python3
"""code_complexity: the ONLY place Coding D measures program complexity.

V1 (2026-11-10, Adrian's revised spec): four metrics, computed by one
deterministic recursive traversal of the AST. No weights, no combined
score — the four measurements overlap (every Let and IfPos is also an
AST node), so they are kept separate and compared by Pareto dominance.

    C(P) = (N, L, B, D)

  N  total number of AST nodes          (expr.node_count)
  L  number of Let nodes                (rank 6)
  B  number of IfPos nodes              (rank 7)
  D  maximum root-to-leaf AST depth     (expr.depth)

Lower is better on every metric. A candidate dominates another when
it is no worse on every metric and strictly better on at least one.

Deliberately NOT measured in V1: duplicated computation (R) and
estimated evaluation work (E). They have no independent definitions
yet; they wait for definitions and tests of their own.
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from expr import depth, node_count, preorder_nodes

# Metric indices, for readability at call sites.
I_N, I_L, I_B, I_D = 0, 1, 2, 3
METRIC_NAMES = ("N", "L", "B", "D")


def complexity_vector(tree):
    """(N, L, B, D) for one program tree. Deterministic.

    N and D come from the node's own precomputed _nc / _dp fields
    (correct whether or not the tree is normalized); L and B are
    counted in one preorder pass.
    """
    n = node_count(tree)
    d = depth(tree)
    lets = branches = 0
    for _, node in preorder_nodes(tree):
        r = node._rank
        if r == 6:
            lets += 1
        elif r == 7:
            branches += 1
    return (n, lets, branches, d)


def dominates(a, b):
    """True iff vector a Pareto-dominates vector b: a is no worse than
    b on every metric and strictly better on at least one. Lower is
    better. Equal vectors dominate neither (ties are not dominance)."""
    if len(a) != len(b):
        raise ValueError(f"cannot compare vectors of different length: {a} vs {b}")
    better = False
    for x, y in zip(a, b):
        if x > y:
            return False
        if x < y:
            better = True
    return better


def pareto_frontier(vectors):
    """The subset of `vectors` not dominated by any other vector in
    the set. Duplicates (equal vectors) are collapsed to one entry,
    in first-seen order. Returns a list of vectors."""
    out = []
    seen = set()
    for v in vectors:
        if v in seen:
            continue
        seen.add(v)
        if any(dominates(u, v) for u in vectors if u != v):
            continue
        out.append(v)
    return out


def vector_reduction(before, after):
    """Per-metric change from `before` to `after` (negative = smaller
    = better). Returns a dict keyed by metric name."""
    return {name: after[i] - before[i]
            for i, name in enumerate(METRIC_NAMES)}


def format_vector(v):
    return f"(N={v[0]}, L={v[1]}, B={v[2]}, D={v[3]})"
