#!/usr/bin/env python3
"""code_simplify_eval: the Coding D correctness gate (Stage 3).

Wraps code_eval.py — it does NOT create a competing evaluator.
behavior_ok (12 branch-stratified input vectors) and scope_ok are
the shipped checks; this module adds extra input vectors (branch
coverage), held-out inputs, and exhaustive differential testing over
a small bounded domain.

Exhaustive testing over a bounded domain is strong evidence, not a
proof of equivalence over every input. Say so in any report; do not
overclaim.
"""
import itertools
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from code_eval import behavior_ok, eval_prog, inline_all_lets, scope_ok

# The variables the 12 standard input vectors cover. Extra and
# exhaustive inputs are built over the same set so every program the
# generator produces is exercised on all of them.
VARS = ("x", "y", "a", "b", "c", "z")


def branch_coverage_inputs(program=None):
    """Additional deterministic input vectors that exercise negative,
    zero, and positive values of each variable in turn (so IfPos
    conditions take both signs, including the boundary cond == 0),
    plus a few mixed-sign vectors for nested conditions. These extend
    the 12 standard vectors; duplicates with them are harmless (they
    are just re-checked). `program` is accepted for future use (e.g.
    condition-aware selection) and ignored in V1."""
    out = []
    base = {v: 1 for v in VARS}
    for var in VARS:
        for val in (-2, 0, 2):
            env = dict(base)
            env[var] = val
            out.append(env)
    out.append({v: -1 for v in VARS})
    out.append({v: 2 for v in VARS})
    out.append({"x": -2, "y": 2, "a": -1, "b": 2, "c": -2, "z": 1})
    out.append({"x": 0, "y": 0, "a": 0, "b": 0, "c": 0, "z": 0})
    return out


def verify_equivalence(orig, cand, extra_inputs=None, held_out=None):
    """(ok, reason). True iff orig and cand agree on the 12 standard
    inputs, plus `extra_inputs` (branch-coverage vectors), plus
    `held_out` (reserved unseen inputs). All three sets must agree;
    the first failure is reported."""
    ok, why = behavior_ok(orig, cand)
    if not ok:
        return False, f"standard inputs: {why}"
    if extra_inputs:
        ok, why = behavior_ok(orig, cand, inputs=list(extra_inputs))
        if not ok:
            return False, f"extra inputs: {why}"
    if held_out:
        ok, why = behavior_ok(orig, cand, inputs=list(held_out))
        if not ok:
            return False, f"held-out inputs: {why}"
    return True, None


def verify_scope(cand):
    """(ok, reason) from the shipped scope_ok: no unbound local
    (t0/t1/...) and no Let shadowing an enclosing binding."""
    return scope_ok(cand)


def verify_candidate(orig, cand, extra_inputs=None, held_out=None):
    """Full gate for one candidate: behavior (standard + extra +
    held-out) AND scope. Returns (ok, reason)."""
    ok, why = verify_equivalence(orig, cand, extra_inputs, held_out)
    if not ok:
        return False, why
    ok, why = verify_scope(cand)
    if not ok:
        return False, f"scope: {why}"
    return True, None


def exhaustive_check(orig, cand, values=(-1, 0, 1, 2), variables=VARS):
    """Exhaustive differential testing over the Cartesian product of
    `values` for each variable in `variables`. Returns (ok, reason).
    An input where both programs raise is treated as agreeing (both
    error); an input where exactly one raises is a mismatch. This is
    strong evidence over a bounded domain, not a proof over all
    inputs."""
    orig_i = inline_all_lets(orig)
    cand_i = inline_all_lets(cand)
    for combo in itertools.product(values, repeat=len(variables)):
        env = dict(zip(variables, combo))
        try:
            a = eval_prog(orig_i, env)
            a_raised = None
        except Exception as exc:
            a, a_raised = None, exc
        try:
            b = eval_prog(cand_i, env)
            b_raised = None
        except Exception as exc:
            b, b_raised = None, exc
        if (a_raised is None) != (b_raised is None):
            return False, (f"raise-mismatch on {env}: "
                           f"orig raised {a_raised!r}, cand raised {b_raised!r}")
        if a_raised is None and a != b:
            return False, f"mismatch on {env}: orig={a} cand={b}"
    return True, None
