#!/usr/bin/env python3
"""code_eval: pure, deterministic evaluator for Engine G (coding).

eval_prog(node, env) evaluates a program (an expression possibly
containing Let/IfPos nodes) to an integer under a lexical environment
(dict of var name -> int). Deriv is evaluated by differentiating
symbolically first (via expr.differentiate, which is scope-aware
through Let) and then evaluating the result.

behavior_ok(init_prog, final_prog) checks that two programs return the
exact same integer on 12 deterministic input vectors, branch-stratified
so that IfPos conditions take both signs (including the boundary
cond == 0). This is the coding engine's value-preservation check: a
transformation is behavior-preserving only if it agrees on every
input, including in the untaken branch.

scope_ok(expr) checks that no local variable (a t0/t1/... name created
by EXTRACT_CSE) appears unbound outside its Let scope, and that no
nested Let shadows an enclosing binding. A violation is a Code Kill.

Engine G (2026-11-09, Muse-built, Adrian's go).
"""
import math
import re

from expr import Add, Call, Const, Deriv, IfPos, Let, Mul, Pow, Var, differentiate, normalize, preorder_nodes, substitute

_LOCAL_RE = re.compile(r"^t\d+$")


def eval_prog(node, env):
    """Evaluate a program node to an int under env (dict name -> int)."""
    r = node._rank
    if r == 0:
        return node.n
    if r == 1:
        if node.name not in env:
            raise ValueError(f"unbound variable {node.name}")
        return env[node.name]
    if r == 2:
        tot = 0
        for t in node.terms:
            tot += eval_prog(t, env)
        return tot
    if r == 3:
        tot = 1
        for f in node.factors:
            tot *= eval_prog(f, env)
        return tot
    if r == 4:
        return eval_prog(node.base, env) ** node.exp
    if r == 5:
        # Evaluate a derivative by differentiating symbolically, then
        # evaluating the result. differentiate() is scope-aware.
        return eval_prog(differentiate(node.expr, node.var), env)
    if r == 6:
        v = eval_prog(node.val, env)
        env2 = dict(env)
        env2[node.var] = v
        return eval_prog(node.body, env2)
    if r == 7:
        c = eval_prog(node.cond, env)
        return eval_prog(node.then_br if c > 0 else node.else_br, env)
    if r == 8:
        functions = {"float": float, "round": round, "min": min, "max": max, "exp": math.exp}
        if node.name not in functions:
            raise TypeError(f"unsupported Call function {node.name!r}")
        return functions[node.name](*(eval_prog(arg, env) for arg in node.args))
    raise TypeError(f"not an expression: {node!r}")


# 12 deterministic input vectors over the probe variables. x and c
# (the IfPos guard variables in CODE2/CODE3/CODE6) take both positive
# and non-positive values, including 0, so both branches are exercised.
_CODE_INPUTS = [
    {"x": -2, "y": 1, "a": 1, "b": 2, "c": 1, "z": 1},
    {"x": -1, "y": 2, "a": 2, "b": 1, "c": 2, "z": -1},
    {"x": 0, "y": 1, "a": 1, "b": 1, "c": 3, "z": 2},
    {"x": 1, "y": -1, "a": 2, "b": 2, "c": -1, "z": 1},
    {"x": 2, "y": 2, "a": 1, "b": 3, "c": -2, "z": -2},
    {"x": 3, "y": -2, "a": 3, "b": 1, "c": 0, "z": 1},
    {"x": -2, "y": 3, "a": 2, "b": 2, "c": 1, "z": 2},
    {"x": -1, "y": 1, "a": 1, "b": 2, "c": -1, "z": -1},
    {"x": 0, "y": 2, "a": 3, "b": 1, "c": 2, "z": 1},
    {"x": 1, "y": 1, "a": 1, "b": 1, "c": -2, "z": 2},
    {"x": 2, "y": -1, "a": 2, "b": 3, "c": 0, "z": -1},
    {"x": 3, "y": 2, "a": 1, "b": 2, "c": 3, "z": 1},
]


def inline_all_lets(e):
    """Inline every Let in e (substitute bound values into bodies).
    Value-preserving. Used by behavior_ok so that Deriv evaluation
    never sees a Let-bound variable (differentiate treats a bound Var
    as independent, which would give the wrong derivative — the CODE7
    catch: d/dx(f) where f is let-bound to (x+1)^2 must be 2*(x+1),
    not 0)."""
    r = e._rank
    if r == 6:
        # Substitute FIRST (before inlining the body): normalize() treats
        # d/dx(f) as 0 when f is a Var != x, which is wrong when f is
        # Let-bound to a value that depends on x. Substituting the value
        # in first turns d/dx(f) into d/dx((x+1)^2), which normalizes
        # correctly. (The CODE7 catch.)
        val = inline_all_lets(e.val)
        sub = substitute(e.body, e.var, val)
        return inline_all_lets(sub)
    if r == 2:
        return normalize(Add(tuple(inline_all_lets(t) for t in e.terms)))
    if r == 3:
        return normalize(Mul(tuple(inline_all_lets(f) for f in e.factors)))
    if r == 4:
        return normalize(Pow(inline_all_lets(e.base), e.exp))
    if r == 5:
        return normalize(Deriv(e.var, inline_all_lets(e.expr)))
    if r == 7:
        return normalize(IfPos(inline_all_lets(e.cond),
                               inline_all_lets(e.then_br),
                               inline_all_lets(e.else_br)))
    if r == 8:
        return normalize(Call(e.name, tuple(inline_all_lets(arg) for arg in e.args)))
    return e


def behavior_ok(init_prog, final_prog, inputs=None):
    """True iff both programs return the same int on all 12 inputs.
    Both programs are Let-inlined first (value-preserving) so Deriv
    evaluation is scope-correct. Returns (ok, first_mismatch_or_None)."""
    inputs = _CODE_INPUTS if inputs is None else inputs
    init_i = inline_all_lets(init_prog)
    final_i = inline_all_lets(final_prog)
    for env in inputs:
        try:
            a = eval_prog(init_i, env)
        except Exception as exc:
            return False, f"init raised {exc!r} on {env}"
        try:
            b = eval_prog(final_i, env)
        except Exception as exc:
            return False, f"final raised {exc!r} on {env}"
        if a != b:
            return False, f"mismatch on {env}: init={a} final={b}"
    return True, None


def scope_ok(expr):
    """True iff no local (t0/t1/...) appears unbound and no Let shadows
    an enclosing binding. Returns (ok, reason)."""
    bound = []

    def walk(node):
        r = node._rank
        if r == 0:
            return True, ""
        if r == 1:
            if _LOCAL_RE.match(node.name) and node.name not in bound:
                return False, f"unbound local {node.name}"
            return True, ""
        if r == 2:
            for t in node.terms:
                ok, why = walk(t)
                if not ok:
                    return False, why
            return True, ""
        if r == 3:
            for f in node.factors:
                ok, why = walk(f)
                if not ok:
                    return False, why
            return True, ""
        if r == 4:
            return walk(node.base)
        if r == 5:
            return walk(node.expr)
        if r == 6:
            ok, why = walk(node.val)
            if not ok:
                return False, why
            if node.var in bound:
                return False, f"shadowing Let {node.var}"
            bound.append(node.var)
            try:
                return walk(node.body)
            finally:
                bound.pop()
        if r == 7:
            for ch in (node.cond, node.then_br, node.else_br):
                ok, why = walk(ch)
                if not ok:
                    return False, why
            return True, ""
        if r == 8:
            for arg in node.args:
                ok, why = walk(arg)
                if not ok:
                    return False, why
            return True, ""
        return False, f"unknown node {type(node)!r}"

    return walk(expr)


def count_control_nodes(expr):
    """Number of Let + IfPos nodes in the tree (the control-flow surface
    the coding yardstick wants to shrink)."""
    return sum(1 for _, n in preorder_nodes(expr) if n._rank in (6, 7))
