#!/usr/bin/env python3
"""Engine E-core — expression core engine v1 (self-doctoring, generation chaining).

The expression core is expr.py: the language (nodes, normalization,
caching). Of its functions, only norm_deriv is a NEW translatable patient
(norm_pow is already a PoC patient and is re-run here as the baseline).
Everything else in expr.py is tree-walking, dispatch, or recursion
(_normalize_cached, norm_add, norm_mul, replace_at_path, sort_key, ...),
outside the translatable subset, so it has no patients yet. Subset
extension is the blocker for those.

norm_deriv mirrors norm_pow: it branches on the inner expression's rank
(0 -> _C0; 1 -> _C1 if the name matches var else _C0; else Deriv), so it
uses the same dependency-preserving carrier pattern (rank guards, a
name-match guard, and an op_deriv carrier for the Deriv constructor).
Its back-translation lives here (not in run_self_doctor_poc.py), so the
verified PoC file is untouched.

Yardstick (2026-11-09, Adrian's correction): "make it run and not break",
not shrink. A generation is adopted iff behavior and scope hold and the
trace is forward+alive (pass). Best is the verified champion with the
highest bounty. New-layer bounty scale is 0, 0.5, 1 (2x the halved
assess_trace bounty).

Usage:
    python3 run_engine_expr_core.py            # both patients, 3 gens
    python3 run_engine_expr_core.py norm_deriv 2
    python3 run_engine_expr_core.py --check    # roundtrip the initial equations only
"""
import sys
import textwrap

import run_self_doctor_poc as poc
from run_self_doctor_poc import (
    Patient, _add, _compile_and_check, _mul, _neg, _rank_guard_base,
    _rank_is_const, _roundtrip_ok, _run_patient, _patient_source,
    _is_rank_guard,
)
from expr import (
    Add, Const, Deriv, IfPos, Let, Mul, Pow, Var, depth, node_count,
    normalize,
)

MAX_GENERATIONS = 3
LAYER_BOUNTY_SCALE = 2  # new-layer bounty is 0, 0.5, 1


# --------------------------------------------------------------------------
# norm_deriv patient
# --------------------------------------------------------------------------

def _normalized_inner():
    return IfPos(Var("norm_flag"), Var("inner"), Var("norm_inner"))


def _norm_deriv_unfactored():
    inner_for_rank0 = _normalized_inner()
    inner_for_rank1 = _normalized_inner()
    inner_for_name = _normalized_inner()
    inner_for_deriv = _normalized_inner()
    rank1_result = IfPos(Var("name_match"), Const(1), Const(0))
    deriv_result = _mul(Var("op_deriv"), inner_for_deriv)
    nonconst = IfPos(Var("rank_is_one"), rank1_result, deriv_result)
    return IfPos(_rank_is_const(inner_for_rank0), Const(0), nonconst)


def _norm_deriv_cases():
    from expr import Add as EAdd, Const as EConst, Deriv as EDeriv
    from expr import IfPos as EIfPos, Let as ELet, Mul as EMul
    from expr import Pow as EPow, Var as EVar

    inners = [
        EConst(-2), EConst(0), EConst(5),
        EVar("x"), EVar("y"),
        EAdd((EConst(1), EConst(2), EVar("x"))),
        EAdd((EConst(2), EConst(-2))),
        EMul((EConst(0), EVar("x"))),
        EPow(EVar("x"), 2),
        EDeriv("x", EVar("x")),
        ELet("q", EConst(1), EVar("q")),
        EIfPos(EVar("x"), EConst(1), EConst(2)),
    ]
    cases = []
    for inner in inners:
        normalized = normalize(inner)
        for var in ("x", "y"):
            env = {
                "norm_flag": int(inner._norm),
                "inner": 1, "norm_inner": 1,
                "attr_rank": int(normalized._rank != 0),
                "rank_is_one": int(normalized._rank == 1),
                "name_match": int(normalized._rank == 1 and normalized.name == var),
                "op_deriv": 13,
            }
            cases.append((var, inner, env))
    return cases


def _norm_deriv_inputs():
    return [env for _, _, env in _norm_deriv_cases()]


# --------------------------------------------------------------------------
# Back-translation for norm_deriv (lives here; the PoC file is untouched)
# --------------------------------------------------------------------------

def _render_deriv_expr(node, bindings=None):
    bindings = {} if bindings is None else bindings
    if node._rank == 3:
        factors = list(node.factors)
        names = {f.name for f in factors if f._rank == 1}
        vars_by_name = {f.name: f for f in factors if f._rank == 1}
        if "attr_rank" in names and len(factors) == 2:
            other = next(f for f in factors if f is not vars_by_name["attr_rank"])
            return f"({_render_deriv_expr(other, bindings)}._rank)"
        if "op_deriv" in names:
            other = next(f for f in factors if f is not vars_by_name["op_deriv"])
            return f"_self_doctor_op_deriv(var, {_render_deriv_expr(other, bindings)})"
    if node._rank == 0:
        return str(node.n)
    if node._rank == 1:
        if node.name == "norm_flag":
            return "int(getattr(inner_expr, '_norm', False))"
        if node.name == "norm_inner":
            return "(inner_expr if inner_expr._norm else _normalize_cached(inner_expr))"
        if node.name == "inner":
            return "inner_expr"
        return bindings.get(node.name, node.name)
    if node._rank == 2:
        return "(" + " + ".join(_render_deriv_expr(t, bindings) for t in node.terms) + ")"
    if node._rank == 3:
        return "(" + " * ".join(_render_deriv_expr(f, bindings) for f in node.factors) + ")"
    if node._rank == 4:
        return f"({_render_deriv_expr(node.base, bindings)} ** {node.exp})"
    if node._rank == 5:
        var_src = "var" if node.var == "var" else repr(node.var)
        return f"Deriv({var_src}, {_render_deriv_expr(node.expr, bindings)})"
    if node._rank == 6:
        return (f"(lambda {node.var}: "
                f"{_render_deriv_expr(node.body, {**bindings, node.var: node.var})})"
                f"({_render_deriv_expr(node.val, bindings)})")
    if node._rank == 7:
        cond = node.cond
        if (cond._rank == 1 and cond.name == "norm_flag"
                and node.then_br._rank == 1 and node.then_br.name == "inner"):
            return "(inner_expr if inner_expr._norm else _normalize_cached(inner_expr))"
        if cond._rank == 1 and cond.name == "rank_is_one":
            condition = ("((inner_expr if inner_expr._norm else "
                         "_normalize_cached(inner_expr))._rank == 1)")
            return (f"({_render_branch(node.then_br, bindings)} if {condition} "
                    f"else {_render_branch(node.else_br, bindings)})")
        if cond._rank == 1 and cond.name == "name_match":
            condition = ("((inner_expr if inner_expr._norm else "
                         "_normalize_cached(inner_expr)).name == var)")
            return (f"({_render_branch(node.then_br, bindings)} if {condition} "
                    f"else {_render_branch(node.else_br, bindings)})")
        if _is_rank_guard(cond):
            condition = (f"({_render_deriv_expr(_rank_guard_base(cond), bindings)}"
                         f"._rank == 0)")
            return (f"({_render_branch(node.then_br, bindings)} if {condition} "
                    f"else {_render_branch(node.else_br, bindings)})")
        return (f"({_render_branch(node.then_br, bindings)} if "
                f"{_render_deriv_expr(cond, bindings)} > 0 else "
                f"{_render_branch(node.else_br, bindings)})")
    raise ValueError(f"cannot translate norm_deriv node {node!r}")


def _render_branch(node, bindings=None):
    """Render an IfPos branch. A Const branch is an Expr result, so it is
    wrapped in _const(); any other branch renders normally."""
    if node._rank == 0:
        return f"_const({node.n})"
    return _render_deriv_expr(node, bindings)


def _source_norm_deriv(result):
    body = _render_deriv_expr(result["expr"])
    source = f'''from expr import _const, _normalize_cached, Deriv

def _self_doctor_op_deriv(var, inner):
    result = Deriv(var, inner)
    object.__setattr__(result, "_norm", True)
    return result

def doctored_norm_deriv(var, inner_expr):
    norm_flag = int(getattr(inner_expr, "_norm", False))
    norm_inner = inner_expr if norm_flag else _normalize_cached(inner_expr)
    return {body}
'''
    return textwrap.dedent(source)


def _roundtrip_norm_deriv(patient, result):
    from expr import norm_deriv

    source = _source_norm_deriv(result)
    try:
        _compile_and_check(source, "doctored_norm_deriv")
        namespace = {}
        exec(compile(source, "<self-doctored>", "exec"), namespace)
        function = namespace["doctored_norm_deriv"]
        for var, inner, _env in _norm_deriv_cases():
            actual = function(var, inner)
            expected = norm_deriv(var, inner)
            if actual != expected or actual._norm is not True:
                return False
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------
# Generation chaining (dispatches source/roundtrip by patient)
# --------------------------------------------------------------------------

def _source_for(patient, result):
    if patient.translator == "norm_deriv":
        return _source_norm_deriv(result)
    return _patient_source(patient, result)


def _roundtrip_for(patient, result):
    if patient.translator == "norm_deriv":
        return _roundtrip_norm_deriv(patient, result)
    return _roundtrip_ok(patient, result)


def run_generations(original, max_generations=MAX_GENERATIONS):
    """Chain doctoring generations for one patient. Returns (best, history)."""
    current = original
    best = None
    history = []
    for gen in range(1, max_generations + 1):
        winner = _run_patient(current, roundtrip_fn=_roundtrip_for)
        init_nodes = node_count(current.initial)
        verified = (
            winner["behavior_ok"] == 1.0
            and winner["scope_ok"] == 1.0
            and winner["pass"] == 1.0
            and _roundtrip_for(original, winner)
        )
        shrank = winner["final_nodes"] < init_nodes
        layer_bounty = winner["bounty"] * LAYER_BOUNTY_SCALE
        history.append({
            "gen": gen, "init_nodes": init_nodes,
            "final_nodes": winner["final_nodes"],
            "doctor_score": winner["doctor_score"],
            "bounty": layer_bounty,
            "verified": bool(verified), "shrank": bool(shrank),
            "seed": winner["seed"], "seq": list(winner["seq"]),
        })
        if not verified:
            break
        if (best is None or layer_bounty > best["bounty"]
                or (layer_bounty == best["bounty"]
                    and winner["final_nodes"] < best["final_nodes"])):
            best = dict(winner)
            best["bounty"] = layer_bounty
        # Chain on while generations keep verifying (forward+alive); shrink
        # is no longer the stopping rule.
        current = Patient(
            name=original.name, initial=winner["expr"],
            inputs=original.inputs, seed_sequence=original.seed_sequence,
            translator=original.translator,
            parameters=original.parameters,
            output_scale=original.output_scale,
            preferred_sequence=(),
        )
    return best, history


def expr_core_patients():
    norm_pow_patient = next(p for p in poc.patients() if p.name == "norm_pow")
    return [
        Patient("norm_deriv", _norm_deriv_unfactored(), _norm_deriv_inputs(),
                ("EXTRACT_CSE", "FACTOR", "COLLECT"), "norm_deriv",
                ("var", "inner_expr"), 1,
                ("ADD_CANCEL", "COLLECT", "EXTRACT_CSE")),
        norm_pow_patient,
    ]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--check" in sys.argv:
        for patient in expr_core_patients():
            # Roundtrip the UNMUTATED initial equation: it must reproduce
            # the original function exactly before any doctoring runs.
            result = {"expr": patient.initial, "seq": ()}
            ok = _roundtrip_for(patient, result)
            print(f"{patient.name}: initial roundtrip {'OK' if ok else 'FAIL'}")
            if not ok:
                print(_source_for(patient, result))
        return
    wanted = args[0] if args else None
    max_gens = int(args[1]) if len(args) > 1 else MAX_GENERATIONS
    for patient in expr_core_patients():
        if wanted and patient.name != wanted:
            continue
        best, history = run_generations(patient, max_gens)
        print(f"\n=== {patient.name} (expression core engine, {len(history)} generation(s)) ===")
        for h in history:
            print(f"  gen {h['gen']}: {h['init_nodes']} -> {h['final_nodes']} nodes, "
                  f"doctor_score={h['doctor_score']:.3f}, bounty={h['bounty']}, "
                  f"verified={h['verified']}, shrank={h['shrank']}, seed={h['seed']}")
        if best is None:
            print("  no verified champion; nothing adopted")
            continue
        orig_nodes = node_count(patient.initial)
        print(f"  total: {orig_nodes} -> {best['final_nodes']} nodes "
              f"(doctor_score={best['doctor_score']:.3f}, bounty={best['bounty']}, "
              f"seed={best['seed']})")
        source = _source_for(patient, best)
        try:
            _compile_and_check(source, "doctored_" + patient.name)
            compile_status = "yes; zero unbound names"
        except Exception as exc:
            compile_status = f"NO: {exc}"
        print(f"  compile={compile_status}")


if __name__ == "__main__":
    main()
