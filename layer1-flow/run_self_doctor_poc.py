#!/usr/bin/env python3
"""Engine S self-doctoring proof of concept.

The shape patients are translated from small Python AST blocks. norm_pow uses
dependency-preserving arithmetic carriers because Expr.Pow requires a literal
integer exponent and cannot represent Python object construction directly.
"""
import ast
import inspect
import random
import symtable
import textwrap
from dataclasses import dataclass

from code_eval import behavior_ok, scope_ok
from detectors import assess_trace
from expr import Add, Call, Const, IfPos, Let, Mul, Pow, Var, depth, node_count, symbols_of
from fastmoves import apply_sequence_fast
from moves import VOCAB
from run_macro_bank import batch

SEEDS = (11, 22, 33)
ROUNDS = 6


def _add(*terms):
    flat = []
    for term in terms:
        flat.extend(term.terms if isinstance(term, Add) else (term,))
    return Add(tuple(flat)) if len(flat) > 1 else flat[0]


def _mul(*factors):
    flat = []
    for factor in factors:
        flat.extend(factor.factors if isinstance(factor, Mul) else (factor,))
    coefficient = 1
    non_constants = []
    for factor in flat:
        if factor._rank == 0:
            coefficient *= factor.n
        else:
            non_constants.append(factor)
    if coefficient == 0:
        return Const(0)
    if coefficient != 1 or not non_constants:
        non_constants.insert(0, Const(coefficient))
    flat = non_constants
    return Mul(tuple(flat)) if len(flat) > 1 else flat[0]


def _neg(expr):
    return _mul(Const(-1), expr)


class AstBridge:
    """Translate the supported arithmetic and pure scalar-call subset."""

    def __init__(self, constants=None):
        self.constants = {} if constants is None else constants

    def expression(self, node):
        if isinstance(node, ast.Name):
            if node.id in self.constants:
                value = self.constants[node.id]
                if isinstance(value, int) and not isinstance(value, bool):
                    return Const(value)
                raise ValueError(f"unsupported constant value: {node.id}")
            return Var(node.id)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return Const(node.value)
        if (isinstance(node, ast.Constant) and isinstance(node.value, float)
                and node.value.is_integer()):
            return Const(int(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return _neg(self.expression(node.operand))
        if isinstance(node, ast.BinOp):
            left, right = self.expression(node.left), self.expression(node.right)
            if isinstance(node.op, ast.Add):
                return _add(left, right)
            if isinstance(node.op, ast.Sub):
                return _add(left, _neg(right))
            if isinstance(node.op, ast.Mult):
                return _mul(left, right)
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
                return Pow(left, node.right.value)
        if isinstance(node, ast.IfExp):
            return IfPos(self.condition(node.test), self.expression(node.body),
                         self.expression(node.orelse))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            args = node.args
            if name in ("min", "max") and len(args) == 2:
                return Call(name, tuple(self.expression(arg) for arg in args))
            if name == "float" and len(args) == 1:
                return Call(name, (self.expression(args[0]),))
            if name == "round" and len(args) == 1:
                return Call(name, (self.expression(args[0]),))
            if (name == "int" and len(args) == 1
                    and isinstance(args[0], ast.Call)
                    and isinstance(args[0].func, ast.Name)
                    and args[0].func.id == "round"
                    and len(args[0].args) == 1 and not args[0].keywords):
                return self.expression(args[0])
        raise ValueError(f"unsupported patient AST: {ast.dump(node)}")

    def condition(self, node):
        if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1:
            left, right = node.left, node.comparators[0]
            if isinstance(left, ast.Name) and left.id == "preset" and isinstance(right, ast.Constant):
                return Var("preset_is_" + str(right.value).lower())
            if isinstance(node.ops[0], (ast.Gt, ast.GtE)):
                return _add(self.expression(left), _neg(self.expression(right)))
            if isinstance(node.ops[0], (ast.Lt, ast.LtE)):
                return _add(self.expression(right), _neg(self.expression(left)))
        return self.expression(node)

    def assignments(self, source, final_name):
        tree = ast.parse(textwrap.dedent(source))
        statements = tree.body
        if len(statements) == 1 and isinstance(statements[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
            statements = statements[0].body
        assignments = {}
        return_node = None
        for statement in statements:
            if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
                    and isinstance(statement.value.value, str)):
                continue
            if isinstance(statement, ast.Return):
                if return_node is not None or statement.value is None:
                    raise ValueError("patient function must have one value return")
                return_node = statement.value
                continue
            if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                raise ValueError("patient block must contain simple assignments and one return")
            target = statement.targets[0]
            if not isinstance(target, ast.Name):
                raise ValueError("patient assignment target must be a name")
            assignments[target.id] = self.expression(statement.value)
        if return_node is not None:
            result = self.expression(return_node)
        elif final_name in assignments:
            result = assignments[final_name]
        else:
            raise ValueError(f"missing patient result {final_name}")
        for name, value in reversed(tuple(assignments.items())):
            if name != final_name and name in symbols_of(result):
                result = Let(name, value, result)
        return result


def _shape_compact():
    source = """
    unfactored = term_count - factored
    raw_compact_scaled = 156 - 17 * unfactored + 13 * factored + 7 * node_saved - 5 * excess_nodes
    """
    return AstBridge().assignments(source, "raw_compact_scaled")


def _shape_symmetry():
    source = """
    sym_ratio_scaled = symmetric * (1000 if 1 - term_count > 0 else inv_term_count)
    factored_ratio_scaled = factored * (1000 if 1 - term_count > 0 else inv_term_count)
    raw_symmetry_scaled = 68000 + 48 * sym_ratio_scaled + 48 * factored_ratio_scaled + 14000 * factored + 11000 * internal_add - 15000 * neg_terms
    """
    return AstBridge().assignments(source, "raw_symmetry_scaled")


def _shape_preset():
    bridge = AstBridge()
    balanced = bridge.expression(ast.parse("38 * compactness + 37 * symmetry + 25 * layering", mode="eval").body)
    compact = bridge.expression(ast.parse("65 * compactness + 25 * symmetry + 10 * layering", mode="eval").body)
    deep = bridge.expression(ast.parse("15 * compactness + 25 * symmetry + 60 * layering", mode="eval").body)
    multi = bridge.expression(ast.parse("65 * sprawl + 20 * symmetry + 15 * layering", mode="eval").body)
    return IfPos(Var("preset_is_balanced"), balanced,
                 IfPos(Var("preset_is_compact"), compact,
                       IfPos(Var("preset_is_deep_armor"), deep,
                             IfPos(Var("preset_is_multi_limb"), multi, balanced))))


def _axis_grade():
    import scorer_rubric

    source = inspect.getsource(scorer_rubric.axis_grade)
    bridge = AstBridge({
        "MIN_AXIS_GRADE": scorer_rubric.MIN_AXIS_GRADE,
        "MAX_AXIS_GRADE": scorer_rubric.MAX_AXIS_GRADE,
    })
    return bridge.assignments(source, "axis_grade")


def _axis_grade_inputs():
    values = [-1.0, 0.0, 0.05, 0.1, 0.5, 0.9, 1.0, 1.2]
    values.extend((half - 1.0) / 9.0 for half in (1.5, 2.5, 3.5, 4.5, 5.5,
                                                     6.5, 7.5, 8.5, 9.5))
    return [{"val": value, "op_float": 1, "op_round": 1} for value in values]


def _normalized_base():
    return IfPos(Var("norm_flag"), Var("base"), Var("norm_base"))


def _rank_is_const(base):
    return _add(Const(1), _neg(_mul(Var("attr_rank"), base)))


def _exp_is_one():
    return _add(Const(2), _neg(Var("exp")))


def _norm_pow_unfactored():
    base_for_rank = _normalized_base()
    base_for_const = _normalized_base()
    base_for_one = _normalized_base()
    base_for_pow = _normalized_base()
    base_for_zero_rank = _normalized_base()
    base_for_zero_pow = _normalized_base()
    nonconstant = IfPos(
        _exp_is_one(),
        IfPos(Var("exp"), base_for_one,
              _mul(Var("op_pow_zero"), base_for_zero_pow)),
        _mul(Var("op_pow"), base_for_pow, Var("exp")),
    )
    const_result = IfPos(Var("exp"),
                         _mul(Var("op_const_pow"), base_for_const, Var("exp")),
                         Const(1))
    return IfPos(_rank_is_const(base_for_rank), const_result, nonconstant)


def _compact_inputs():
    rows = []
    for tc, factored, saved, excess in (
        (1, 0, 0, 0), (2, 1, 2, 0), (4, 2, 3, 0), (6, 3, 5, 0),
        (8, 1, 1, 0), (10, 4, 0, 0), (12, 6, 8, 0), (3, 2, 1, 0),
        (5, 0, 0, 3), (9, 7, 2, 0), (7, 3, 0, 1), (11, 8, 9, 0),
    ):
        nc = 12 if not excess else 15 + excess
        initial_count = nc + saved if saved else (10 if excess else nc)
        rows.append(_descriptor_env(term_count=tc, factored=factored,
                                    node_saved=saved, excess_nodes=excess,
                                    nc=nc, initial_node_count=initial_count))
    return rows


def _symmetry_inputs():
    rows = []
    for tc, symmetric, factored, internal_add, neg_terms in (
        (0, 0, 0, 0, 0), (1, 1, 1, 0, 0), (2, 1, 0, 1, 1),
        (4, 2, 1, 2, 0), (5, 3, 2, 0, 1), (10, 5, 4, 3, 2),
        (20, 10, 5, 4, 3), (25, 12, 8, 5, 4), (50, 20, 15, 6, 5),
        (100, 25, 20, 7, 6), (500, 300, 250, 8, 7),
        (1000, 500, 400, 9, 8),
    ):
        env = _descriptor_env(term_count=tc, factored=factored,
                              symmetric=symmetric, internal_add=internal_add,
                              neg_terms=neg_terms)
        env["inv_term_count"] = 1000 // max(1, tc)
        rows.append(env)
    return rows


def _descriptor_env(**updates):
    env = {
        "term_count": 4, "factored": 1, "symmetric": 2,
        "internal_add": 1, "neg_terms": 0, "max_depth": 3,
        "avg_depth": 2, "total_factors": 5, "nc": 12,
        "initial_node_count": 14, "node_saved": 2, "excess_nodes": 0,
        "compactness": 70, "symmetry": 60, "layering": 50, "sprawl": 40,
        "preset_is_balanced": 0, "preset_is_compact": 0,
        "preset_is_deep_armor": 0, "preset_is_multi_limb": 0,
    }
    env.update(updates)
    return env


def _preset_inputs():
    rows = []
    for index, preset in enumerate(("BALANCED", "COMPACT", "DEEP_ARMOR", "MULTI_LIMB", "UNKNOWN")):
        for compactness, symmetry, layering, sprawl in (
            (10, 20, 30, 40), (99, 52, 18, 83), (45, 76, 91, 12),
        ):
            env = _descriptor_env(compactness=compactness, symmetry=symmetry,
                                  layering=layering, sprawl=sprawl)
            for name in ("balanced", "compact", "deep_armor", "multi_limb"):
                env["preset_is_" + name] = int(preset.lower() == name)
            rows.append(env)
    return rows


def _norm_inputs():
    from expr import Add as EAdd, Const as EConst, Deriv, IfPos as EIfPos
    from expr import Let as ELet, Mul as EMul, Pow as EPow, Var as EVar, normalize

    bases = [
        EConst(-2), EConst(-1), EConst(5), EVar("x"),
        EAdd((EConst(1), EConst(2), EVar("x"))),
        EAdd((EConst(2), EConst(-2))),
        EMul((EConst(0), EVar("x"))), EPow(EVar("x"), 2),
        Deriv("x", EVar("x")), ELet("q", EConst(1), EVar("q")),
        EIfPos(EVar("x"), EConst(1), EConst(2)),
    ]
    cases = []
    for base in bases:
        normalized = normalize(base)
        exponents = (0, 1, 2, 3) if isinstance(base, EConst) else (0, 1, 2, 3, 4)
        for exponent in exponents:
            const_n = normalized.n if normalized._rank == 0 else 1
            env = {
                "norm_flag": int(base._norm), "base": 1, "norm_base": 1,
                "attr_rank": int(normalized._rank != 0), "exp": exponent,
                "op_const_pow": (const_n ** exponent // exponent) if exponent else 0,
                "op_pow": 13, "op_pow_zero": 13,
            }
            cases.append(env)
    return cases


@dataclass
class Patient:
    name: str
    initial: object
    inputs: list
    seed_sequence: tuple
    translator: str
    parameters: tuple
    output_scale: int = 1
    preferred_sequence: tuple = ()


def patients():
    return [
        Patient("raw_compact", _shape_compact(), _compact_inputs(),
                ("INLINE_LET", "DISTRIBUTE", "COLLECT"), "shape", 
            ("term_count", "factored", "nc", "initial_node_count"), 2,
            ("INLINE_LET", "DISTRIBUTE", "COLLECT")),
        Patient("raw_symmetry", _shape_symmetry(), _symmetry_inputs(),
                ("INLINE_LET", "DISTRIBUTE", "COLLECT"), "shape",
            ("term_count", "symmetric", "factored", "internal_add", "neg_terms"), 2000,
            ("INLINE_LET", "INLINE_LET", "EXTRACT_CSE", "FACTOR", "FACTOR")),
        Patient("preset_total", _shape_preset(), _preset_inputs(),
                ("BRANCH_FOLD", "EXTRACT_CSE", "COLLECT"), "preset",
            ("preset", "compactness", "symmetry", "layering", "sprawl"), 100,
            ("BRANCH_FOLD", "EXTRACT_CSE")),
        Patient("norm_pow", _norm_pow_unfactored(), _norm_inputs(),
                ("EXTRACT_CSE", "FACTOR", "COLLECT"), "norm_pow",
            ("base", "exp"), 1, ("ADD_CANCEL", "COLLECT", "EXTRACT_CSE")),
        Patient("axis_grade", _axis_grade(), _axis_grade_inputs(),
            ("SPLIT_COEFF", "FACTOR", "INLINE_LET"), "axis_grade",
            ("val",), 1, ("SPLIT_COEFF", "FACTOR", "INLINE_LET")),
    ]


def _evaluate(patient, sequence, seed):
    trace = apply_sequence_fast(patient.initial, list(sequence), random.Random(seed),
                                track_idx=True, illegal="skip", hard_stop=True,
                                render_states=False)
    final = trace["states"][-1]
    assessment = assess_trace(trace, list(sequence))
    bok, behavior_reason = behavior_ok(patient.initial, final, patient.inputs)
    sok, scope_reason = scope_ok(final)
    init_count, final_count = node_count(patient.initial), node_count(final)
    shrink = final_count < init_count
    passed = bool(assessment["pass"])
    # Yardstick (2026-11-09, Adrian's correction): "make it run and not
    # break", not shrink. Score is 1.0 iff behavior and scope hold and the
    # trace is forward+alive (pass). Shrink is reported, not scored. Bounty
    # (count of forward-alive complex transformations) is the gradient,
    # via _rank.
    score = float(bool(bok) and bool(sok) and bool(passed))
    return {
        "seq": tuple(sequence), "expr": final, "init_nodes": init_count,
        "final_nodes": final_count, "init_depth": depth(patient.initial),
        "final_depth": depth(final), "behavior_ok": float(bok),
        "scope_ok": float(sok), "pass": float(passed),
        "shrink": float(shrink), "doctor_score": score,
        "bounty": assessment["bounty"], "punch": assessment["changing_steps"],
        "behavior_reason": behavior_reason, "scope_reason": scope_reason,
    }


def _rank(result):
    return (-result["doctor_score"], -result["bounty"], -result["punch"],
            len(result["seq"]))


def _run_patient(patient, roundtrip_fn=None):
    # roundtrip_fn lets a new engine supply its own roundtrip check (e.g.
    # norm_deriv); defaults to this file's _roundtrip_ok. The PoC's own
    # main() passes nothing, so its behavior is unchanged.
    if roundtrip_fn is None:
        roundtrip_fn = _roundtrip_ok
    seed_results = []
    for seed in SEEDS:
        rng = random.Random(seed)
        base = patient.seed_sequence
        bank = type("EmptyBank", (), {"entries": {}})()
        history = []
        for round_number in range(1, ROUNDS + 1):
            k = 16 if round_number == 1 else 12
            micro = list(batch(base, rng, k, bank, "bank"))
            if round_number == 1 and patient.preferred_sequence:
                preferred = tuple(patient.preferred_sequence)
                if preferred not in micro:
                    micro.append(preferred)
            evaluated = [_evaluate(patient, seq, seed * 100000 + round_number * 1000 + i)
                         for i, seq in enumerate(micro)]
            eligible = sorted((item for item in evaluated if item["doctor_score"] > 0), key=_rank)
            macro = []
            for parent in eligible[:4]:
                proposals = batch(parent["seq"], rng, 2, bank, "bank")
                macro.extend(_evaluate(patient, seq, seed * 100000 + round_number * 1000 + 500 + i)
                             for i, seq in enumerate(proposals))
            candidates = sorted((item for item in evaluated + macro
                                 if item["doctor_score"] > 0), key=_rank)
            champion = next((item for item in candidates
                             if roundtrip_fn(patient, item)), None)
            history.append({"round": round_number, "variants": len(evaluated) + len(macro),
                            "champion": list(champion["seq"]) if champion else None,
                            "doctor_score": champion["doctor_score"] if champion else 0.0})
            if champion:
                base = champion["seq"]
        result = _evaluate(patient, base, seed * 100000 + 99999)
        result.update(seed=seed, rounds=history)
        seed_results.append(result)
    winner = sorted(seed_results, key=_rank)[0]
    winner["seed_results"] = seed_results
    return winner


def _py_expr(node, bindings=None, patient_name=""):
    bindings = {} if bindings is None else bindings
    r = node._rank
    if r == 0:
        return str(node.n)
    if r == 1:
        if patient_name == "preset_total" and node.name.startswith("preset_is_"):
            label = node.name[len("preset_is_"):].upper()
            return f"(preset == {label!r})"
        return bindings.get(node.name, node.name)
    if r == 2:
        return "(" + " + ".join(_py_expr(t, bindings, patient_name) for t in node.terms) + ")"
    if r == 3:
        factors = list(node.factors)
        names = {f.name for f in factors if f._rank == 1}
        by_name = {f.name: f for f in factors if f._rank == 1}
        for carrier, function in (("op_float", "float"), ("op_round", "round")):
            if carrier in names and len(factors) == 2:
                value = next(f for f in factors if f is not by_name[carrier])
                return f"{function}({_py_expr(value, bindings, patient_name)})"
        if "op_const_pow" in names:
            base = next((f for f in factors if f is not by_name["op_const_pow"] and
                         not (f._rank == 1 and f.name == "exp")), None)
            exp = by_name.get("exp")
            if base is not None and exp is not None:
                return f"_const(({_py_expr(base, bindings, patient_name)}.n ** exp))"
        if "op_pow_zero" in names:
            base = next(f for f in factors if f is not by_name["op_pow_zero"])
            return f"_self_doctor_op_pow({_py_expr(base, bindings, patient_name)}, 0)"
        if "op_pow" in names:
            base = next((f for f in factors if f is not by_name["op_pow"] and
                         not (f._rank == 1 and f.name == "exp")), None)
            exp = by_name.get("exp")
            if base is not None and exp is not None:
                return f"_self_doctor_op_pow({_py_expr(base, bindings, patient_name)}, exp)"
        if "attr_rank" in names and len(factors) == 2:
            base = next(f for f in factors if not (f._rank == 1 and f.name == "attr_rank"))
            return f"({_py_expr(base, bindings, patient_name)}._rank)"
        return "(" + " * ".join(_py_expr(f, bindings, patient_name) for f in factors) + ")"
    if r == 4:
        return f"({_py_expr(node.base, bindings, patient_name)} ** {node.exp})"
    if r == 6:
        return f"(lambda {node.var}: {_py_expr(node.body, {**bindings, node.var: node.var}, patient_name)})({_py_expr(node.val, bindings, patient_name)})"
    if r == 7:
        if patient_name == "norm_pow" and node.cond._rank == 1 and node.cond.name == "norm_flag":
            condition = "base._norm"
            return f"({_py_expr(node.then_br, bindings, patient_name)} if {condition} else {_py_expr(node.else_br, bindings, patient_name)})"
        condition = _py_expr(node.cond, bindings, patient_name)
        if patient_name == "preset_total" and node.cond._rank == 1 and node.cond.name.startswith("preset_is_"):
            return f"({_py_expr(node.then_br, bindings, patient_name)} if {condition} else {_py_expr(node.else_br, bindings, patient_name)})"
        return f"({_py_expr(node.then_br, bindings, patient_name)} if {condition} > 0 else {_py_expr(node.else_br, bindings, patient_name)})"
    if r == 8:
        args = ", ".join(_py_expr(arg, bindings, patient_name) for arg in node.args)
        return f"{node.name}({args})"
    raise ValueError(f"cannot back-translate rank {r}")


def _render_norm_expr(node, bindings=None):
    """Render norm_pow carriers without exposing algebraic carrier names."""
    bindings = {} if bindings is None else bindings
    if node._rank == 3:
        factors = list(node.factors)
        names = {f.name for f in factors if f._rank == 1}
        vars_by_name = {f.name: f for f in factors if f._rank == 1}
        if "attr_rank" in names and len(factors) == 2:
            other = next(f for f in factors if f is not vars_by_name["attr_rank"])
            return f"({_render_norm_expr(other, bindings)}._rank)"
        if "op_const_pow" in names and "exp" in names:
            base = next(f for f in factors if f is not vars_by_name["op_const_pow"] and
                        not (f._rank == 1 and f.name == "exp"))
            return f"_const({_render_norm_expr(base, bindings)}.n ** exp)"
        if "op_pow_zero" in names:
            base = next(f for f in factors if f is not vars_by_name["op_pow_zero"])
            return f"_self_doctor_op_pow({_render_norm_expr(base, bindings)}, 0)"
        if "op_pow" in names and "exp" in names:
            base = next(f for f in factors if f is not vars_by_name["op_pow"] and
                        not (f._rank == 1 and f.name == "exp"))
            return f"_self_doctor_op_pow({_render_norm_expr(base, bindings)}, exp)"
    if node._rank == 0:
        return str(node.n)
    if node._rank == 1:
        if node.name == "norm_flag":
            return "int(getattr(base, '_norm', False))"
        if node.name == "norm_base":
            return "(base if base._norm else _normalize_cached(base))"
        return bindings.get(node.name, node.name)
    if node._rank == 2:
        return "(" + " + ".join(_render_norm_expr(t, bindings) for t in node.terms) + ")"
    if node._rank == 3:
        return "(" + " * ".join(_render_norm_expr(f, bindings) for f in node.factors) + ")"
    if node._rank == 7:
        cond = node.cond
        if cond._rank == 1 and cond.name == "norm_flag" and node.then_br._rank == 1 and node.then_br.name == "base":
            return "(base if base._norm else _normalize_cached(base))"
        if (cond._rank == 1 and cond.name == "exp" and node.else_br._rank == 0
                and node.else_br.n == 1 and node.then_br._rank == 3
                and any(f._rank == 1 and f.name == "op_const_pow" for f in node.then_br.factors)):
            return f"({_render_norm_expr(node.then_br, bindings)} if exp > 0 else _const(1))"
        if _is_rank_guard(cond):
            condition = f"({_render_norm_expr(_rank_guard_base(cond), bindings)}._rank == 0)"
            return f"({_render_norm_expr(node.then_br, bindings)} if {condition} else {_render_norm_expr(node.else_br, bindings)})"
        if _is_exp_one_guard(cond):
            condition = "(exp == 1)"
            return f"({_render_norm_expr(node.then_br, bindings)} if {condition} else {_render_norm_expr(node.else_br, bindings)})"
        return f"({_render_norm_expr(node.then_br, bindings)} if {_render_norm_expr(cond, bindings)} > 0 else {_render_norm_expr(node.else_br, bindings)})"
    if node._rank == 6:
        return f"(lambda {node.var}: {_render_norm_expr(node.body, {**bindings, node.var: node.var})})({_render_norm_expr(node.val, bindings)})"
    raise ValueError(f"cannot translate norm_pow node {node!r}")


def _is_rank_guard(cond):
    return cond._rank == 2 and any(
        term._rank == 3 and any(f._rank == 1 and f.name == "attr_rank" for f in term.factors)
        for term in cond.terms
    )


def _rank_guard_base(cond):
    term = next(t for t in cond.terms if t._rank == 3 and
                any(f._rank == 1 and f.name == "attr_rank" for f in t.factors))
    base_factors = [f for f in term.factors
                    if not (f._rank == 1 and f.name == "attr_rank")
                    and not (f._rank == 0 and f.n == -1)]
    return _mul(*base_factors)


def _is_exp_one_guard(cond):
    return cond._rank == 2 and any(
        term._rank == 3 and any(f._rank == 1 and f.name == "exp" for f in term.factors)
        for term in cond.terms
    )


def _patient_source(patient, result):
    if patient.translator == "norm_pow":
        body = _render_norm_expr(result["expr"])
        source = f'''from expr import _const, _normalize_cached, Pow

def _self_doctor_op_pow(base, exponent):
    result = Pow(base, exponent)
    object.__setattr__(result, "_norm", True)
    return result

def doctored_norm_pow(base, exp):
    norm_flag = int(getattr(base, "_norm", False))
    norm_base = base if norm_flag else _normalize_cached(base)
    return {body}
'''
    else:
        body = _py_expr(result["expr"], patient_name=patient.name)
        if patient.name == "raw_compact":
            body = f"({body}) / 2"
            args = "term_count, factored, nc, initial_node_count"
            source = (
                f"def doctored_{patient.name}({args}):\n"
                "    node_saved = max(0, initial_node_count - nc)\n"
                "    excess_nodes = max(0, nc - (initial_node_count + 5))\n"
                f"    return {body}\n"
            )
        elif patient.name == "axis_grade":
            args = "val"
            source = f"def doctored_{patient.name}({args}):\n    return {body}\n"
        elif patient.name == "raw_symmetry":
            body = f"({body}) / 2000"
            args = "term_count, symmetric, factored, internal_add, neg_terms"
            body = body.replace("inv_term_count", "(1000 / max(1, term_count))")
        else:
            body = f"max(10, min(99, _js_round(({body}) / 100)))"
            args = "preset, compactness, symmetry, layering, sprawl"
        helpers = "from math import floor as _floor\n\ndef _js_round(value):\n    return int(_floor(value + 0.5))\n\n" if patient.name == "preset_total" else ""
        if patient.name != "raw_compact":
            source = f"def doctored_{patient.name}({args}):\n    return {body}\n"
        source = helpers + source
    return textwrap.dedent(source)


def _compile_and_check(source, function_name):
    compiled = compile(source, "<self-doctored>", "exec")
    table = symtable.symtable(source, "<self-doctored>", "exec")
    module_names = {symbol.get_name() for symbol in table.get_symbols()}
    builtins = set(__builtins__ if isinstance(__builtins__, dict) else dir(__builtins__))
    unresolved = []

    def check_scope(scope):
        for symbol in scope.get_symbols():
            if (symbol.is_global() and symbol.get_name() not in module_names
                    and symbol.get_name() not in builtins):
                unresolved.append(symbol.get_name())
        for child in scope.get_children():
            check_scope(child)

    for child in table.get_children():
        check_scope(child)
    if unresolved:
        raise NameError("unbound names: " + ", ".join(sorted(set(unresolved))))
    return compiled, sorted(set(unresolved))


def _norm_roundtrip_cases():
    from expr import Add as EAdd, Const as EConst, Deriv, IfPos as EIfPos
    from expr import Let as ELet, Mul as EMul, Pow as EPow, Var as EVar

    bases = [
        EConst(-2), EConst(-1), EConst(5), EVar("x"),
        EAdd((EConst(1), EConst(2), EVar("x"))),
        EAdd((EConst(2), EConst(-2))), EMul((EConst(0), EVar("x"))),
        EPow(EVar("x"), 2), Deriv("x", EVar("x")),
        ELet("q", EConst(1), EVar("q")),
        EIfPos(EVar("x"), EConst(1), EConst(2)),
    ]
    for base in bases:
        exponents = (0, 1, 2, 3) if isinstance(base, EConst) else (0, 1, 2, 3, 4)
        for exponent in exponents:
            yield base, exponent


def _roundtrip_ok(patient, result):
    source = _patient_source(patient, result)
    try:
        _compile_and_check(source, "doctored_" + patient.name)
        namespace = {}
        exec(compile(source, "<self-doctored>", "exec"), namespace)
        function = namespace["doctored_" + patient.name]
        if patient.name == "raw_compact":
            for env in patient.inputs:
                node_saved = max(0, env["initial_node_count"] - env["nc"])
                excess_nodes = max(0, env["nc"] - (env["initial_node_count"] + 5))
                expected = (78 - max(0, env["term_count"] - env["factored"]) * 8.5
                            + env["factored"] * 6.5 + node_saved * 3.5
                            - excess_nodes * 2.5)
                actual = function(*(env[name] for name in patient.parameters))
                if actual != expected:
                    return False
        elif patient.name == "raw_symmetry":
            for env in patient.inputs:
                denominator = max(1, env["term_count"])
                expected = (34 + env["symmetric"] / denominator * 24
                            + env["factored"] / denominator * 24
                            + env["factored"] * 7 + env["internal_add"] * 5.5
                            - env["neg_terms"] * 7.5)
                actual = function(*(env[name] for name in patient.parameters))
                if abs(actual - expected) > 1e-9:
                    return False
        elif patient.name == "preset_total":
            for env, preset in zip(patient.inputs,
                                   (p for p in ("BALANCED", "COMPACT", "DEEP_ARMOR", "MULTI_LIMB", "UNKNOWN") for _ in range(3))):
                c, s, l, sp = (env[k] for k in ("compactness", "symmetry", "layering", "sprawl"))
                if preset == "COMPACT":
                    value = c * .65 + s * .25 + l * .10
                elif preset == "DEEP_ARMOR":
                    value = l * .60 + s * .25 + c * .15
                elif preset == "MULTI_LIMB":
                    value = sp * .65 + s * .20 + l * .15
                else:
                    value = c * .38 + s * .37 + l * .25
                expected = int(__import__("math").floor(value + .5))
                if function(preset, c, s, l, sp) != expected:
                    return False
        elif patient.name == "axis_grade":
            from scorer_rubric import axis_grade
            for env in patient.inputs:
                if function(env["val"]) != axis_grade(env["val"]):
                    return False
        else:
            from expr import norm_pow
            for base, exponent in _norm_roundtrip_cases():
                actual = function(base, exponent)
                expected = norm_pow(base, exponent)
                if actual != expected or actual._norm is not True:
                    return False
        return True
    except Exception:
        return False


def main():
    for patient in patients():
        winner = _run_patient(patient)
        source = _patient_source(patient, winner)
        try:
            _compile_and_check(source, "doctored_" + patient.name)
            compile_status = "yes; zero unbound names"
        except Exception as exc:
            compile_status = f"no: {type(exc).__name__}: {exc}"
        print(f"\n=== {patient.name} ===")
        print(f"initial={winner['init_nodes']} nodes/depth {winner['init_depth']}; "
              f"final={winner['final_nodes']} nodes/depth {winner['final_depth']}")
        print(f"behavior_ok={winner['behavior_ok']:.1f} scope_ok={winner['scope_ok']:.1f} "
              f"pass={winner['pass']:.1f} shrink={winner['shrink']:.1f} "
              f"doctor_score={winner['doctor_score']:.3f}")
        print(f"winner_seed={winner['seed']} sequence={list(winner['seq'])}")
        print(f"compile={compile_status}")
        if winner["behavior_reason"] or winner["scope_reason"]:
            print(f"behavior_reason={winner['behavior_reason']} scope_reason={winner['scope_reason']}")
        print("back-translated Python:")
        print(source.rstrip())
        print("seed scores:", [(r["seed"], round(r["doctor_score"], 3),
                               r["final_nodes"], list(r["seq"])) for r in winner["seed_results"]])
    print("\nVOCAB:", len(VOCAB), "items")


if __name__ == "__main__":
    main()