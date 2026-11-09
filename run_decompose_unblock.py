#!/usr/bin/env python3
"""Decomposition unblock for the self-doctoring translator.

Idea: a blocked function often has a small numeric core buried in scaffolding
(attribute reads, method calls, dict/list lookups, divisions, float literals).
The scaffolding is what the translator cannot read; the core is plain
arithmetic it can. So:

  1. LIFT   every sub-expression the translator cannot read becomes a named
            PARAMETER ("hole") of the core. The hole's original Python source
            is kept verbatim as the scaffolding.
  2. DOCTOR the core (translate -> mutate -> score -> translate back) with the
            existing loop. Moves and doctor score are untouched.
  3. VERIFY the doctored core against the LIVE function: scaffolding evaluates
            each hole from real live objects, the doctored core is called on
            those values, and the result must equal the live function's.

Nothing is installed into a live file. Doctored cores are reported only.

Only straight-line bodies (docstring, simple Name assignments, one return,
IfExp) can be lifted. Loops, early returns, and statement-level branching stay
blocked; the census below says which functions that leaves out.

Usage:
    python3 run_decompose_unblock.py            # patients, 3 generations
    python3 run_decompose_unblock.py --census   # per-area census
    python3 run_decompose_unblock.py --quick
"""
import ast
import inspect
import keyword
import random
import re
import sys
import textwrap
from types import SimpleNamespace

import numpy as np

import run_self_doctor_poc as poc
from run_self_doctor_poc import (AstBridge, Patient, _compile_and_check,
                                 _py_expr, _run_patient)
from run_engine_translator import LAYER_BOUNTY_SCALE
from expr import Var, Const, symbols_of, node_count, Let

SEED_SEQUENCE = ("INLINE_LET", "DISTRIBUTE", "COLLECT")
_WHITELIST_CALLS = {"min": 2, "max": 2, "float": 1, "round": 1}


# ----------------------------------------------------------------- the lifter
class LiftingBridge(AstBridge):
    """AstBridge that lifts unreadable sub-expressions into parameters."""

    def __init__(self, local_names, constants=None):
        super().__init__(constants)
        self.local_names = set(local_names)
        self.holes = {}      # hole name -> python source (scaffolding)
        self.const_holes = {}  # hole name -> literal value (float constants)
        self._by_src = {}

    def _hole(self, node, hint):
        src = ast.unparse(node)
        if src in self._by_src:
            return Var(self._by_src[src])
        base = re.sub(r"\W+", "_", hint).strip("_") or "h"
        if base[0].isdigit() or keyword.iskeyword(base):
            base = "h_" + base
        name, i = base, 2
        while name in self.holes or name in self.local_names or name in self.const_holes:
            name, i = f"{base}_{i}", i + 1
        self._by_src[src] = name
        self.holes[name] = src
        return Var(name)

    def expression(self, node):
        if isinstance(node, ast.Name):
            if node.id in self.constants or node.id in self.local_names:
                return super().expression(node)
            return self._hole(node, node.id)          # free global -> hole
        if isinstance(node, ast.Attribute):
            return self._hole(node, node.attr)
        if isinstance(node, ast.Subscript):
            key = node.slice
            tag = key.value if isinstance(key, ast.Constant) else "item"
            return self._hole(node, f"{ast.unparse(node.value)}_{tag}")
        if isinstance(node, ast.Constant) and isinstance(node.value, float) \
                and not node.value.is_integer():
            name = "k_" + repr(node.value).replace(".", "_").replace("-", "m")
            self.const_holes[name] = node.value
            return Var(name)
        if isinstance(node, ast.Call):
            f = node.func
            ok = (isinstance(f, ast.Name) and not node.keywords
                  and _WHITELIST_CALLS.get(f.id) == len(node.args))
            if not ok:
                return self._hole(node, (f.attr if isinstance(f, ast.Attribute)
                                         else getattr(f, "id", "call")) + "_val")
        if isinstance(node, ast.BinOp) and not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)) \
                and not (isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant)):
            return self._hole(node, "expr")           # /, //, %, ** variable
        return super().expression(node)

    def condition(self, node):
        if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1 \
                and isinstance(node.ops[0], (ast.Gt, ast.GtE, ast.Lt, ast.LtE)):
            return super().condition(node)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 \
                and isinstance(node.ops[0], ast.Eq):
            return self._hole(node, "cond")
        return self.expression(node)


class Lifted:
    def __init__(self, name, params, core, holes, const_holes, source):
        self.name, self.params, self.core = name, params, core
        self.holes, self.const_holes, self.source = holes, const_holes, source
        # core signature: free variables of the core, params first
        free = symbols_of(core)
        self.signature = ([p for p in params if p in free]
                          + [h for h in holes if h in free]
                          + [k for k in const_holes if k in free])

    @property
    def core_ops(self):
        from expr import preorder_nodes
        return sum(1 for _, n in preorder_nodes(self.core) if n._rank not in (0, 1))


def _split_tuple_assigns(body):
    out = []
    for st in body:
        if (isinstance(st, ast.Assign) and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Tuple) and isinstance(st.value, ast.Tuple)
                and len(st.targets[0].elts) == len(st.value.elts)
                and all(isinstance(t, ast.Name) for t in st.targets[0].elts)):
            names = [t.id for t in st.targets[0].elts]
            # a, b = x, y  ->  sequential only when no target is read by a later RHS
            reads = {n.id for v in st.value.elts for n in ast.walk(v) if isinstance(n, ast.Name)}
            if not (set(names) & reads):
                out.extend(ast.Assign(targets=[ast.Name(n, ast.Store())], value=v, lineno=0)
                           for n, v in zip(names, st.value.elts))
                continue
        out.append(st)
    return out


def lift(fn, constants=None):
    """Lift fn's straight-line numeric core. Raises ValueError if the body is
    not straight-line (loops, branches, early returns, unsupported stmts)."""
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    fdef = tree.body[0]
    fdef.body = _split_tuple_assigns(fdef.body)
    ast.fix_missing_locations(tree)
    src = ast.unparse(tree)
    params = [a.arg for a in fdef.args.args if a.arg != "self"]
    locals_, assign_srcs = set(params), []
    for st in fdef.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            locals_.add(st.targets[0].id)
            assign_srcs.append(ast.unparse(st))
    bridge = LiftingBridge(locals_, constants)
    core = bridge.assignments(src, "__none__")
    L = Lifted(fn.__name__, params, core, bridge.holes, bridge.const_holes, src)
    L.assign_srcs = assign_srcs
    return L


# -------------------------------------------------- doctor inputs + back-translation
def _dyadic_inputs(lifted, n=24, seed=5):
    """Doctor behavior inputs. Dyadic values (k/8) keep float arithmetic exact
    under reordering, so behavior_ok's exact comparison does not trip on
    rounding noise; the live-function roundtrip below uses arbitrary floats."""
    rng = random.Random(seed)
    envs = []
    for _ in range(n):
        env = {}
        for v in lifted.signature:
            if v in lifted.const_holes:
                env[v] = lifted.const_holes[v]
            else:
                env[v] = rng.randint(-24, 32) / 8
        envs.append(env)
    return envs


def core_source(lifted, expr, fname=None):
    body = _py_expr(expr)
    args = [v for v in lifted.signature if v not in lifted.const_holes]
    args += [f"{k}={lifted.const_holes[k]!r}" for k in lifted.signature if k in lifted.const_holes]
    return f"def {fname or 'doctored_' + lifted.name}({', '.join(args)}):\n    return {body}\n"


def make_patient(lifted):
    return Patient(lifted.name, lifted.core, _dyadic_inputs(lifted), SEED_SEQUENCE,
                   "decomposed", tuple(lifted.signature), 1, ())


# ------------------------------------------------------------- live harnesses
def _scaffold_eval(lifted, scope, case):
    """Scaffolding: replay the original assignments, then evaluate each hole
    from the live objects in `scope`."""
    env = dict(scope)
    for p in lifted.params:
        if p in case:
            env[p] = case[p]
    for stmt in lifted.assign_srcs:
        exec(stmt, env)
    vals = {p: env[p] for p in lifted.params if p in env}
    for h, src in lifted.holes.items():
        vals[h] = eval(src, env)
    return vals


class LiveTarget:
    """A blocked function, its lifted core, and a live-call harness."""

    def __init__(self, area, label, fn, make_cases, call_live, scope_for_case, constants=None):
        self.area, self.label, self.fn = area, label, fn
        self.lifted = lift(fn, constants)
        self.make_cases = make_cases
        self.call_live, self.scope_for_case = call_live, scope_for_case

    def roundtrip(self, patient, result):
        src = core_source(self.lifted, result["expr"], "doctored_" + patient.name)
        try:
            _compile_and_check(src, "doctored_" + patient.name)
            ns = {}
            exec(compile(src, "<decomposed>", "exec"), ns)
            core = ns["doctored_" + patient.name]
            for case in self.make_cases():
                scope = self.scope_for_case(case)
                vals = _scaffold_eval(self.lifted, scope, case)
                got = core(**{k: vals[k] for k in self.lifted.signature
                              if k not in self.lifted.const_holes})
                want = self.call_live(case, scope)
                if not np.allclose(np.asarray(got, float), np.asarray(want, float),
                                   rtol=1e-12, atol=1e-12):
                    return False
            return True
        except Exception:
            return False


def exactness(target, patient, result):
    """(bit-exact cases, total cases, max abs diff) of doctored core vs live."""
    L = target.lifted
    ns = {}
    exec(compile(core_source(L, result["expr"], "d"), "<d>", "exec"), ns)
    exact = total = 0
    worst = 0.0
    for case in target.make_cases():
        scope = target.scope_for_case(case)
        vals = _scaffold_eval(L, scope, case)
        got = np.asarray(ns["d"](**{k: vals[k] for k in L.signature if k not in L.const_holes}), float)
        want = np.asarray(target.call_live(case, scope), float)
        total += 1
        exact += int(np.array_equal(got, want))
        worst = max(worst, float(np.max(np.abs(got - want))))
    return exact, total, worst


def _targets():
    import net_policy, net_tokens, marketplace, run_net_engine
    out = []

    # --- Net: EditPolicy.pi_mix  (numpy arrays; core is a scalar formula)
    def pi_cases():
        rng = np.random.default_rng(3)
        return [{"eps": float(e), "f": rng.random(6), "p0": rng.random(6)}
                for e in (0.0, 0.05, 0.25, 0.5, 0.9, 1.0)]

    def pi_scope(case):
        pol = object.__new__(net_policy.EditPolicy)
        pol.eps_mix = case["eps"]
        pol.forward = lambda ps, _f=case["f"]: _f
        return {"self": pol, "ps": SimpleNamespace(p0=case["p0"])}

    t = LiveTarget("Net", "net_policy.EditPolicy.pi_mix", net_policy.EditPolicy.pi_mix,
                   pi_cases, lambda case, scope: scope["self"].pi_mix(scope["ps"]),
                   pi_scope)
    t.lifted.params = ["ps"]            # `ps` is read only inside holes
    out.append(t)

    # --- Net: run_net_engine.reward  (strip B transfer score)
    def reward_cases():
        rng = random.Random(9)
        return [{"cells18": [rng.random() for _ in range(18)], "kills": k}
                for k in (0, 0, 1, 3, 0, 2)]

    t = LiveTarget("Net", "run_net_engine.reward", run_net_engine.reward, reward_cases,
                   lambda case, scope: run_net_engine.reward(case["cells18"], case["kills"]),
                   lambda case: {"cells18": case["cells18"], "kills": case["kills"],
                                 "GATE_CELLS": run_net_engine.GATE_CELLS, "sum": sum, "len": len})
    out.append(t)

    # --- Marketplace: Marketplace.price / total
    def mk_cases():
        rng = random.Random(4)
        return [{"item": "A", "uses": rng.randint(0, 40), "base": b, "step": s, "bounty": float(rng.randint(0, 7))}
                for b, s in ((1.0, 0.2), (1.0, 0.05), (2.5, 0.2), (1.0, 0.2), (0.5, 0.3), (1.0, 0.2))]

    def mk_scope(case):
        m = marketplace.Marketplace(case["base"], case["step"])
        m.usage = {case["item"]: case["uses"]}
        return {"self": m, "item": case["item"], "bounty": case["bounty"], "seq": [case["item"]]}

    t = LiveTarget("Marketplace", "marketplace.Marketplace.price", marketplace.Marketplace.price,
                   mk_cases, lambda case, scope: scope["self"].price(case["item"]), mk_scope)
    out.append(t)
    t = LiveTarget("Marketplace", "marketplace.Marketplace.total", marketplace.Marketplace.total,
                   mk_cases, lambda case, scope: scope["self"].total(case["bounty"], ["A"]), mk_scope)
    out.append(t)
    return out


# ------------------------------------------------------- generational driver
def run_generations(patient, roundtrip, max_generations=3):
    current, best, history = patient, None, []
    for gen in range(1, max_generations + 1):
        winner = _run_patient(current, roundtrip_fn=roundtrip)
        init_nodes = node_count(current.initial)
        verified = (winner["behavior_ok"] == 1.0 and winner["scope_ok"] == 1.0
                    and winner["pass"] == 1.0 and roundtrip(patient, winner))
        bounty = winner["bounty"] * LAYER_BOUNTY_SCALE
        history.append({"gen": gen, "init_nodes": init_nodes, "final_nodes": winner["final_nodes"],
                        "doctor_score": winner["doctor_score"], "bounty": bounty,
                        "verified": bool(verified), "shrank": winner["final_nodes"] < init_nodes,
                        "seed": winner["seed"], "seq": list(winner["seq"])})
        if not verified:
            break
        if best is None or bounty > best["bounty"] or (bounty == best["bounty"]
                                                       and winner["final_nodes"] < best["final_nodes"]):
            best = dict(winner)
            best["bounty"] = bounty
        current = Patient(patient.name, winner["expr"], patient.inputs, patient.seed_sequence,
                          patient.translator, patient.parameters, patient.output_scale, ())
    return best, history


def report(target, quick=False):
    L = target.lifted
    print(f"\n=== {target.label}  [{target.area}] ===")
    print(f"scaffolding holes: {L.holes}")
    if L.const_holes:
        print(f"constant holes (default args): {L.const_holes}")
    print(f"core: {_py_expr(L.core)}   ({node_count(L.core)} nodes, {L.core_ops} operator nodes)")
    patient = make_patient(L)
    best, history = run_generations(patient, target.roundtrip, 1 if quick else 3)
    for h in history:
        print(f"  gen {h['gen']}: {h['init_nodes']} -> {h['final_nodes']} nodes, "
              f"doctor_score={h['doctor_score']:.3f}, bounty={h['bounty']}, "
              f"verified={h['verified']}, shrank={h['shrank']}, seed={h['seed']}")
    if best is None:
        print("  no verified champion; nothing adopted")
        return None
    src = core_source(L, best["expr"])
    try:
        _compile_and_check(src, "doctored_" + L.name)
        status = "yes; zero unbound names"
    except Exception as exc:
        status = f"no: {exc}"
    print(f"  total: {node_count(L.core)} -> {best['final_nodes']} nodes "
          f"(doctor_score={best['doctor_score']:.3f}, bounty={best['bounty']}, seed={best['seed']})")
    print(f"  compile={status}; live-function roundtrip="
          f"{'PASS' if target.roundtrip(patient, best) else 'FAIL'}")
    ex, tot, worst = exactness(target, patient, best)
    print(f"  live comparison: {ex}/{tot} cases bit-exact, max abs diff {worst:.2e}")
    print("  doctored core:\n" + textwrap.indent(src.rstrip(), "    "))
    return best


# ------------------------------------------------------------------- census
AREAS = {
    "Move": ["moves.py", "fastmoves.py"],
    "Bank": ["macro_bank.py", "run_macro_bank.py"],
    "Marketplace": ["marketplace.py", "run_marketplace.py"],
    "Net": ["run_net_engine.py", "net_policy.py", "net_tokens.py"],
    "Orchestration": ["run_two_engine_fresh_bank.py", "run_four_engine.py"],
}
MIN_CORE_OPS = 2     # a core needs at least this many operator nodes to be a patient


def census():
    import importlib
    results = {}
    for area, files in AREAS.items():
        liftable, total = [], 0
        for f in files:
            mod = importlib.import_module(f[:-3])
            tree = ast.parse(open(f).read())
            cls_stack = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef):
                            cls_stack[id(item)] = node.name
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                total += 1
                obj = (getattr(getattr(mod, cls_stack[id(node)], None), node.name, None)
                       if id(node) in cls_stack else getattr(mod, node.name, None))
                if obj is None or not callable(obj):
                    continue
                try:
                    L = lift(obj)
                except Exception:
                    continue
                if L.core_ops >= MIN_CORE_OPS and L.signature:
                    liftable.append((f"{f}:{node.name}", L.core_ops))
        results[area] = (liftable, total)
    return results


def main():
    quick = "--quick" in sys.argv
    if quick:
        poc.SEEDS, poc.ROUNDS = (11,), 2
    if "--census" in sys.argv:
        for area, (lst, total) in census().items():
            print(f"{area}: {len(lst)} liftable of {total} functions")
            for name, ops in lst:
                print(f"    {name}  ({ops} core ops)")
        return
    for target in _targets():
        report(target, quick)


if __name__ == "__main__":
    main()
