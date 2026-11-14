#!/usr/bin/env python3
"""code_simplify_bank: the family-aware macro bank for Coding D (Stage 6).

The bank stores EXECUTABLE rules, not descriptions of rules. Each
macro is a JSON rule — {name, pattern, guards, rewrite} — plus
bookkeeping (applicable AST node types, successful applications,
failed verification attempts, mean and worst-case reduction, held-out
verification results). Applicability is determined by evaluating the
pattern and guards against a tree, with no human interpretation.

Pattern language (patterns match a node, a field value, or a name):
  - {"node": "<Type>", <field>: <pat>, ...}  node-type match; each
    field is matched against the node's corresponding field. Field
    names: Const.value, Var.name, Add.terms, Mul.factors, Pow.base,
    Pow.exp, Deriv.var, Deriv.expr, Let.binding/value/body,
    IfPos.condition/positive/nonpositive, Call.name/args.
  - "$name"        bind the matched value to `name`.
  - "name"         (a plain string) bind the matched value to `name`.
                   Used for name fields (Let.binding, Var.name) so
                   guards can refer to the bound name.
  - <int>          literal match (e.g. a Const value of 0).
  - [<pat>, ...]   the field must be a tuple of the same length,
                   matched elementwise.
  - {"node": "Const", "value": <pat>}  matches a Const; <pat> is for
    its integer value.
Guard ops (all take binding references; a leading "$" is stripped):
  - {"op": "not_in", "value": <name>, "set": "free_vars(<name>)"}
  - {"op": "is_total", "value": <ref>}
  - {"op": "structurally_equal", "left": <ref>, "right": <ref>}
  - {"op": "not_equal", "left": <ref>, "right": <ref>}
Rewrite language:
  - "$name"        the bound value.
  - {"node": "<Type>", <field>: <rewrite>, ...}  construct a node;
    field rewrites are resolved recursively. A "binding"/"name" field
    given as "$name" resolves to the bound name string.
  - {"op": "const_add"|"const_mul", "left": <ref>, "right": <ref>}
    Const(left + right) / Const(left * right).
  - {"op": "normalize", "value": <ref>}  the bound value in canonical
    (normalized) form.

A macro is banked iff all five hold (see SimplifyBank.qualifies):
meaningful (Pareto) reduction, behavior preserved, scope preserved,
works on multiple independently generated programs in its family,
and passes held-out verification. A macro need not work on every
program — only reliably where its preconditions hold. That is what
"family-aware" means.
"""
import json
import re
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from expr import (Add, Call, Const, Deriv, IfPos, Let, Mul, Pow, Var,
                  normalize, preorder_nodes, replace_at_path)
from code_complexity import dominates
from code_simplify_moves import free_vars, is_total

# ---------------------------------------------------------------- the rules

# The two example rules from Adrian's revised spec, verbatim.
RULE_REMOVE_UNUSED = {
    "name": "REMOVE_UNUSED",
    "pattern": {"node": "Let", "binding": "x",
                "value": "$expression", "body": "$body"},
    "guards": [
        {"op": "not_in", "value": "x", "set": "free_vars(body)"},
        {"op": "is_total", "value": "$expression"},
    ],
    "rewrite": "$body",
}

RULE_BRANCH_FOLD = {
    "name": "BRANCH_FOLD",
    "pattern": {"node": "IfPos", "condition": "$condition",
                "positive": "$a", "nonpositive": "$b"},
    "guards": [
        {"op": "structurally_equal", "left": "$a", "right": "$b"},
    ],
    # The branch is returned in canonical (normalized) form, matching
    # the shipped G move (which does normalize(site.then_br)).
    "rewrite": {"op": "normalize", "value": "$a"},
}

RULE_DEDUP_LET = {
    "name": "DEDUP_LET",
    "pattern": {"node": "Let", "binding": "x", "value": "$e",
                "body": {"node": "Let", "binding": "y",
                         "value": "$e2", "body": "$b"}},
    "guards": [
        {"op": "structurally_equal", "left": "$e", "right": "$e2"},
        {"op": "not_in", "value": "x", "set": "free_vars(e2)"},
        {"op": "not_equal", "left": "x", "right": "y"},
    ],
    "rewrite": {"node": "Let", "binding": "$x", "value": "$e",
                "body": {"node": "Let", "binding": "$y",
                         "value": {"node": "Var", "name": "$x"},
                         "body": "$b"}},
}

RULE_CONSTANT_FOLD_ADD = {
    "name": "CONSTANT_FOLD_ADD",
    "pattern": {"node": "Add",
                "terms": [{"node": "Const", "value": "$a"},
                          {"node": "Const", "value": "$b"}]},
    "guards": [],
    "rewrite": {"op": "const_add", "left": "$a", "right": "$b"},
}

RULE_CONSTANT_FOLD_MUL = {
    "name": "CONSTANT_FOLD_MUL",
    "pattern": {"node": "Mul",
                "factors": [{"node": "Const", "value": "$a"},
                            {"node": "Const", "value": "$b"}]},
    "guards": [],
    "rewrite": {"op": "const_mul", "left": "$a", "right": "$b"},
}

RULE_IDENTITY_REDUCE_ADD_RIGHT = {
    "name": "IDENTITY_REDUCE_ADD_RIGHT",
    "pattern": {"node": "Add",
                "terms": ["$x", {"node": "Const", "value": 0}]},
    "guards": [],
    "rewrite": "$x",
}

RULE_IDENTITY_REDUCE_ADD_LEFT = {
    "name": "IDENTITY_REDUCE_ADD_LEFT",
    "pattern": {"node": "Add",
                "terms": [{"node": "Const", "value": 0}, "$x"]},
    "guards": [],
    "rewrite": "$x",
}

RULE_IDENTITY_REDUCE_MUL_RIGHT = {
    "name": "IDENTITY_REDUCE_MUL_RIGHT",
    "pattern": {"node": "Mul",
                "factors": ["$x", {"node": "Const", "value": 1}]},
    "guards": [],
    "rewrite": "$x",
}

RULE_IDENTITY_REDUCE_MUL_LEFT = {
    "name": "IDENTITY_REDUCE_MUL_LEFT",
    "pattern": {"node": "Mul",
                "factors": [{"node": "Const", "value": 1}, "$x"]},
    "guards": [],
    "rewrite": "$x",
}

# Rules grouped by the move they implement. A move may need several
# rules (one per syntactic form, e.g. Add vs Mul, left vs right).
MOVE_RULES = {
    "REMOVE_UNUSED": [RULE_REMOVE_UNUSED],
    "DEDUP_LET": [RULE_DEDUP_LET],
    "CONSTANT_FOLD": [RULE_CONSTANT_FOLD_ADD, RULE_CONSTANT_FOLD_MUL],
    "IDENTITY_REDUCE": [RULE_IDENTITY_REDUCE_ADD_RIGHT,
                        RULE_IDENTITY_REDUCE_ADD_LEFT,
                        RULE_IDENTITY_REDUCE_MUL_RIGHT,
                        RULE_IDENTITY_REDUCE_MUL_LEFT],
    "BRANCH_FOLD": [RULE_BRANCH_FOLD],
}

# Applicable AST node types per move (for the bank entry).
MOVE_NODE_TYPES = {
    "REMOVE_UNUSED": ["Let"],
    "DEDUP_LET": ["Let"],
    "CONSTANT_FOLD": ["Add", "Mul"],
    "IDENTITY_REDUCE": ["Add", "Mul"],
    "BRANCH_FOLD": ["IfPos"],
}

_NODE_TYPE_RANK = {"Const": 0, "Var": 1, "Add": 2, "Mul": 3, "Pow": 4,
                   "Deriv": 5, "Let": 6, "IfPos": 7, "Call": 8}
_RANK_CTOR = {0: Const, 1: Var, 2: Add, 3: Mul, 4: Pow, 5: Deriv,
              6: Let, 7: IfPos, 8: Call}


def _node_fields(node):
    """Field-name -> value for one node, using the pattern language's
    field names."""
    r = node._rank
    if r == 0:
        return {"value": node.n}
    if r == 1:
        return {"name": node.name}
    if r == 2:
        return {"terms": node.terms}
    if r == 3:
        return {"factors": node.factors}
    if r == 4:
        return {"base": node.base, "exp": node.exp}
    if r == 5:
        return {"var": node.var, "expr": node.expr}
    if r == 6:
        return {"binding": node.var, "value": node.val, "body": node.body}
    if r == 7:
        return {"condition": node.cond, "positive": node.then_br,
                "nonpositive": node.else_br}
    if r == 8:
        return {"name": node.name, "args": node.args}
    raise TypeError(f"not an expression: {node!r}")


def _resolve(ref, bindings):
    """Resolve a guard/rewrite reference to its bound value. A
    leading "$" is stripped; a plain name refers to the same binding.
    Raises KeyError on an unbound name."""
    if isinstance(ref, str) and ref.startswith("$"):
        return bindings[ref[1:]]
    if isinstance(ref, str):
        return bindings[ref]
    return ref


# ---------------------------------------------------------------- matching


def match_pattern(pat, value, bindings):
    """Match pattern `pat` against `value`, filling `bindings`.
    Returns True/False. On False, `bindings` may be partially filled
    (callers must discard it)."""
    if isinstance(pat, str):
        name = pat[1:] if pat.startswith("$") else pat
        if name in bindings:
            return bindings[name] == value
        bindings[name] = value
        return True
    if isinstance(pat, int):
        return isinstance(value, int) and not isinstance(value, bool) \
            and value == pat
    if isinstance(pat, list):
        if not isinstance(value, (tuple, list)) or len(value) != len(pat):
            return False
        return all(match_pattern(p, v, bindings)
                   for p, v in zip(pat, value))
    if isinstance(pat, dict):
        if "node" not in pat:
            return False
        if not hasattr(value, "_rank"):
            return False
        if value._rank != _NODE_TYPE_RANK[pat["node"]]:
            return False
        fields = _node_fields(value)
        for key, sub in pat.items():
            if key == "node":
                continue
            if key not in fields:
                return False
            if not match_pattern(sub, fields[key], bindings):
                return False
        return True
    return False


_FREE_VARS_RE = re.compile(r"^free_vars\((\$?\w+)\)$")


def eval_guard(guard, bindings):
    """Evaluate one guard dict against `bindings`. Unknown ops fail
    closed (return False)."""
    op = guard.get("op")
    if op == "not_in":
        val = _resolve(guard["value"], bindings)
        m = _FREE_VARS_RE.match(guard["set"])
        if not m:
            return False
        s = _resolve(m.group(1), bindings)
        return val not in free_vars(s)
    if op == "is_total":
        return is_total(_resolve(guard["value"], bindings))
    if op == "structurally_equal":
        a = _resolve(guard["left"], bindings)
        b = _resolve(guard["right"], bindings)
        return normalize(a) == normalize(b)
    if op == "not_equal":
        return _resolve(guard["left"], bindings) != \
            _resolve(guard["right"], bindings)
    return False


def match_rule(rule, node):
    """(bindings or None). Pattern-match `rule` against `node` and
    check every guard. This is the executable-preconditions check:
    applicability is decided by evaluation, not by interpretation."""
    bindings = {}
    if not match_pattern(rule["pattern"], node, bindings):
        return None
    for guard in rule.get("guards", []):
        try:
            if not eval_guard(guard, bindings):
                return None
        except (KeyError, TypeError, AttributeError):
            return None
    return bindings


def apply_rewrite(rewrite, bindings):
    """Build the replacement tree for a rewrite spec."""
    if isinstance(rewrite, str):
        return _resolve(rewrite, bindings)
    if isinstance(rewrite, dict):
        if "op" in rewrite:
            op = rewrite["op"]
            if op == "normalize":
                return normalize(_resolve(rewrite["value"], bindings))
            a = _resolve(rewrite["left"], bindings)
            b = _resolve(rewrite["right"], bindings)
            if op == "const_add":
                return Const(a + b)
            if op == "const_mul":
                return Const(a * b)
            raise ValueError(f"unknown rewrite op: {op}")
        if "node" in rewrite:
            typ = rewrite["node"]
            rank = _NODE_TYPE_RANK[typ]
            fields = {}
            for key, sub in rewrite.items():
                if key == "node":
                    continue
                fields[key] = apply_rewrite(sub, bindings)
            if rank == 0:
                return Const(fields["value"])
            if rank == 1:
                return Var(fields["name"])
            if rank == 2:
                return Add(tuple(fields["terms"]))
            if rank == 3:
                return Mul(tuple(fields["factors"]))
            if rank == 4:
                return Pow(fields["base"], fields["exp"])
            if rank == 5:
                return Deriv(fields["var"], fields["expr"])
            if rank == 6:
                return Let(fields["binding"], fields["value"],
                           fields["body"])
            if rank == 7:
                return IfPos(fields["condition"], fields["positive"],
                             fields["nonpositive"])
            if rank == 8:
                return Call(fields["name"], tuple(fields["args"]))
    raise ValueError(f"bad rewrite spec: {rewrite!r}")


def apply_rule(rule, tree):
    """All results of applying one rule to `tree` (one per site where
    the pattern matches and the guards pass). Possibly []."""
    out = []
    for path, node in preorder_nodes(tree):
        bindings = match_rule(rule, node)
        if bindings is None:
            continue
        out.append(replace_at_path(tree, path,
                                   apply_rewrite(rule["rewrite"], bindings)))
    return out


def apply_move_rules(move_name, tree):
    """All results of applying any of a move's rules to `tree`."""
    out = []
    for rule in MOVE_RULES[move_name]:
        out.extend(apply_rule(rule, tree))
    return out


# ---------------------------------------------------------------- the bank


class SimplifyBank:
    """Family-aware macro bank. Entries are keyed by move name; each
    holds the move's executable JSON rules plus the evidence for it:
    successful applications, failed verification attempts, mean and
    worst-case reduction, held-out verification results. A macro is
    banked only when it qualifies (see qualifies)."""

    def __init__(self, min_programs=2):
        self.min_programs = min_programs
        self.entries = {}
        for name, rules in MOVE_RULES.items():
            self.entries[name] = {
                "name": name,
                "rules": [dict(r) for r in rules],
                "node_types": list(MOVE_NODE_TYPES[name]),
                "successes": 0,
                "failures": 0,
                "programs": set(),
                "families": set(),
                "reductions": [],   # (before_vec, after_vec) pairs
                "held_out": {},     # program_id -> bool
                "banked": False,
            }

    def record_application(self, name, before_vec, after_vec,
                           behavior_ok, scope_ok, family, program_id):
        """Record one application of move `name`. A success is a
        Pareto improvement (after dominates before) with behavior and
        scope preserved. Anything else is a failure (it does not
        count toward banking)."""
        e = self.entries[name]
        if behavior_ok and scope_ok and dominates(after_vec, before_vec):
            e["successes"] += 1
            e["programs"].add(program_id)
            e["families"].add(family)
            e["reductions"].append((before_vec, after_vec))
        else:
            e["failures"] += 1

    def record_held_out(self, name, program_id, ok):
        self.entries[name]["held_out"][program_id] = bool(ok)

    def mean_reduction(self, name):
        """Mean per-metric reduction (before - after) over successful
        applications, keyed by metric name. None with no successes."""
        reds = self.entries[name]["reductions"]
        if not reds:
            return None
        out = {}
        for i, m in enumerate(("N", "L", "B", "D")):
            out[m] = sum(b[i] - a[i] for b, a in reds) / len(reds)
        return out

    def worst_reduction(self, name):
        """Worst (smallest) node-count reduction over successful
        applications. None with no successes."""
        reds = self.entries[name]["reductions"]
        if not reds:
            return None
        return min(b[0] - a[0] for b, a in reds)

    def qualifies(self, name):
        """(ok, reason). All five must hold:
        1. meaningful reduction (a Pareto improvement, recorded);
        2. behavior preserved on every recorded application;
        3. scope preserved on every recorded application;
        4. works on >= min_programs independently generated programs;
        5. passes held-out verification (at least one held-out check,
           all passing)."""
        e = self.entries[name]
        if e["successes"] == 0:
            return False, "no successful application recorded"
        if e["failures"] > 0:
            return False, f"{e['failures']} failed verification attempt(s)"
        if len(e["programs"]) < self.min_programs:
            return False, (f"only {len(e['programs'])} distinct program(s), "
                           f"need {self.min_programs}")
        if not e["held_out"]:
            return False, "no held-out verification recorded"
        if not all(e["held_out"].values()):
            bad = [p for p, ok in e["held_out"].items() if not ok]
            return False, f"held-out verification failed on {bad}"
        return True, None

    def bank(self, name):
        """Bank the macro iff it qualifies. Returns (ok, reason)."""
        ok, why = self.qualifies(name)
        if ok:
            self.entries[name]["banked"] = True
        return ok, why

    def banked_names(self):
        return sorted(n for n, e in self.entries.items() if e["banked"])

    def snapshot(self):
        """JSON-able summary of the bank."""
        out = {}
        for name, e in self.entries.items():
            out[name] = {
                "node_types": e["node_types"],
                "successes": e["successes"],
                "failures": e["failures"],
                "programs": sorted(e["programs"]),
                "families": sorted(e["families"]),
                "mean_reduction": self.mean_reduction(name),
                "worst_reduction": self.worst_reduction(name),
                "held_out": dict(e["held_out"]),
                "banked": e["banked"],
            }
        return out

    def to_json(self):
        """Full bank (rules + evidence) as a JSON string."""
        data = {}
        for name, e in self.entries.items():
            d = dict(e)
            d["programs"] = sorted(e["programs"])
            d["families"] = sorted(e["families"])
            d["reductions"] = [list(map(list, pair))
                               for pair in e["reductions"]]
            data[name] = d
        return json.dumps(data, indent=1, sort_keys=True)
