#!/usr/bin/env python3
"""code_bloat: the bloated-program generator for Coding D.

Takes a valid (clean) program and introduces semantics-preserving
complexity — the raw material Coding D has to simplify. Every bloat
is built with the RAW dataclass constructors, deliberately NOT
normalized: normalize() would fold Add(Const,Const) and Add(x,0) on
sight, and those unfolded sites are exactly what CONSTANT_FOLD and
IDENTITY_REDUCE need to find. The clean programs themselves ARE
normalized, so the bloat is the only source of unfolded sites.

Every bloat preserves behavior and scope (verified with behavior_ok +
scope_ok after each application; a failure is a generator bug and
raises). The engine is never given the clean original or the inverse
transformation — otherwise the experiment would test whether it can
reverse the generator, not whether it can discover simplifications.

Bloat transformations (one function each):
  duplicate_binding       P -> Let(u, S, P); u fresh and unused, S a
                          copy of a subexpression of P. S appears
                          twice; REMOVE_UNUSED can remove the Let.
  identity_op             S -> Add(S, 0) or Mul(S, 1). IDENTITY_REDUCE
                          site (and a CONSTANT_FOLD site when S is a
                          Const).
  const_split             Const(n) -> Add(Const(a), Const(b)) with
                          a+b=n (or a Mul pair when n is composite).
                          CONSTANT_FOLD site. This is the bloat the
                          CONSTANT_FOLD caveat requires: without it,
                          a normalized tree has no unfolded constant
                          expression for the move to fold.
  redundant_branch        S -> IfPos(x, S, S). Both branches identical:
                          BRANCH_FOLD site, and S appears twice (a
                          CSE opportunity).
  repeat_expression       S -> IfPos(Add(x, 0), S, S). As redundant_
                          branch, but the condition is itself bloated
                          (an IDENTITY_REDUCE site in the guard).
  nested_binding          S -> Let(u, S, Let(v, Var(u), Var(v))).
                          Two nested Lets; INLINE_LET sites.
  unnecessary_intermediate
                          S -> Let(u, S, Var(u)). A single-use
                          intermediate; INLINE_LET site.
  branch_duplication      Pick an IfPos; apply identity_op to a
                          subexpression in EACH branch, so both
                          branches carry the same bloat.

Families (a family = a bloat recipe). Training families use random
choice from their list; held-out families use a fixed sequence the
training families never produce, and are reserved entirely for
held-out testing.
"""
import random
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from expr import (Add, Const, IfPos, Let, Mul, Pow, Var, node_count,
                  normalize, preorder_nodes, replace_at_path)
from code_eval import behavior_ok, scope_ok
from code_simplify_moves import all_var_names, fresh_var_name

# ---------------------------------------------------------------- clean programs


def clean_programs():
    """Known-valid original programs, normalized. Keys are names."""
    x, y, a, b, c, z = (Var("x"), Var("y"), Var("a"), Var("b"),
                        Var("c"), Var("z"))
    progs = {
        # (x+2)*3
        "C1": Mul((Add((x, Const(2))), Const(3))),
        # (x+y)*(x+y) — a repeated subexpression
        "C2": Mul((Add((x, y)), Add((x, y)))),
        # let a = x+1 in a*a + a
        "C3": Let("a", Add((x, Const(1))),
                  Add((Mul((Var("a"), Var("a"))), Var("a")))),
        # if x>0 then a+b else a-b
        "C4": IfPos(x, Add((a, b)),
                    Add((a, Mul((Const(-1), b))))),
        # (x+1)^2 + 2*(x+1) — Add(x,1) appears twice
        "C5": Add((Pow(Add((x, Const(1))), 2),
                   Mul((Const(2), Add((x, Const(1))))))),
        # let f = x+2 in f*3 + f
        "C6": Let("f", Add((x, Const(2))),
                  Add((Mul((Var("f"), Const(3))), Var("f")))),
        # a*x + a*y + z — a common factor
        "C7": Add((Mul((a, x)), Mul((a, y)), z)),
        # (x+2)*(y+3) + (x+2) — Add(x,2) appears twice, one in a Mul
        "C8": Add((Mul((Add((x, Const(2))), Add((y, Const(3))))),
                   Add((x, Const(2))))),
    }
    return {name: normalize(tree) for name, tree in progs.items()}


# ---------------------------------------------------------------- site helpers


def _random_subexpr(tree, rng, min_nodes=1):
    """A random (path, node) with node_count >= min_nodes, or None."""
    cands = [(p, n) for p, n in preorder_nodes(tree)
             if node_count(n) >= min_nodes]
    if not cands:
        return None
    return rng.choice(cands)


def _wrap_identity(node, rng):
    """Wrap one node in an identity operation (raw, unnormalized):
    Add(node, 0) or Mul(node, 1), chosen at random."""
    if rng.random() < 0.5:
        return Add((node, Const(0)))
    return Mul((node, Const(1)))


def _fresh_u(tree, rng):
    """A fresh bloat-binding name (u0, u1, ...) not used anywhere in
    the tree. Distinct from CSE's t-names so bloat Lets and CSE Lets
    never collide."""
    used = all_var_names(tree)
    return fresh_var_name(used, base="u")


# ---------------------------------------------------------------- bloats


def identity_op(tree, rng):
    """S -> Add(S,0) or Mul(S,1) for a random subexpression S."""
    site = _random_subexpr(tree, rng, min_nodes=1)
    if site is None:
        return None
    path, node = site
    return replace_at_path(tree, path, _wrap_identity(node, rng))


def const_split(tree, rng):
    """Const(n) -> Add(Const(a),Const(b)) with a+b=n (or a Mul pair
    when n is composite and the rng picks it)."""
    consts = [(p, n) for p, n in preorder_nodes(tree) if n._rank == 0]
    if not consts:
        return None
    path, node = rng.choice(consts)
    n = node.n
    if rng.random() < 0.3 and abs(n) >= 4:
        # A multiplicative split, when n has a nontrivial factor pair.
        pairs = [(d, n // d) for d in range(2, abs(n))
                 if n % d == 0]
        if pairs:
            d, q = rng.choice(pairs)
            return replace_at_path(tree, path, Mul((Const(d), Const(q))))
    if n >= 2:
        a = rng.randint(1, n - 1)
    elif n <= -2:
        a = rng.randint(n + 1, -1)
    elif n == 0:
        a = 1
    elif n == 1:
        a = 2
    else:  # n == -1
        a = -2
    return replace_at_path(tree, path, Add((Const(a), Const(n - a))))


def redundant_branch(tree, rng):
    """S -> IfPos(x, S, S) for a random subexpression S."""
    site = _random_subexpr(tree, rng, min_nodes=1)
    if site is None:
        return None
    path, node = site
    return replace_at_path(tree, path, IfPos(Var("x"), node, node))


def repeat_expression(tree, rng):
    """S -> IfPos(Add(x,0), S, S): S duplicated, and the guard is
    itself bloated with an identity operation."""
    site = _random_subexpr(tree, rng, min_nodes=1)
    if site is None:
        return None
    path, node = site
    cond = Add((Var("x"), Const(0)))
    return replace_at_path(tree, path, IfPos(cond, node, node))


def duplicate_binding(tree, rng):
    """P -> Let(u, S, P): u fresh and unused, S a copy of a
    subexpression of P. S appears twice; the Let is removable."""
    site = _random_subexpr(tree, rng, min_nodes=2)
    if site is None:
        return None
    _, node = site
    u = _fresh_u(tree, rng)
    return Let(u, node, tree)


def dup_let_value(tree, rng):
    """Wrap a Let node in a second Let with the SAME value:
    Let(x, e, b) -> Let(u, e, Let(x, e, b)), u fresh and unused.
    This creates the DEDUP_LET pattern (two nested Lets with
    identical values) and an unused binding. It is the counterpart
    of const_split: just as CONSTANT_FOLD needs the generator to
    produce unfolded constant expressions, DEDUP_LET needs the
    generator to produce a duplicated Let value — no other bloat
    creates that pattern reliably. None when the tree has no Let."""
    lets = [(p, n) for p, n in preorder_nodes(tree) if n._rank == 6]
    if not lets:
        return None
    path, node = rng.choice(lets)
    u = _fresh_u(tree, rng)
    return replace_at_path(tree, path, Let(u, node.val, node))


def nested_binding(tree, rng):
    """S -> Let(u, S, Let(v, Var(u), Var(v))): two nested Lets."""
    site = _random_subexpr(tree, rng, min_nodes=2)
    if site is None:
        return None
    path, node = site
    u = _fresh_u(tree, rng)
    v = fresh_var_name(all_var_names(tree) | {u}, base="u")
    inner = Let(v, Var(u), Var(v))
    return replace_at_path(tree, path, Let(u, node, inner))


def unnecessary_intermediate(tree, rng):
    """S -> Let(u, S, Var(u)): a single-use intermediate."""
    site = _random_subexpr(tree, rng, min_nodes=2)
    if site is None:
        return None
    path, node = site
    u = _fresh_u(tree, rng)
    return replace_at_path(tree, path, Let(u, node, Var(u)))


def branch_duplication(tree, rng):
    """Pick an IfPos; apply identity_op to a subexpression in EACH
    branch, so both branches carry the same bloat. None when the
    tree has no IfPos."""
    sites = [(p, n) for p, n in preorder_nodes(tree) if n._rank == 7]
    if not sites:
        return None
    path, node = rng.choice(sites)
    new_then = _bloat_sub(node.then_br, rng)
    new_else = _bloat_sub(node.else_br, rng)
    if new_then is None or new_else is None:
        return None
    return replace_at_path(tree, path,
                           IfPos(node.cond, new_then, new_else))


def _bloat_sub(subtree, rng):
    """identity_op applied inside one subtree (used by
    branch_duplication). Returns the new subtree or None."""
    site = _random_subexpr(subtree, rng, min_nodes=1)
    if site is None:
        return None
    path, node = site
    return replace_at_path(subtree, path, _wrap_identity(node, rng))


BLOAT_FNS = {
    "duplicate_binding": duplicate_binding,
    "dup_let_value": dup_let_value,
    "identity_op": identity_op,
    "const_split": const_split,
    "redundant_branch": redundant_branch,
    "repeat_expression": repeat_expression,
    "nested_binding": nested_binding,
    "unnecessary_intermediate": unnecessary_intermediate,
    "branch_duplication": branch_duplication,
}

# A family is {"bloats": [...], "count": n, "mode": "random"|"sequence"}.
# Training families pick `count` bloats at random from their list.
# Held-out families apply a fixed sequence the training families
# never produce, and are reserved entirely for held-out testing.
FAMILIES = {
    "identity": {"bloats": ["identity_op", "const_split"],
                 "count": 2, "mode": "random"},
    "branch": {"bloats": ["redundant_branch", "repeat_expression",
                          "branch_duplication"],
               "count": 2, "mode": "random"},
    # Fixed sequence (not random): the binding moves need their sites
    # produced reliably — duplicate_binding makes the unused Let
    # REMOVE_UNUSED needs, and dup_let_value makes the duplicated
    # Let value DEDUP_LET needs. Random choice with count=2 from a
    # 3-way pool missed duplicate_binding too often, so those two
    # moves never fired in the experiment.
    "binding": {"bloats": ["duplicate_binding", "dup_let_value",
                           "nested_binding"],
                "count": 3, "mode": "sequence"},
    "mixed": {"bloats": list(BLOAT_FNS), "count": 3, "mode": "random"},
}
HELD_OUT_FAMILIES = {
    # Deep Let nesting (three nested_bindings in a row) — a pattern
    # no training family produces.
    "heldout_deep_nest": {"bloats": ["nested_binding", "nested_binding",
                                     "nested_binding"],
                          "count": 3, "mode": "sequence"},
    # Constant splits inside redundant branches.
    "heldout_const_branch": {"bloats": ["const_split", "redundant_branch",
                                        "branch_duplication"],
                             "count": 3, "mode": "sequence"},
    # Unused bindings and duplicated Let values — the only held-out
    # family that exercises REMOVE_UNUSED and DEDUP_LET.
    "heldout_unused": {"bloats": ["duplicate_binding", "dup_let_value"],
                       "count": 2, "mode": "sequence"},
}
ALL_FAMILIES = dict(FAMILIES)
ALL_FAMILIES.update(HELD_OUT_FAMILIES)


def bloat(program, rng, family, count=None):
    """Apply one family's recipe to `program`, deterministically
    given `rng`. Verifies behavior_ok + scope_ok against the original
    after each application; raises RuntimeError on failure (a
    generator bug, not an engine result). Returns the bloated tree."""
    spec = ALL_FAMILIES.get(family)
    if spec is None:
        raise ValueError(f"unknown family: {family}")
    if spec["mode"] == "sequence":
        names = list(spec["bloats"])
    else:
        n = spec["count"] if count is None else count
        names = [rng.choice(spec["bloats"]) for _ in range(n)]
    cur = program
    for name in names:
        fn = BLOAT_FNS[name]
        nxt = fn(cur, rng)
        if nxt is None:
            # The chosen bloat does not apply here (e.g.
            # branch_duplication on a program with no IfPos). Retry
            # with other bloats from the family so the slot is not
            # wasted and the challenge is actually bloated.
            for _ in range(8):
                alt = rng.choice(spec["bloats"])
                nxt = BLOAT_FNS[alt](cur, rng)
                if nxt is not None:
                    name = alt
                    break
            if nxt is None:
                continue
        ok, why = behavior_ok(program, nxt)
        if not ok:
            raise RuntimeError(f"bloat {name} broke behavior in "
                               f"family {family}: {why}")
        ok, why = scope_ok(nxt)
        if not ok:
            raise RuntimeError(f"bloat {name} broke scope in family "
                               f"{family}: {why}")
        cur = nxt
    return cur


def generate_challenge(clean_name, family, seed):
    """(bloated, clean) for one challenge: the clean program named
    `clean_name`, bloated by `family` with the given seed. The
    bloated program is what the engine sees; the clean original is
    recorded for verification only and never handed to the engine."""
    clean = clean_programs()[clean_name]
    rng = random.Random(seed)
    return bloat(clean, rng, family), clean
