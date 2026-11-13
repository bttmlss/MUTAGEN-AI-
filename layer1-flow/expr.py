#!/usr/bin/env python3
"""Restart expression layer: tiny algebraic expression trees.

Self-contained (no import from prior run dirs). Semantics mirror the
old stage0_audit expression layer (same tree shapes, same normalize
rules), but the vocabulary is NOT the old task's: expressions here are
built from the clone's own symbols (priority-term symbols such as dc,
ng, lift, dh and weight symbols wh, wg, wl, wd), never from task
variables. In particular there is no fixed cancel vocab: ADD_CANCEL
(see moves.py) builds its pair from the equation's own symbols.

normalize() deliberately does NOT cancel x + (-x) pairs (same as the
old layer): cancellation is COLLECT's job, not normalization's.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Set, Tuple, Union
import os as _os

_NOCACHE = bool(_os.environ.get("MUTAGEN_NOCACHE"))
MAX_NODES = 200
MAX_DEPTH = 20
MAX_EXP = 4

# Pre-allocated single-index path tuples for fast tree traversal
_STEP_TUPLES = tuple((i,) for i in range(512))

# Bitmask flags for O(1) subtree site pruning and validity
MASK_ADD = 1               # Add node
MASK_MUL = 2               # Mul node
MASK_POW = 4               # Pow node
MASK_DERIV = 8             # Deriv node
MASK_EXP_POW = 16          # Pow with exp >= 2 (EXPAND_POW)
MASK_DISTRIBUTE = 32       # Mul with >= 1 Add factor (DISTRIBUTE)
MASK_POW_PROD = 64         # Pow with exp >= 2 and Mul base (POW_PRODUCT)
MASK_POW_POW = 128         # Pow with Pow base and exp*base.exp <= MAX_EXP (POW_POW)
MASK_EXP_SQ = 256          # Pow(Add(2 terms), 2) (EXPAND_SQUARE)
MASK_EXP_PROD = 512        # Mul with >= 2 Add factors (EXPAND_PRODUCT)
MASK_EXP_SQ_PROD = 1024    # Mul with Add factor and Pow(Add(2), 2) factor (EXPAND_SQUARE_PROD)
MASK_SPLIT_COEFF = 2048    # Mul with leading Const factor |n| >= 2 (SPLIT_COEFF)
MASK_INVALID = 4096        # Structurally invalid node anywhere in subtree
MASK_LET = 8192            # Let node (Engine G, coding)
MASK_IFPOS = 16384         # IfPos node (Engine G, coding)
MASK_DIV = 32768           # Div node (Batch 5, 2026-11-13)

_VALID_OK = (True, "")


# ---------------------------------------------------------------- types


@dataclass(frozen=True)
class Const:
    n: int

    def __post_init__(self):
        n = self.n
        object.__setattr__(self, "_h", hash((n,)))
        if not isinstance(n, int) or isinstance(n, bool):
            object.__setattr__(self, "_mask", MASK_INVALID)
            object.__setattr__(self, "_ok", False)

    def __hash__(self):
        return self._h


Const._rank = 0
Const._nc = 1
Const._dp = 1
Const._self_mask = 0
Const._child_mask = 0
Const._mask = 0
Const._norm = True
Const._ok = True


@dataclass(frozen=True)
class Var:
    name: str

    def __post_init__(self):
        nm = self.name
        object.__setattr__(self, "_h", hash((nm,)))
        if not isinstance(nm, str) or not nm:
            object.__setattr__(self, "_mask", MASK_INVALID)
            object.__setattr__(self, "_ok", False)

    def __hash__(self):
        return self._h


Var._rank = 1
Var._nc = 1
Var._dp = 1
Var._self_mask = 0
Var._child_mask = 0
Var._mask = 0
Var._norm = True
Var._ok = True


@dataclass(frozen=True)
class Add:
    terms: tuple

    def __post_init__(self):
        ts = self.terms
        object.__setattr__(self, "_h", hash(("Add", ts)))
        nc = 1
        dp = 0
        cmask = 0
        for t in ts:
            nc += t._nc
            if t._dp > dp:
                dp = t._dp
            cmask |= t._mask
        dp1 = 1 + dp
        smask = 1 if len(ts) >= 2 else (1 | MASK_INVALID)
        mask = cmask | smask
        object.__setattr__(self, "_nc", nc)
        object.__setattr__(self, "_dp", dp1)
        object.__setattr__(self, "_self_mask", smask)
        object.__setattr__(self, "_child_mask", cmask)
        object.__setattr__(self, "_mask", mask)
        object.__setattr__(self, "_ok", (not (mask & MASK_INVALID)) and nc <= MAX_NODES and dp1 <= MAX_DEPTH)

    def __hash__(self):
        return self._h


Add._rank = 2
Add._norm = False


@dataclass(frozen=True)
class Mul:
    factors: tuple

    def __post_init__(self):
        fs = self.factors
        object.__setattr__(self, "_h", hash(("Mul", fs)))
        nc = 1
        dp = 0
        cmask = 0
        n_add = 0
        has_sq = False
        for f in fs:
            nc += f._nc
            if f._dp > dp:
                dp = f._dp
            cmask |= f._mask
            fr = f._rank
            if fr == 2:
                n_add += 1
            elif fr == 4 and (f._self_mask & 256):
                has_sq = True
        dp1 = 1 + dp
        smask = 2 if len(fs) >= 2 else (2 | MASK_INVALID)
        if n_add >= 1:
            smask |= 32
            if n_add >= 2:
                smask |= 512
            if has_sq:
                smask |= 1024
        if fs and fs[0]._rank == 0 and (fs[0].n >= 2 or fs[0].n <= -2):
            smask |= 2048
        mask = cmask | smask
        object.__setattr__(self, "_nc", nc)
        object.__setattr__(self, "_dp", dp1)
        object.__setattr__(self, "_self_mask", smask)
        object.__setattr__(self, "_child_mask", cmask)
        object.__setattr__(self, "_mask", mask)
        object.__setattr__(self, "_ok", (not (mask & MASK_INVALID)) and nc <= MAX_NODES and dp1 <= MAX_DEPTH)

    def __hash__(self):
        return self._h


Mul._rank = 3
Mul._norm = False


@dataclass(frozen=True)
class Pow:
    base: object
    exp: int

    def __post_init__(self):
        b = self.base
        e = self.exp
        object.__setattr__(self, "_h", hash(("Pow", b, e)))
        nc = 1 + b._nc
        dp1 = 1 + b._dp
        object.__setattr__(self, "_nc", nc)
        object.__setattr__(self, "_dp", dp1)
        cmask = b._mask
        smask = 4
        br = b._rank
        if not isinstance(e, int) or isinstance(e, bool) or e < 0 or e > MAX_EXP:
            smask |= MASK_INVALID
        else:
            if e >= 2:
                smask |= 16
                if br == 3:
                    smask |= 64
                elif e == 2 and br == 2 and len(b.terms) == 2:
                    smask |= 256
            if br == 4 and isinstance(b.exp, int) and b.exp * e <= MAX_EXP:
                smask |= 128
        mask = cmask | smask
        object.__setattr__(self, "_self_mask", smask)
        object.__setattr__(self, "_child_mask", cmask)
        object.__setattr__(self, "_mask", mask)
        object.__setattr__(self, "_ok", (not (mask & MASK_INVALID)) and nc <= MAX_NODES and dp1 <= MAX_DEPTH)

    def __hash__(self):
        return self._h


Pow._rank = 4
Pow._norm = False


@dataclass(frozen=True)
class Deriv:
    """d/dvar of expr."""
    var: str
    expr: object

    def __post_init__(self):
        ex = self.expr
        v = self.var
        object.__setattr__(self, "_h", hash(("Deriv", v, ex)))
        nc = 1 + ex._nc
        dp1 = 1 + ex._dp
        object.__setattr__(self, "_nc", nc)
        object.__setattr__(self, "_dp", dp1)
        cmask = ex._mask
        smask = 8 if (isinstance(v, str) and v) else (8 | MASK_INVALID)
        mask = cmask | smask
        object.__setattr__(self, "_self_mask", smask)
        object.__setattr__(self, "_child_mask", cmask)
        object.__setattr__(self, "_mask", mask)
        object.__setattr__(self, "_ok", (not (mask & MASK_INVALID)) and nc <= MAX_NODES and dp1 <= MAX_DEPTH)

    def __hash__(self):
        return self._h


Deriv._rank = 5
Deriv._norm = False


@dataclass(frozen=True)
class Let:
    """let var = val in body. (Engine G, coding.) var is bound in body
    only; val is evaluated in the enclosing scope."""
    var: str
    val: object
    body: object

    def __post_init__(self):
        v = self.var
        vl, bd = self.val, self.body
        object.__setattr__(self, "_h", hash(("Let", v, vl, bd)))
        nc = 1 + vl._nc + bd._nc
        dp1 = 1 + max(vl._dp, bd._dp)
        object.__setattr__(self, "_nc", nc)
        object.__setattr__(self, "_dp", dp1)
        cmask = vl._mask | bd._mask
        smask = MASK_LET if (isinstance(v, str) and v) else (MASK_LET | MASK_INVALID)
        mask = cmask | smask
        object.__setattr__(self, "_self_mask", smask)
        object.__setattr__(self, "_child_mask", cmask)
        object.__setattr__(self, "_mask", mask)
        object.__setattr__(self, "_ok", (not (mask & MASK_INVALID)) and nc <= MAX_NODES and dp1 <= MAX_DEPTH)

    def __hash__(self):
        return self._h


Let._rank = 6
Let._norm = False


@dataclass(frozen=True)
class IfPos:
    """if cond > 0 then then_br else else_br. (Engine G, coding.)"""
    cond: object
    then_br: object
    else_br: object

    def __post_init__(self):
        c, t, e = self.cond, self.then_br, self.else_br
        object.__setattr__(self, "_h", hash(("IfPos", c, t, e)))
        nc = 1 + c._nc + t._nc + e._nc
        dp1 = 1 + max(c._dp, t._dp, e._dp)
        object.__setattr__(self, "_nc", nc)
        object.__setattr__(self, "_dp", dp1)
        cmask = c._mask | t._mask | e._mask
        smask = MASK_IFPOS
        mask = cmask | smask
        object.__setattr__(self, "_self_mask", smask)
        object.__setattr__(self, "_child_mask", cmask)
        object.__setattr__(self, "_mask", mask)
        object.__setattr__(self, "_ok", (not (mask & MASK_INVALID)) and nc <= MAX_NODES and dp1 <= MAX_DEPTH)

    def __hash__(self):
        return self._h


IfPos._rank = 7
IfPos._norm = False


@dataclass(frozen=True)
class Call:
    """Whitelisted scalar builtin call supported by the translator."""
    name: str
    args: tuple

    def __post_init__(self):
        name, args = self.name, self.args
        object.__setattr__(self, "_h", hash(("Call", name, args)))
        nc = 1 + sum(arg._nc for arg in args)
        dp1 = 1 + max((arg._dp for arg in args), default=0)
        object.__setattr__(self, "_nc", nc)
        object.__setattr__(self, "_dp", dp1)
        cmask = 0
        for arg in args:
            cmask |= arg._mask
        arity_ok = ((name in ("float", "round", "exp") and len(args) == 1)
                    or (name in ("min", "max") and len(args) == 2))
        smask = 0 if arity_ok else MASK_INVALID
        object.__setattr__(self, "_self_mask", smask)
        object.__setattr__(self, "_child_mask", cmask)
        object.__setattr__(self, "_mask", cmask | smask)
        object.__setattr__(self, "_ok", (not (cmask & MASK_INVALID))
                           and smask == 0 and nc <= MAX_NODES and dp1 <= MAX_DEPTH)

    def __hash__(self):
        return self._h


Call._rank = 8
Call._norm = False


@dataclass(frozen=True)
class Div:
    """num / den. Exact rational division: Const is int-only, so a
    non-integer quotient stays a Div node (never a float). A literal
    zero denominator is invalid (MASK_INVALID), so a tree containing
    one fails validate() and reads as a kill in the gate, never a
    crash. (Batch 5, 2026-11-13.)"""
    num: object
    den: object

    def __post_init__(self):
        n, d = self.num, self.den
        object.__setattr__(self, "_h", hash(("Div", n, d)))
        nc = 1 + n._nc + d._nc
        dp1 = 1 + max(n._dp, d._dp)
        object.__setattr__(self, "_nc", nc)
        object.__setattr__(self, "_dp", dp1)
        cmask = n._mask | d._mask
        smask = MASK_DIV
        if isinstance(d, Const) and d.n == 0:
            smask |= MASK_INVALID
        mask = cmask | smask
        object.__setattr__(self, "_self_mask", smask)
        object.__setattr__(self, "_child_mask", cmask)
        object.__setattr__(self, "_mask", mask)
        object.__setattr__(self, "_ok", (not (mask & MASK_INVALID)) and nc <= MAX_NODES and dp1 <= MAX_DEPTH)

    def __hash__(self):
        return self._h


Div._rank = 9
Div._norm = False

Expr = Union[Const, Var, Add, Mul, Pow, Deriv, Let, IfPos, Call, Div]

# Small constant pool for common integers
_CONST_POOL = {i: Const(i) for i in range(-32, 65)}
_C0 = _CONST_POOL[0]
_C1 = _CONST_POOL[1]
_CM1 = _CONST_POOL[-1]

_VAR_POOL = {}


def _const(n: int) -> Const:
    c = _CONST_POOL.get(n)
    return c if c is not None else Const(n)


def _var(name: str) -> Var:
    v = _VAR_POOL.get(name)
    if v is None:
        v = _VAR_POOL[name] = Var(name)
    return v


def _rank(e: Expr) -> int:
    return e._rank


@lru_cache(maxsize=1 << 18)
def sort_key(e: Expr):
    return (e._rank, render(e))


@lru_cache(maxsize=1 << 17)
def norm_pow(base: Expr, exp: int) -> Expr:
    """Directly constructs a normalized Pow(base, exp) without an intermediate unnormalized node."""
    b = base if base._norm else _normalize_cached(base)
    if b._rank == 0:
        return _const(b.n ** exp)
    if exp == 1:
        return b
    res = Pow(b, exp)
    object.__setattr__(res, "_norm", True)
    return res


def norm_deriv(var: str, inner_expr: Expr) -> Expr:
    """Directly constructs a normalized Deriv(var, inner_expr)."""
    inner = inner_expr if inner_expr._norm else _normalize_cached(inner_expr)
    if inner._rank == 0:
        return _C0
    if inner._rank == 1:
        return _C1 if inner.name == var else _C0
    res = Deriv(var, inner)
    object.__setattr__(res, "_norm", True)
    return res


@lru_cache(maxsize=1 << 18)
def _norm_mul_tuple(factors_tup: tuple) -> Expr:
    c_prod = 1
    non_const = []
    for f in factors_tup:
        nf = f if f._norm else _normalize_cached(f)
        nr = nf._rank
        if nr == 0:
            c_prod *= nf.n
        elif nr == 3:
            for sf in nf.factors:
                if sf._rank == 0:
                    c_prod *= sf.n
                else:
                    non_const.append(sf)
        else:
            non_const.append(nf)
    if c_prod == 0:
        return _C0
    if len(non_const) > 1:
        non_const.sort(key=sort_key)
    if not non_const:
        return _const(c_prod)
    factors = ((_const(c_prod),) + tuple(non_const)) if c_prod != 1 else tuple(non_const)
    if len(factors) == 1:
        return factors[0]
    res = Mul(factors)
    object.__setattr__(res, "_norm", True)
    return res


def norm_mul(factors_seq) -> Expr:
    """Directly normalizes a sequence of factors (cached when passed as a tuple)."""
    if isinstance(factors_seq, tuple):
        return _norm_mul_tuple(factors_seq)
    return _norm_mul_tuple(tuple(factors_seq))


def norm_add(terms_seq) -> Expr:
    """Directly normalizes an iterable of terms and constructs at most ONE Add object."""
    c_sum = 0
    non_const = []
    for t in terms_seq:
        nt = t if t._norm else _normalize_cached(t)
        nr = nt._rank
        if nr == 0:
            c_sum += nt.n
        elif nr == 2:
            for st in nt.terms:
                if st._rank == 0:
                    c_sum += st.n
                else:
                    non_const.append(st)
        else:
            non_const.append(nt)
    if len(non_const) > 1:
        non_const.sort(key=sort_key)
    terms = ([_const(c_sum)] if c_sum != 0 else []) + non_const
    if not terms:
        return _C0
    if len(terms) == 1:
        return terms[0]
    res = Add(tuple(terms))
    object.__setattr__(res, "_norm", True)
    return res


@lru_cache(maxsize=1 << 18)
def _normalize_cached(e: Expr) -> Expr:
    r = e._rank
    if r <= 1:
        return e
    if r == 8:
        args = tuple(arg if arg._norm else _normalize_cached(arg) for arg in e.args)
        res = e if all(new is old for new, old in zip(args, e.args)) else Call(e.name, args)
        object.__setattr__(res, "_norm", True)
        return res
    if r == 4:
        b = e.base if e.base._norm else _normalize_cached(e.base)
        if b._rank == 0:
            return _const(b.n ** e.exp)
        if e.exp == 1:
            return b
        res = e if (b is e.base) else Pow(b, e.exp)
        object.__setattr__(res, "_norm", True)
        return res
    if r == 5:
        inner = e.expr if e.expr._norm else _normalize_cached(e.expr)
        if inner._rank == 0:
            return _C0
        if inner._rank == 1:
            return _C1 if inner.name == e.var else _C0
        res = e if (inner is e.expr) else Deriv(e.var, inner)
        object.__setattr__(res, "_norm", True)
        return res
    if r == 6:
        # Let: normalize val and body. Do NOT inline (INLINE_LET's job).
        vl = e.val if e.val._norm else _normalize_cached(e.val)
        bd = e.body if e.body._norm else _normalize_cached(e.body)
        res = e if (vl is e.val and bd is e.body) else Let(e.var, vl, bd)
        object.__setattr__(res, "_norm", True)
        return res
    if r == 7:
        # IfPos: normalize all three. Do NOT auto-collapse (BRANCH_FOLD's job).
        c = e.cond if e.cond._norm else _normalize_cached(e.cond)
        t = e.then_br if e.then_br._norm else _normalize_cached(e.then_br)
        el = e.else_br if e.else_br._norm else _normalize_cached(e.else_br)
        res = e if (c is e.cond and t is e.then_br and el is e.else_br) else IfPos(c, t, el)
        object.__setattr__(res, "_norm", True)
        return res
    if r == 9:
        # Div: normalize both sides. Fold Div(a, b) -> Const(a//b) only
        # for an exact integer quotient (never a float). Do NOT fold
        # Div(a, 1) (DIV_ONE's job) and never touch a zero denominator
        # (it stays invalid -> kill).
        n = e.num if e.num._norm else _normalize_cached(e.num)
        d = e.den if e.den._norm else _normalize_cached(e.den)
        if n._rank == 0 and d._rank == 0 and d.n != 0 and n.n % d.n == 0:
            return _const(n.n // d.n)
        res = e if (n is e.num and d is e.den) else Div(n, d)
        object.__setattr__(res, "_norm", True)
        return res
    if r == 3:
        return _norm_mul_tuple(e.factors)
    if r == 2:
        return norm_add(e.terms)
    raise TypeError(f"not an expression: {e!r}")


def normalize(e: Expr) -> Expr:
    """Fold constants, flatten nested same-ops, sort non-const parts."""
    if getattr(e, "_norm", False):
        return e
    return _normalize_cached(e)


normalize.cache_clear = _normalize_cached.cache_clear
normalize.cache_info = _normalize_cached.cache_info


def replace_and_normalize(root: Expr, path: Tuple[int, ...], norm_sub: Expr) -> Expr:
    """Replaces the node at `path` in `root` with `norm_sub` and normalizes
    ancestors bottom-up along `path` without allocating unnormalized intermediate nodes."""
    if not path:
        return norm_sub if norm_sub._norm else _normalize_cached(norm_sub)
    i = path[0]
    r = root._rank
    rest = path[1:]
    if r == 2:
        old_c = root.terms[i]
        new_c = replace_and_normalize(old_c, rest, norm_sub)
        if new_c == old_c and root._norm:
            return root
        terms = list(root.terms)
        terms[i] = new_c
        return norm_add(terms)
    if r == 3:
        old_c = root.factors[i]
        new_c = replace_and_normalize(old_c, rest, norm_sub)
        if new_c == old_c and root._norm:
            return root
        factors = list(root.factors)
        factors[i] = new_c
        return _norm_mul_tuple(tuple(factors))
    if r == 4:
        old_c = root.base
        new_c = replace_and_normalize(old_c, rest, norm_sub)
        if new_c == old_c and root._norm:
            return root
        return norm_pow(new_c, root.exp)
    if r == 5:
        old_c = root.expr
        new_c = replace_and_normalize(old_c, rest, norm_sub)
        if new_c == old_c and root._norm:
            return root
        return norm_deriv(root.var, new_c)
    if r == 6:
        # Let: path[0]==0 -> val, path[0]==1 -> body.
        if i == 0:
            new_c = replace_and_normalize(root.val, rest, norm_sub)
            if new_c == root.val and root._norm:
                return root
            return Let(root.var, new_c, root.body)
        new_c = replace_and_normalize(root.body, rest, norm_sub)
        if new_c == root.body and root._norm:
            return root
        return Let(root.var, root.val, new_c)
    if r == 7:
        # IfPos: path[0]==0 -> cond, 1 -> then_br, 2 -> else_br.
        if i == 0:
            new_c = replace_and_normalize(root.cond, rest, norm_sub)
            if new_c == root.cond and root._norm:
                return root
            return IfPos(new_c, root.then_br, root.else_br)
        if i == 1:
            new_c = replace_and_normalize(root.then_br, rest, norm_sub)
            if new_c == root.then_br and root._norm:
                return root
            return IfPos(root.cond, new_c, root.else_br)
        new_c = replace_and_normalize(root.else_br, rest, norm_sub)
        if new_c == root.else_br and root._norm:
            return root
        return IfPos(root.cond, root.then_br, new_c)
    if r == 8:
        args = list(root.args)
        old_c = args[i]
        new_c = replace_and_normalize(old_c, rest, norm_sub)
        if new_c == old_c and root._norm:
            return root
        args[i] = new_c
        return Call(root.name, tuple(args))
    if r == 9:
        # Div: path[0]==0 -> num, path[0]==1 -> den.
        if i == 0:
            new_c = replace_and_normalize(root.num, rest, norm_sub)
            if new_c == root.num and root._norm:
                return root
            return normalize(Div(new_c, root.den))
        new_c = replace_and_normalize(root.den, rest, norm_sub)
        if new_c == root.den and root._norm:
            return root
        return normalize(Div(root.num, new_c))
    raise ValueError(f"path {path} does not descend into {root!r}")


@lru_cache(maxsize=1 << 17)
def _preorder_rel(root: Expr):
    """Preorder (path, node) pairs with paths RELATIVE to root."""
    out = []
    stack = [((), root)]
    while stack:
        path, node = stack.pop()
        out.append((path, node))
        nr = node._rank
        if nr == 2:
            terms = node.terms
            for i in range(len(terms) - 1, -1, -1):
                step = _STEP_TUPLES[i] if i < 512 else (i,)
                stack.append((step if not path else path + step, terms[i]))
        elif nr == 3:
            factors = node.factors
            for i in range(len(factors) - 1, -1, -1):
                step = _STEP_TUPLES[i] if i < 512 else (i,)
                stack.append((step if not path else path + step, factors[i]))
        elif nr == 4:
            stack.append((_STEP_TUPLES[0] if not path else path + _STEP_TUPLES[0], node.base))
        elif nr == 5:
            stack.append((_STEP_TUPLES[0] if not path else path + _STEP_TUPLES[0], node.expr))
        elif nr == 6:
            # Let: children val (0), body (1).
            stack.append((_STEP_TUPLES[1] if not path else path + _STEP_TUPLES[1], node.body))
            stack.append((_STEP_TUPLES[0] if not path else path + _STEP_TUPLES[0], node.val))
        elif nr == 7:
            # IfPos: children cond (0), then_br (1), else_br (2).
            stack.append((_STEP_TUPLES[2] if not path else path + _STEP_TUPLES[2], node.else_br))
            stack.append((_STEP_TUPLES[1] if not path else path + _STEP_TUPLES[1], node.then_br))
            stack.append((_STEP_TUPLES[0] if not path else path + _STEP_TUPLES[0], node.cond))
        elif nr == 8:
            for i in range(len(node.args) - 1, -1, -1):
                step = _STEP_TUPLES[i] if i < 512 else (i,)
                stack.append((step if not path else path + step, node.args[i]))
        elif nr == 9:
            # Div: children num (0), den (1).
            stack.append((_STEP_TUPLES[1] if not path else path + _STEP_TUPLES[1], node.den))
            stack.append((_STEP_TUPLES[0] if not path else path + _STEP_TUPLES[0], node.num))
    return tuple(out)


@lru_cache(maxsize=1 << 17)
def _nodes_with_mask(root: Expr, req_mask: int):
    """Returns all (path, node) in preorder where (node._self_mask & req_mask) != 0.
    Uses node._mask and node._child_mask to prune entire subtrees in O(1) and
    reuses cached subtree results."""
    if not (root._mask & req_mask):
        return ()
    if not (root._child_mask & req_mask):
        return (((), root),) if (root._self_mask & req_mask) else ()
    out = [((), root)] if (root._self_mask & req_mask) else []
    nr = root._rank
    if nr == 2 or nr == 3:
        children = root.terms if nr == 2 else root.factors
        for i, c in enumerate(children):
            if c._mask & req_mask:
                step = _STEP_TUPLES[i] if i < 512 else (i,)
                if not (c._child_mask & req_mask):
                    out.append((step, c))
                else:
                    for p, n in _nodes_with_mask(c, req_mask):
                        out.append((step + p if p else step, n))
    elif nr == 6:
        # Let: children val (0), body (1).
        for i, c in enumerate((root.val, root.body)):
            if c._mask & req_mask:
                step = _STEP_TUPLES[i]
                if not (c._child_mask & req_mask):
                    out.append((step, c))
                else:
                    for p, n in _nodes_with_mask(c, req_mask):
                        out.append((step + p if p else step, n))
    elif nr == 7:
        # IfPos: children cond (0), then_br (1), else_br (2).
        for i, c in enumerate((root.cond, root.then_br, root.else_br)):
            if c._mask & req_mask:
                step = _STEP_TUPLES[i]
                if not (c._child_mask & req_mask):
                    out.append((step, c))
                else:
                    for p, n in _nodes_with_mask(c, req_mask):
                        out.append((step + p if p else step, n))
    elif nr == 8:
        for i, c in enumerate(root.args):
            if c._mask & req_mask:
                step = _STEP_TUPLES[i]
                if not (c._child_mask & req_mask):
                    out.append((step, c))
                else:
                    for p, n in _nodes_with_mask(c, req_mask):
                        out.append((step + p if p else step, n))
    elif nr == 9:
        # Div: children num (0), den (1).
        for i, c in enumerate((root.num, root.den)):
            if c._mask & req_mask:
                step = _STEP_TUPLES[i]
                if not (c._child_mask & req_mask):
                    out.append((step, c))
                else:
                    for p, n in _nodes_with_mask(c, req_mask):
                        out.append((step + p if p else step, n))
    else:
        c = root.base if nr == 4 else root.expr
        if c._mask & req_mask:
            step = _STEP_TUPLES[0]
            if not (c._child_mask & req_mask):
                out.append((step, c))
            else:
                for p, n in _nodes_with_mask(c, req_mask):
                    out.append((step + p if p else step, n))
    return tuple(out)


def preorder_nodes(root: Expr, path: Tuple[int, ...] = ()):
    """[(path, node)] in preorder."""
    rel = _preorder_rel(root)
    if not path:
        return list(rel)
    return [(path + p, n) for p, n in rel]


def replace_at_path(root: Expr, path: Tuple[int, ...], new_sub: Expr) -> Expr:
    if not path:
        return new_sub
    i = path[0]
    r = root._rank
    rest = path[1:]
    if r == 2:
        terms = list(root.terms)
        terms[i] = replace_at_path(terms[i], rest, new_sub)
        return Add(tuple(terms))
    if r == 3:
        factors = list(root.factors)
        factors[i] = replace_at_path(factors[i], rest, new_sub)
        return Mul(tuple(factors))
    if r == 4:
        return Pow(replace_at_path(root.base, rest, new_sub), root.exp)
    if r == 5:
        return Deriv(root.var, replace_at_path(root.expr, rest, new_sub))
    if r == 6:
        if i == 0:
            return Let(root.var, replace_at_path(root.val, rest, new_sub), root.body)
        return Let(root.var, root.val, replace_at_path(root.body, rest, new_sub))
    if r == 7:
        if i == 0:
            return IfPos(replace_at_path(root.cond, rest, new_sub), root.then_br, root.else_br)
        if i == 1:
            return IfPos(root.cond, replace_at_path(root.then_br, rest, new_sub), root.else_br)
        return IfPos(root.cond, root.then_br, replace_at_path(root.else_br, rest, new_sub))
    if r == 8:
        args = list(root.args)
        args[i] = replace_at_path(args[i], rest, new_sub)
        return Call(root.name, tuple(args))
    if r == 9:
        if i == 0:
            return Div(replace_at_path(root.num, rest, new_sub), root.den)
        return Div(root.num, replace_at_path(root.den, rest, new_sub))
    raise ValueError(f"path {path} does not descend into {root!r}")


def node_count(e: Expr) -> int:
    try:
        return e._nc
    except AttributeError:
        raise TypeError(f"not an expression: {e!r}")


def depth(e: Expr) -> int:
    try:
        return e._dp
    except AttributeError:
        raise TypeError(f"not an expression: {e!r}")


@lru_cache(maxsize=1 << 17)
def _symbols_frozenset(e: Expr) -> frozenset:
    r = getattr(e, "_rank", -1)
    if r == 0:
        return frozenset()
    if r == 1:
        return frozenset((e.name,))
    if r == 2:
        out = set()
        for t in e.terms:
            out |= _symbols_frozenset(t)
        return frozenset(out)
    if r == 3:
        out = set()
        for f in e.factors:
            out |= _symbols_frozenset(f)
        return frozenset(out)
    if r == 4:
        return _symbols_frozenset(e.base)
    if r == 5:
        return _symbols_frozenset(e.expr) | {e.var}
    if r == 6:
        # Let: var is bound in body, so it is NOT free there. It IS free
        # in val (val is evaluated in the enclosing scope).
        return _symbols_frozenset(e.val) | (_symbols_frozenset(e.body) - {e.var})
    if r == 7:
        return (_symbols_frozenset(e.cond) | _symbols_frozenset(e.then_br)
                | _symbols_frozenset(e.else_br))
    if r == 8:
        out = set()
        for arg in e.args:
            out |= _symbols_frozenset(arg)
        return frozenset(out)
    if r == 9:
        return _symbols_frozenset(e.num) | _symbols_frozenset(e.den)
    raise TypeError(f"not an expression: {e!r}")


def symbols_of(e: Expr) -> Set[str]:
    return set(_symbols_frozenset(e))


def has_vars(e: Expr) -> bool:
    return bool(_symbols_frozenset(e))


def validate(e: Expr) -> Tuple[bool, str]:
    """O(1) validate using precomputed _ok bit on valid expressions."""
    if not _NOCACHE and getattr(e, "_ok", False):
        return _VALID_OK
    return _validate_uncached(e)


def _validate_uncached(e: Expr) -> Tuple[bool, str]:
    """Well-formedness check used by the kill detector."""
    try:
        if e._dp > MAX_DEPTH:
            return False, "expression too deep"
        if e._nc > MAX_NODES:
            return False, "expression too large"
        r = e._rank
        if r == 0:
            if not isinstance(e.n, int) or isinstance(e.n, bool):
                return False, "Const holds a non-integer"
            return True, ""
        if r == 1:
            if not isinstance(e.name, str) or not e.name:
                return False, "Var holds an empty name"
            return True, ""
        if r == 2:
            if len(e.terms) < 2:
                return False, "Add holds fewer than 2 terms"
            for t in e.terms:
                ok, why = validate(t)
                if not ok:
                    return False, why
            return True, ""
        if r == 3:
            if len(e.factors) < 2:
                return False, "Mul holds fewer than 2 factors"
            for f in e.factors:
                ok, why = validate(f)
                if not ok:
                    return False, why
            return True, ""
        if r == 4:
            if not isinstance(e.exp, int) or e.exp < 0 or e.exp > MAX_EXP:
                return False, "Pow exponent out of range"
            return validate(e.base)
        if r == 5:
            if not isinstance(e.var, str) or not e.var:
                return False, "Deriv holds an empty variable"
            return validate(e.expr)
        if r == 6:
            if not isinstance(e.var, str) or not e.var:
                return False, "Let holds an empty variable"
            ok, why = validate(e.val)
            if not ok:
                return False, why
            return validate(e.body)
        if r == 7:
            for ch in (e.cond, e.then_br, e.else_br):
                ok, why = validate(ch)
                if not ok:
                    return False, why
            return True, ""
        if r == 8:
            arity_ok = ((e.name in ("float", "round", "exp") and len(e.args) == 1)
                        or (e.name in ("min", "max") and len(e.args) == 2))
            if not arity_ok:
                return False, "unsupported Call function"
            for arg in e.args:
                ok, why = validate(arg)
                if not ok:
                    return False, why
            return True, ""
        if r == 9:
            if isinstance(e.den, Const) and e.den.n == 0:
                return False, "division by zero"
            ok, why = validate(e.num)
            if not ok:
                return False, why
            return validate(e.den)
        return False, f"unknown node type {type(e)!r}"
    except Exception as exc:
        return False, f"validation raised {exc!r}"


# ---------------------------------------------------------------- render


@lru_cache(maxsize=1 << 18)
def render(e: Expr) -> str:
    r = getattr(e, "_rank", -1)
    if r == 0:
        return str(e.n)
    if r == 1:
        return e.name
    if r == 4:
        b = render(e.base)
        if e.base._rank in (2, 3):
            b = f"({b})"
        return f"{b}^{e.exp}"
    if r == 5:
        inner = render(e.expr)
        if e.expr._rank in (2, 3):
            inner = f"({inner})"
        return f"d/d{e.var}({inner})"
    if r == 6:
        return f"let {e.var} = {render(e.val)} in {render(e.body)}"
    if r == 7:
        return (f"if {render(e.cond)} > 0 then {render(e.then_br)} "
                f"else {render(e.else_br)}")
    if r == 8:
        return f"{e.name}({', '.join(render(arg) for arg in e.args)})"
    if r == 9:
        n = render(e.num)
        d = render(e.den)
        if e.num._rank in (2, 3, 9):
            n = f"({n})"
        if e.den._rank in (2, 3, 9):
            d = f"({d})"
        return f"{n}/{d}"
    if r == 3:
        return "*".join(
            f"({render(f)})" if f._rank == 2 else render(f)
            for f in e.factors
        )
    if r == 2:
        parts: List[str] = []
        for t in e.terms:
            s = render(t)
            tr = t._rank
            if tr == 3 and t.factors and t.factors[0]._rank == 0 and t.factors[0].n == -1:
                rest = "*".join(f"({render(f)})" if f._rank == 2 else render(f)
                                for f in t.factors[1:])
                parts.append(f"-{rest}")
            elif tr == 0 and t.n < 0:
                parts.append(f"-{abs(t.n)}")
            else:
                parts.append(s)
        out = parts[0]
        for p in parts[1:]:
            if p.startswith("-"):
                out += f" - {p[1:]}"
            else:
                out += f" + {p}"
        return out
    raise TypeError(f"not an expression: {e!r}")


# ---------------------------------------------------------------- helpers


def V(name: str) -> Var:
    return _var(name)


def C(n: int) -> Const:
    return _const(n)


@lru_cache(maxsize=1 << 18)
def split_term(t: Expr) -> Tuple[int, tuple]:
    """(coefficient, monomial factors) of one Add term."""
    r = t._rank
    if r == 0:
        return (t.n, ())
    if r == 3:
        fs = t.factors
        if fs and fs[0]._rank == 0:
            return (fs[0].n, fs[1:])
        return (1, fs)
    return (1, (t,))


@lru_cache(maxsize=1 << 17)
def _factor_tokens_tuple(t: Expr) -> Tuple[Expr, ...]:
    c, mon = split_term(t)
    toks: List[Expr] = []
    if c < 0:
        toks.append(_CM1)
    if abs(c) > 1:
        toks.append(_const(abs(c)))
    toks.extend(mon)
    return tuple(toks)


def factor_tokens_of_term(t: Expr) -> List[Expr]:
    return list(_factor_tokens_tuple(t))


# ---------------------------------------------------------------- substitution


def substitute(e: Expr, var: str, val: Expr) -> Expr:
    """Replace all FREE occurrences of Var(var) in e with val, respecting
    Let shadowing (do not substitute inside a nested Let that rebinds var).
    Used by differentiate (through Let) and by INLINE_LET."""
    r = e._rank
    if r == 0:
        return e
    if r == 1:
        return val if e.name == var else e
    if r == 2:
        return normalize(Add(tuple(substitute(t, var, val) for t in e.terms)))
    if r == 3:
        return normalize(Mul(tuple(substitute(f, var, val) for f in e.factors)))
    if r == 4:
        return normalize(Pow(substitute(e.base, var, val), e.exp))
    if r == 5:
        return normalize(Deriv(e.var, substitute(e.expr, var, val)))
    if r == 6:
        # Let(var2, val2, body2): val2 is evaluated in the enclosing scope
        # (so substitute there); body2 is shadowed if var2 == var.
        new_val = substitute(e.val, var, val)
        if e.var == var:
            return Let(e.var, new_val, e.body)
        return Let(e.var, new_val, substitute(e.body, var, val))
    if r == 7:
        return normalize(IfPos(substitute(e.cond, var, val),
                               substitute(e.then_br, var, val),
                               substitute(e.else_br, var, val)))
    if r == 8:
        return normalize(Call(e.name, tuple(substitute(arg, var, val) for arg in e.args)))
    if r == 9:
        return normalize(Div(substitute(e.num, var, val), substitute(e.den, var, val)))
    raise TypeError(f"not an expression: {e!r}")
def differentiate(e: Expr, var: str) -> Expr:
    """Symbolic d/dvar of a polynomial expression (Const/Var/Add/Mul/Pow/Deriv)."""
    r = e._rank
    if r == 0:
        return _C0
    if r == 1:
        return _C1 if e.name == var else _C0
    if r == 2:
        return norm_add([differentiate(t, var) for t in e.terms])
    if r == 3:
        terms = []
        for i, f in enumerate(e.factors):
            df = differentiate(f, var)
            if df._rank == 0 and df.n == 0:
                continue
            others = [e.factors[j] for j in range(len(e.factors)) if j != i]
            terms.append(norm_mul([df] + others))
        if not terms:
            return _C0
        return norm_add(terms)
    if r == 4:
        dbase = differentiate(e.base, var)
        if dbase._rank == 0 and dbase.n == 0:
            return _C0
        if e.exp == 0:
            return _C0
        coeff = _const(e.exp)
        if e.exp - 1 <= 1:
            power = e.base
        else:
            power = Pow(e.base, e.exp - 1)
        return norm_mul((coeff, power, dbase))
    if r == 5:
        return Deriv(e.var, differentiate(e.expr, var))
    if r == 6:
        # Let(var, val, body): the value is body with var replaced by val,
        # so differentiate the substituted body (this applies the chain
        # rule through val). val cannot refer to var (not recursive).
        return differentiate(substitute(e.body, e.var, e.val), var)
    if r == 7:
        # IfPos: the guard is not differentiated; differentiate the branches.
        return IfPos(e.cond, differentiate(e.then_br, var), differentiate(e.else_br, var))
    if r == 8:
        # Call: whitelisted scalar builtins.
        #  float(a): numerically the identity, so d/dv = da/dv.
        #  round(a): piecewise constant, so 0 wherever it is defined.
        #  min/max: piecewise; follow the branch the builtin selects, with
        #  Python's tie rule (min/max return the first arg unless the
        #  second strictly wins). IfPos(c, t, e) takes t when c > 0.
        n, args = e.name, e.args
        if n == "float":
            return differentiate(args[0], var)
        if n == "round":
            return _C0
        if n == "exp":
            # Chain rule: d/dv exp(a) = exp(a) * da/dv.
            da = differentiate(args[0], var)
            if da._rank == 0 and da.n == 0:
                return _C0
            return norm_mul((Call("exp", (args[0],)), da))
        a, b = args
        da, db = differentiate(a, var), differentiate(b, var)
        if n == "min":      # b only when a > b
            return IfPos(norm_add([a, norm_mul([_CM1, b])]), db, da)
        if n == "max":      # b only when b > a
            return IfPos(norm_add([b, norm_mul([_CM1, a])]), db, da)
    if r == 9:
        # Quotient rule: d/dv (a/b) = (a'b - a*b') / b^2. Exact:
        # the numerator is built with norm_add/norm_mul and the
        # denominator is Pow(b, 2); no floats anywhere. (Batch 5.)
        a, b = e.num, e.den
        da, db = differentiate(a, var), differentiate(b, var)
        if da._rank == 0 and da.n == 0 and db._rank == 0 and db.n == 0:
            return _C0
        num = norm_add([norm_mul([da, b]), norm_mul([_CM1, norm_mul([a, db])])])
        if num._rank == 0:
            return _C0
        return normalize(Div(num, Pow(b, 2)))
    raise TypeError(f"cannot differentiate: {e!r}")
