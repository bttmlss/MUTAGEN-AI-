#!/usr/bin/env python3
"""phys_grade: a number among gate-passers that the gate does not force.

WHY THIS FILE EXISTS
evaluate_phys (run_engine_p.py) is saturated by construction: gate-pass
implies pass_rate = dim_ok = deriv_resolved = 1.0, so phys_score is
exactly 1.0 for every passer. phys_abc_tournament.py then ranks passers
by size / sequence length, which is not physics. This file adds what is
missing, without touching either of those files and without rescaling
phys_score (it never reads phys_score to build the grade).

TWO NEW THINGS

1. A NUMERIC check the engine does not have. Every variable gets a
   concrete value consistent with its dimension: value = magnitude *
   M0^m * L0^l * T0^t for dimension (m, l, t), where the per-variable
   magnitudes are all different (x0, x, s, d are all lengths but are
   different numbers) and (M0, L0, T0) are not 1. The ORIGINAL probe
   expression and the FINAL expression after the sequence are both
   evaluated at 3 such points and must agree to rel 1e-9. Derivatives
   in the original probe are evaluated by exact symbolic differentiation
   written here, not by the engine's DERIV_EXPAND move, so a wrong
   derivative rewrite is caught instead of trusted. The final value is
   also re-evaluated with the unit scales set to 1 and must scale by
   exactly M0^m L0^l T0^t of the probe's expected dimension (a numeric
   unit check, on top of dimension_of from the engine).

2. A GRADE, a vector compared lexicographically, higher is better:
       (numeric_probes, -dup_terms, -dup_factors, removed_nodes)
   numeric_probes  probes (0..7) where value AND dimension both survive
   dup_terms       summed over the 7 final trees: terms inside an Add
                   that repeat another term up to its coefficient
                   (v0*t + v0*t) i.e. uncollected like terms
   dup_factors     summed over the 7 final trees: factors inside a Mul
                   that repeat another factor's base (a*t*t, t*t^2,
                   m*v0*v0), i.e. powers left uncollected
   removed_nodes   summed (probe nodes - final nodes), credited only on
                   probes whose value and dimension survived
   Sequence length is NOT in the grade.

HONEST LIMITS
 - removed_nodes equals (const - N) on probes where numerics hold, so
   once all 7 probes agree it is the same information as the size N the
   tournament already uses. It is last in the vector for that reason; it
   only adds something when a numeric failure zeroes a probe's credit.
 - dup_terms / dup_factors measure how well the equation is simplified
   to canonical form. That is what the engine's moves can change. They
   do not measure new physical content.
 - The grade is None when the gate fails. A non-passer is not ranked.
 - If the top grade is shared, pick_winner reports a tie. It does not
   invent a winner. If nothing passes it reports stalled.
"""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from expr import Add, Const, Mul, Pow, node_count, preorder_nodes, split_term
from phys_abc_tournament import _final_states
from run_engine_p import DIM, PHYS_ORDER, evaluate_phys

REL_TOL = 1e-9
ABS_TOL = 1e-12

# (mass unit, length unit, time unit) per sample point. None equal to 1.
UNIT_SCALES = ((2.5, 1.7, 0.6), (0.8, 3.1, 1.9), (1.4, 0.55, 2.3))


class _Unsupported(Exception):
    """Node kind the physics layer cannot evaluate (Let/IfPos/Call...)."""


# ------------------------------------------------------------ evaluation


def _diff(e, var):
    """Exact symbolic d/dvar. Returns a raw (unnormalised) expression."""
    r = e._rank
    if r == 0:
        return Const(0)
    if r == 1:
        return Const(1 if e.name == var else 0)
    if r == 2:
        return Add(tuple(_diff(t, var) for t in e.terms))
    if r == 3:  # product rule
        out = []
        for i in range(len(e.factors)):
            fs = list(e.factors)
            fs[i] = _diff(fs[i], var)
            out.append(Mul(tuple(fs)))
        return Add(tuple(out))
    if r == 4:  # power rule + chain rule
        if e.exp == 0:
            return Const(0)
        return Mul((Const(e.exp), Pow(e.base, e.exp - 1), _diff(e.base, var)))
    if r == 5:  # nested Deriv: differentiate its derivative
        return _diff(_diff(e.expr, e.var), var)
    raise _Unsupported(type(e).__name__)


def _eval(e, env):
    r = e._rank
    if r == 0:
        return float(e.n)
    if r == 1:
        if e.name not in env:
            raise _Unsupported(f"no value for {e.name}")
        return env[e.name]
    if r == 2:
        return sum(_eval(t, env) for t in e.terms)
    if r == 3:
        p = 1.0
        for f in e.factors:
            p *= _eval(f, env)
        return p
    if r == 4:
        return _eval(e.base, env) ** e.exp
    if r == 5:
        return _eval(_diff(e.expr, e.var), env)
    raise _Unsupported(type(e).__name__)


def _magnitude(k, name):
    """Deterministic per-variable magnitude in [0.5, 2.5). Different for
    every variable name, so no two variables share a value."""
    return 0.5 + 2.0 * random.Random(f"phys_grade:{k}:{name}").random()


def sample_env(k, unit_scales=None):
    """Variable -> concrete value consistent with its dimension at
    sample point k: magnitude * M0^m * L0^l * T0^t."""
    mu, lu, tu = unit_scales if unit_scales is not None else UNIT_SCALES[k]
    return {n: _magnitude(k, n) * mu ** d[0] * lu ** d[1] * tu ** d[2]
            for n, d in DIM.items()}


def numeric_check(orig, final, expected_dim):
    """(value_ok, units_ok) for one probe.
    value_ok: orig and final agree at every sample point.
    units_ok: final scales by M0^m L0^l T0^t of expected_dim when the
    unit scales go from (1,1,1) to the sample's. Both False on any
    evaluation failure (unsupported node, overflow, division by zero)."""
    m, l, t = expected_dim
    try:
        for k, (mu, lu, tu) in enumerate(UNIT_SCALES):
            env = sample_env(k)
            vo, vf = _eval(orig, env), _eval(final, env)
            if not (math.isfinite(vo) and math.isfinite(vf)):
                return False, False
            if not math.isclose(vo, vf, rel_tol=REL_TOL, abs_tol=ABS_TOL):
                return False, False
            ref = _eval(final, sample_env(k, (1.0, 1.0, 1.0)))
            want = mu ** m * lu ** l * tu ** t
            if abs(ref) < ABS_TOL or not math.isclose(vf, ref * want,
                                                      rel_tol=REL_TOL):
                return True, False
        return True, True
    except (_Unsupported, ZeroDivisionError, OverflowError, ValueError):
        return False, False


# ------------------------------------------------------------- structure


def dup_terms(e):
    """Terms in an Add that repeat another term up to its coefficient."""
    total = 0
    for _, n in preorder_nodes(e):
        if n._rank == 2:
            keys = [split_term(t)[1] for t in n.terms]
            total += len(keys) - len(set(keys))
    return total


def dup_factors(e):
    """Non-constant factors in a Mul that repeat another factor's base
    (a*t*t, t*t^2). Constants are excluded."""
    total = 0
    for _, n in preorder_nodes(e):
        if n._rank == 3:
            bases = [(f.base if f._rank == 4 else f)
                     for f in n.factors if f._rank != 0]
            total += len(bases) - len(set(bases))
    return total


# ----------------------------------------------------------------- grade


def grade_sequence(seq, probes, expected):
    """Gate (reused from evaluate_phys) and grade, reported separately.
    `grade` is None when the gate fails."""
    seq = tuple(seq)
    ev = evaluate_phys(seq, probes, expected)
    finals = _final_states(seq, probes)
    per, numeric_probes, removed, dt, df = {}, 0, 0, 0, 0
    for p in PHYS_ORDER:
        orig, fin = probes[p].equation, finals[p]
        value_ok, units_ok = numeric_check(orig, fin, expected[p])
        dim_ok = ev["per"][p]["dim_ok"]
        ok = value_ok and units_ok and dim_ok
        gone = node_count(orig) - node_count(fin)
        per[p] = {"value_ok": value_ok, "units_ok": units_ok, "dim_ok": dim_ok,
                  "dup_terms": dup_terms(fin), "dup_factors": dup_factors(fin),
                  "removed_nodes": gone if ok else 0}
        numeric_probes += ok
        removed += per[p]["removed_nodes"]
        dt += per[p]["dup_terms"]
        df += per[p]["dup_factors"]
    gate = bool(ev["gate"])
    return {"seq": seq, "gate": gate, "phys_score": ev["phys_score"],
            "numeric_ok": numeric_probes == len(PHYS_ORDER),
            "numeric_probes": numeric_probes, "dup_terms": dt,
            "dup_factors": df, "removed_nodes": removed,
            "grade": (numeric_probes, -dt, -df, removed) if gate else None,
            "per": per, "finals": {p: str(finals[p]) for p in PHYS_ORDER}}


def pick_winner(graded):
    """Winner among gate-passers by grade. Never invents one.
    status: 'stalled' (no passer), 'tie' (top grade shared by more than
    one distinct sequence), 'winner'."""
    seen, passers = set(), []
    for g in graded:
        if g["gate"] and g["seq"] not in seen:
            seen.add(g["seq"])
            passers.append(g)
    if not passers:
        return {"status": "stalled", "winner": None, "tied": [], "passers": 0}
    best = max(g["grade"] for g in passers)
    top = [g for g in passers if g["grade"] == best]
    if len(top) > 1:
        return {"status": "tie", "winner": None, "tied": top,
                "passers": len(passers)}
    return {"status": "winner", "winner": top[0], "tied": [],
            "passers": len(passers)}


def rank_by_grade(graded):
    """Distinct gate-passers, best grade first. Non-passers are left out."""
    seen, out = set(), []
    for g in graded:
        if g["gate"] and g["seq"] not in seen:
            seen.add(g["seq"])
            out.append(g)
    return sorted(out, key=lambda g: g["grade"], reverse=True)


def head_to_head(a, b):
    """The better of two graded sequences by grade, or None when either
    fails the gate or the grades are equal (no invented winner)."""
    if not (a["gate"] and b["gate"]) or a["grade"] == b["grade"]:
        return None
    return a if a["grade"] > b["grade"] else b


# ------------------------------------------------------------------- CLI


def _candidates(base, rng, n):
    """Base plus small mutations and base-preserving extensions."""
    from mutation import DONOR_D0
    from phys_abc_tournament import _extension_draw, phys_micro_candidates
    donor = tuple(DONOR_D0)
    out, seen = [tuple(base)], {tuple(base)}
    for s in (list(phys_micro_candidates(base, donor, rng, k=n // 2)) +
              [_extension_draw(base, donor, rng) for _ in range(n)]):
        s = tuple(s)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def main(seed=11, n=40):
    from phys_abc_tournament import phys_base_for_seed
    from run_engine_p import build_phys7
    probes, expected = build_phys7()
    base = phys_base_for_seed(seed, probes, expected)
    rng = random.Random(seed)
    graded = [grade_sequence(s, probes, expected)
              for s in _candidates(base, rng, n)]
    passers = [g for g in graded if g["gate"]]
    print(f"seed {seed}: {len(graded)} candidates, {len(passers)} pass the gate")
    for g in sorted(passers, key=lambda g: g["grade"], reverse=True)[:8]:
        print(f"  gate={g['gate']} phys_score={g['phys_score']:.1f} "
              f"grade={g['grade']} len={len(g['seq'])}")
    res = pick_winner(graded)
    if res["status"] == "stalled":
        print("STALLED: no candidate passed the gate; no winner.")
    elif res["status"] == "tie":
        print(f"TIE: {len(res['tied'])} passers share the top grade "
              f"{res['tied'][0]['grade']}; no winner named.")
    else:
        w = res["winner"]
        print(f"WINNER: grade={w['grade']} seq={w['seq']}")
        print("  finals:", w["finals"])
    print("distinct grades among passers:",
          sorted({g["grade"] for g in passers}, reverse=True))
    ranked = rank_by_grade(graded)
    if len({g["grade"] for g in ranked}) >= 2:
        hi, lo = ranked[0], ranked[-1]
        w = head_to_head(lo, hi)
        print(f"head-to-head: grade {lo['grade']} (len {len(lo['seq'])}) vs "
              f"grade {hi['grade']} (len {len(hi['seq'])}) -> winner has "
              f"grade {w['grade']} (len {len(w['seq'])})")
    else:
        print("no two passers had different grades in this batch.")
    return graded, res


if __name__ == "__main__":
    main(int(os.environ.get("PG_SEED", 11)), int(os.environ.get("PG_N", 40)))
