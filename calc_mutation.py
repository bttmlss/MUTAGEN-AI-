#!/usr/bin/env python3
"""calc_mutation: calculus batch generation for the shipped calculus
loop (calc_loop.py). Calculus previously had NO crossover and NO
generate_batch — the ABC tournaments only had calc_micro_candidates /
calc_macro_candidates (batch variants of a base via
run_macro_bank.batch: point edits / macro inserts). This module adds
the missing piece: a real single-point crossover for calculus
sequences, plus point-edit / macro-insert wrappers and a mixed
generate_batch that combines all three.

MOVES — nothing is redefined here. The calculus vocabulary is the
DERIV moves (DERIV_EXPAND, DERIV_MERGE, DERIV_LIFT) + MACRO13 /
MACRO14, imported from calc_abc_tournament.py; the shared algebra
moves/macros come from moves.py via the reused helpers. Point edits
reuse mutation.point_edit (VOCAB includes the DERIV moves and every
macro); macro inserts reuse mutation.macro_insert.

CROSSOVER — single-point splice: child = a[:cut1] + b[cut2:]. Cuts
may be given explicitly (deterministic, for tests) or drawn from
rng. Two parents that both pass the strict calculus gate do NOT
always splice into a gate-passer (measured 2026-11-11: 118/169
single-point splices of CHAMP22 x S57 pass; e.g. CHAMP22[:6] +
CHAMP33[6:] FAILS on CALC5, and CHAMP22[:0] + S57[6:] fails) — so
crossover never claims the gate, it only preserves the *presence*
of calculus in the child.

DERIV GUARD (the "preserving the deriv-resolution gate" rule) —
every generated variant is passed through calc_ensure_deriv: if
the child's EXPANDED sequence contains no DERIV_* single, a
DERIV_EXPAND is prepended. Presence of a Deriv move is necessary
for the deriv-resolution gate (a sequence with no Deriv move can
never resolve a Deriv); it is not sufficient, and the gate itself
still filters every candidate at evaluation in calc_loop.py. The
guard keeps the batch in calculus territory instead of letting a
point edit / splice silently drop all calculus content.

BATCH MIX (calc_generate_batch) — k slots per round:
  - plain batch proposals from run_macro_bank.batch (point edit /
    macro insert / banked-macro insert, as in Engine E), then
  - ~1/3 of slots replaced by crossover children (base x a partner:
    a banked combo, CHAMP33, or a caller-supplied partner), then
  - a few explicit calculus macro inserts (MACRO13 / MACRO14 /
    banked names).
Distinct sequences only, base excluded; pads with the base itself
if short (the base is a gate-passer by the cycle invariant, so the
pad is eligible — same pad rule as calc_micro_candidates).

Determinism: PYTHONHASHSEED=0; all randomness flows through the
caller's rng.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

os.environ.setdefault("PYTHONHASHSEED", "0")

from calc_abc_tournament import CHAMP33, DERIV_MOVES
from calc_marketplace import CALC_MACROS
from moves import expand_sequence
from mutation import macro_insert as _macro_insert
from mutation import point_edit as _point_edit
from run_macro_bank import batch as _batch

# Calculus macro inserts prefer the DERIV-only macros, then banked
# names (passed in), then the shared workhorse macros.
CALC_INSERT_MACROS = ("MACRO13", "MACRO14", "MACRO3", "MACRO6")


def calc_ensure_deriv(seq):
    """Prepend DERIV_EXPAND iff the sequence's EXPANDED form
    contains no DERIV_* single. Necessary (not sufficient) for the
    deriv-resolution gate: a sequence with no Deriv move can never
    resolve a Deriv. If expansion fails (e.g. an uninstalled banked
    name), fall back to checking the raw items."""
    seq = tuple(seq)
    try:
        expanded = expand_sequence(list(seq))
    except Exception:
        expanded = seq
    if any(m in DERIV_MOVES for m in expanded):
        return seq
    return ("DERIV_EXPAND",) + seq


def calc_crossover(a, b, rng=None, cut1=None, cut2=None):
    """Single-point crossover of two calculus sequences: a[:cut1] +
    b[cut2:]. Cuts explicit (deterministic) or drawn from rng. The
    deriv guard runs on the child (see calc_ensure_deriv). An empty
    child falls back to parent a."""
    a, b = tuple(a), tuple(b)
    if cut1 is None:
        if rng is None:
            raise ValueError("calc_crossover needs rng or explicit cuts")
        cut1 = rng.randrange(len(a) + 1)
    if cut2 is None:
        if rng is None:
            raise ValueError("calc_crossover needs rng or explicit cuts")
        cut2 = rng.randrange(len(b) + 1)
    child = tuple(a[:cut1]) + tuple(b[cut2:])
    if not child:
        child = a
    return calc_ensure_deriv(child)


def calc_point_edit(seq, rng):
    """One point edit (replace / insert / delete / swap), reusing
    mutation.point_edit, then the deriv guard."""
    return calc_ensure_deriv(_point_edit(tuple(seq), rng))


def calc_macro_insert(seq, rng, bank=None):
    """Insert one calculus macro at a random position: MACRO13 /
    MACRO14 first, then any banked (crunched) name, then the shared
    workhorses. Then the deriv guard."""
    seq = list(seq)
    choices = list(CALC_MACROS)
    if bank is not None:
        choices += list(getattr(bank, "entries", {}).keys())
    choices += [m for m in CALC_INSERT_MACROS if m not in choices]
    i = rng.randrange(len(seq) + 1)
    seq.insert(i, rng.choice(choices))
    return calc_ensure_deriv(tuple(seq))


def calc_generate_batch(base, rng, k, bank=None, partners=()):
    """Mixed calculus batch of k distinct variants of base:
    plain batch proposals (point edit / macro insert / banked
    insert, via run_macro_bank.batch) + crossover children (base x
    a partner: banked combos, CHAMP33, caller partners) + explicit
    calculus macro inserts. Distinct, base excluded, deriv-guarded;
    pads with the base itself if short (gate-passing pad, as in
    calc_micro_candidates)."""
    base = tuple(base)
    cands = list(_batch(base, rng, k, bank, "bank"))
    pool = [tuple(p) for p in partners if tuple(p) != base]
    if bank is not None:
        pool += [tuple(e["combo"]) for e in
                 getattr(bank, "entries", {}).values()]
    pool.append(tuple(CHAMP33))
    pool = [p for p in pool if p != base]
    n_x = max(1, k // 3)
    for _ in range(n_x):
        partner = rng.choice(pool) if pool else base
        cands.append(calc_crossover(base, partner, rng))
    for _ in range(max(1, k // 4)):
        cands.append(calc_macro_insert(base, rng, bank=bank))
    rng.shuffle(cands)
    out, seen = [], {base}
    for c in cands:
        c = calc_ensure_deriv(tuple(c))
        if c not in seen:
            seen.add(c)
            out.append(c)
        if len(out) >= k:
            break
    while len(out) < k:
        out.append(base)
    return out[:k]
