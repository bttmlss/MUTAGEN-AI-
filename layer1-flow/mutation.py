#!/usr/bin/env python3
"""Restart mutation-function object and variant generation.

Level 1: a MutationFunction M transforms a clone C into C' by applying
M's PEMDAS sequence to C's equation (multi-step algebraic rewrites).
Level 2: trials produce variants M1, M2, ... by applying PEMDAS mixes
TO M itself -- point edits, crossovers (mix-and-match), and macro
insertions on the sequence. These variants are the sketch's "parallel
equations".

A MutationFunction is ALGEBRA-HEAVY by construction: its sequence is
several PEMDAS moves long, and applying it walks the clone's equation
through several genuinely different algebraic forms (verified by the
forward detector), not a one-parameter nudge. The old system's
mutations were implicit (recipe candidates, weight scalings); here the
mutation function is a first-class object with its own sequence,
trace, and lineage.
"""

import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from expr import Add, Const, Mul, Pow, Var, normalize, render
from fastmoves import apply_sequence_fast
from moves import MACROS, SINGLES, VOCAB, DRAW_BANK, apply_sequence, expand_sequence


@dataclass(frozen=True)
class Clone:
    """A clone carries one core equation (the model's own equation)."""
    equation: object
    label: str = "clone"

    def rendered(self):
        return render(self.equation)


@dataclass
class MutationFunction:
    """A mutation function = an ordered PEMDAS sequence (items are the
    7 single names or MACRO2/MACRO3)."""
    seq: Tuple[str, ...]
    label: str
    parent: Optional[str] = None

    def __post_init__(self):
        for item in self.seq:
            if item not in VOCAB:
                raise ValueError(f"unknown move in sequence: {item!r}")

    @property
    def types(self):
        """Distinct operation types in the ORIGINAL sequence (macros
        count as their own types)."""
        return set(self.seq)

    @property
    def expanded(self):
        return expand_sequence(list(self.seq))

    def apply(self, clone: Clone, rng: random.Random):
        """Level 1: transform the clone. Returns the trace dict from
        moves.apply_sequence (states, rendered, steps, stopped)."""
        # bit-identical fast path (verified against moves.apply_sequence in test_opt.py)
        return apply_sequence_fast(clone.equation, list(self.seq), rng)

    def child(self, new_seq, label):
        return MutationFunction(seq=tuple(new_seq), label=label, parent=self.label)


# ---------------------------------------------------------------- probes
# Minimal synthetic probe set, disclosed: these are probe INPUTS for
# the detectors, not a training pool (no cursor, no consumption, no
# yardstick role). Only E0 feeds the demo ledger; E1/E2 are used in
# smoke tests to show the machinery generalizes.


def seed_probe_clones():
    dc, ng, lift, dh = Var("dc"), Var("ng"), Var("lift"), Var("dh")
    wh, wg = Var("wh"), Var("wg")
    e0 = normalize(Add((
        Mul((Add((wh, wg)), Pow(Add((dc, ng)), 2))),
        Mul((Const(2), lift, dh)),
        Mul((Const(-1), lift, dh)),
    )))
    e1 = normalize(Add((
        Mul((Const(3), Add((dc, ng)), Add((lift, Mul((Const(-1), dh)))))),
        Pow(wh, 2),
    )))
    e2 = normalize(Add((
        Pow(Add((dc, lift)), 2),
        Mul((Const(2), ng, dh)),
        Mul((Const(-1), ng, dh)),
    )))
    return {
        "E0": Clone(e0, "E0"),
        "E1": Clone(e1, "E1"),
        "E2": Clone(e2, "E2"),
    }


SEED_M0 = ("EXPAND_POW", "DISTRIBUTE", "COLLECT")
DONOR_D0 = ("FACTOR", "DISTRIBUTE", "COMBINE_POW")


# ---------------------------------------------------------------- variants
# Level 2: PEMDAS mixes applied TO a mutation function itself.


def point_edit(seq, rng: random.Random):
    """One edit on a sequence: replace, insert, delete, or swap a move."""
    seq = list(seq)
    if not seq:
        return (rng.choice(DRAW_BANK),)
    ops = ["replace", "insert", "swap"]
    if len(seq) > 1:
        ops.append("delete")
    op = rng.choice(ops)
    if op == "replace":
        i = rng.randrange(len(seq))
        seq[i] = rng.choice(DRAW_BANK)
    elif op == "insert":
        i = rng.randrange(len(seq) + 1)
        seq.insert(i, rng.choice(DRAW_BANK))
    elif op == "delete":
        i = rng.randrange(len(seq))
        del seq[i]
    elif op == "swap":
        i, j = rng.randrange(len(seq)), rng.randrange(len(seq))
        seq[i], seq[j] = seq[j], seq[i]
    if not seq:
        seq = [rng.choice(DRAW_BANK)]
    return tuple(seq)


def crossover(seq1, seq2, rng: random.Random):
    """Mix-and-match: single-point crossover or interleave of two parents."""
    seq1, seq2 = list(seq1), list(seq2)
    if rng.random() < 0.5:
        cut1 = rng.randrange(len(seq1) + 1)
        cut2 = rng.randrange(len(seq2) + 1)
        child = seq1[:cut1] + seq2[cut2:]
    else:
        child = []
        for a, b in zip(seq1, seq2):
            child.extend([a, b])
        longer = seq1 if len(seq1) > len(seq2) else seq2
        child.extend(longer[min(len(seq1), len(seq2)):])
    if not child:
        child = list(seq1)
    return tuple(child)


def macro_insert(seq, rng: random.Random):
    """Insert a MACRO2/MACRO3 unit at a random position."""
    seq = list(seq)
    i = rng.randrange(len(seq) + 1)
    seq.insert(i, rng.choice(tuple(MACROS.keys())))
    return tuple(seq)


def mutate(seq, donor_seq, rng: random.Random):
    """One mutation of a champion: mostly a point edit, sometimes a
    crossover with the donor (mix-and-match)."""
    r = rng.random()
    if r < 0.60:
        return point_edit(seq, rng)
    return crossover(seq, donor_seq, rng)


def generate_batch(base_seq, donor_seq, rng: random.Random, k: int,
                   base_label: str):
    """K parallel variants of base_seq (mix-and-match). Duplicates of
    the base or of an earlier variant in the batch are dropped and
    replaced (up to 3 tries each) so the batch is parallel AND distinct."""
    variants = []
    seen = {tuple(base_seq)}
    for i in range(k):
        cand = None
        for _ in range(4):
            r = rng.random()
            if r < 0.55:
                cand = point_edit(base_seq, rng)
            elif r < 0.85:
                cand = crossover(base_seq, donor_seq, rng)
            else:
                cand = macro_insert(base_seq, rng)
            if cand not in seen:
                break
        if cand is None or cand in seen:
            continue
        seen.add(cand)
        variants.append(MutationFunction(seq=cand, label=f"{base_label}~v{i}",
                                         parent=base_label))
    return variants
