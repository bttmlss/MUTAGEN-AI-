#!/usr/bin/env python3
"""Promote a champion back into its own engine only when it fits.

The shipped loops are not modified. This is the promotion rule in
front of them:

  1. Repair. Skip-policy engines (calculus, physics, code) drop
     moves that fire on no probe. Math cuts the list at the first
     hard stop, because a move with no site never lets the rest run.
  2. A code sequence that contains CROSSOVER is not a move-list.
     It is not repaired and it is not promoted.
  3. The repaired line becomes the next base only if its own
     engine's fit-back check returns PASS. Anything else keeps
     the base already installed.

decide_promotion() is the whole rule. The filtered runners call it
where the shipped loops would have advanced.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
os.environ.setdefault("PYTHONHASHSEED", "0")

import fitback_engines as fe                       # noqa: E402
import fitback_gate as fg                          # noqa: E402
from moves import VOCAB, expand_sequence           # noqa: E402

CROSSOVER = "CROSSOVER"


def _expand(seq, bank):
    """Bank names to their combos, one level. Stock macros stay as
    names; math expands those itself because it stops on singles."""
    return tuple(fe.resolve_line(tuple(seq), bank))


def cut_math(seq):
    """Prefix that actually ran on every math anchor.

    apply stops at the first single with no legal site. The kept
    prefix is the shortest run across the anchors, so every kept
    move ran on all of them. The stopping move is not kept.
    """
    from mutation import MutationFunction
    probes = fg.build_probes()
    expanded = tuple(expand_sequence(list(seq)))
    if not expanded:
        return ()
    if any(m not in VOCAB for m in expanded):
        raise ValueError("not a math move")
    ran = []
    for probe in fg.ANCHORS:
        tr = MutationFunction(seq=expanded, label="cut", parent="cut").apply(
            probes[probe], random.Random(fg.PROBE_TEST_SEEDS[probe]))
        ran.append(len(expanded) if not tr["stopped"] else len(tr["steps"]))
    return expanded[:min(ran)]


def repair_line(engine, candidate, bank=None):
    """Return (repaired_tuple_or_None, reason_or_None).

    reason is set only when there is nothing to check: the line is
    not replayable, not made of this engine's moves, or empty once
    the dead moves are gone.
    """
    if engine not in fe.ENGINES:
        raise ValueError(f"unknown engine: {engine!r}")
    seq = _expand(candidate, bank)
    if engine == "code":
        if any(item == CROSSOVER for item in seq):
            return None, "NO_REPLAYABLE_LINE"
        from code_simplify_moves import ALL_MOVE_NAMES
        bad = [m for m in seq if m not in ALL_MOVE_NAMES]
        if bad:
            return None, "A"
        repaired = fe.prune_dead("code", seq)
    elif engine == "math":
        try:
            repaired = cut_math(seq)
        except ValueError:
            return None, "A"
    else:
        bad = [m for m in seq if m not in VOCAB]
        if bad:
            return None, "A"
        repaired = fe.prune_dead(engine, seq)
    if not repaired:
        return None, "EMPTY"
    return tuple(repaired), None


def decide_promotion(engine, candidate, current, bank=None, orig=None,
                     mini_fn=None, mini_seed=fe.MINI_SEED):
    """Return the base to install.

    decision is PROMOTE or KEEP. On KEEP, line is `current`. On
    PROMOTE, line is the repaired candidate and fit-back has
    already returned PASS for it.
    """
    current = tuple(current)
    repaired, why = repair_line(engine, candidate, bank)
    report = {"engine": engine, "current": list(current),
              "repaired": None if repaired is None else list(repaired)}
    if repaired is None:
        return {"decision": "KEEP", "reason": why, "line": current,
                "report": report}
    report["repaired"] = list(repaired)
    if repaired == current:
        return {"decision": "KEEP", "reason": "UNCHANGED", "line": current,
                "report": report}
    kw = {"mini_fn": mini_fn, "mini_seed": mini_seed}
    if engine == "physics" and orig is not None:
        kw["orig"] = tuple(orig)
    elif engine != "math" and orig is not None:
        kw["orig"] = tuple(orig)
    verdict, reason, fit = fe.fitback_engine_check(engine, repaired, **kw)
    report["fitback"] = {"verdict": verdict, "reason": reason,
                         "detail": fit["checks"][-1][1] if fit["checks"] else ""}
    if verdict == "PASS":
        return {"decision": "PROMOTE", "reason": "PASS",
                "line": repaired, "report": report}
    return {"decision": "KEEP", "reason": reason, "line": current,
            "report": report}
