#!/usr/bin/env python3
"""Layer-1-native fit-back check for an arena pick.

The fit-back PRINCIPLE (Adrian, 2026-11-12): anywhere a model works
on an equation, the product goes back into the model. Here: a variant's
pick only gets written back into the live net if it fits back and the
model still works with it -- not just because it repeats.

This is NOT the shipped-loop fit-back (fitback_gate.py /
fitback_engines.py / fitback_promote.py). Those files are broken in
this tree (BASES is never defined) and test the shipped marketplace
loop, not the layer-1 flow. They are not imported or fixed here.
This check is built from the same principles (dead moves, value,
mini-run) but on the layer-1 flow's own machinery: the
8 gate probes, MutationFunction.apply traces, and loop_until_pass.

Bloat is NOT checked here (Adrian's correction, 2026-11-13):
fit-back only asks whether the pick plugs in and the model still
runs. How well it plays -- including how compact it is -- is the
tournament's job, scored by the yardstick, not gated here.

fitback_pick(seq, probes) returns (verdict, reason, report).
Verdict is "PASS" or "FAIL". Cheap checks first; failures
short-circuit. Checks, in order:
  1. Every move is real and in the algebra VOCAB (50 moves).
  2. Forward + alive on all 8 gate probes (the existing gate).
  3. No dead moves: every distinct item in the pick must change
     the tree (a changing step in the apply trace) on at least
     one probe. A move that only ever appears without changing
     anything is the Batch 5 no-op; a move that never appears
     at all is the per-engine dead move. Both are dead weight.
  4. Value preserved on the probes (float eval, relative tol).
  5. Mini-run: loop_until_pass with the pick as the parent/base
     names a champion within MINI_RUN_ROUNDS rounds -- the
     stage-one loop still works with the pick installed as the
     base. The global WON list is snapshotted and restored so
     the mini-run leaves no trace on the main loop.
"""
import math
import random

from abc_tournament import GATE_PROBES, evaluate_candidate
from mutation import MutationFunction
from run_design_b import build_probes, PROBE_TEST_SEEDS

MINI_RUN_ROUNDS = 1  # one round is enough: it either names a champion or dies
VALUE_TOL = 1e-9  # relative tolerance for the value check

# All variables the 8 gate probes use, each a distinct nonzero int
# (so differences like x-y are never degenerate zeros). Three envs,
# same shape as fitback_gate's ANCHOR_INPUTS.
_VARS = ("wh", "wg", "dc", "ng", "dh", "lift",
         "x", "y", "z", "w", "u", "v",
         "a", "b", "c", "d", "e", "f", "g")
FITBACK_ENVS = [
    {v: i + 1 for i, v in enumerate(_VARS)},
    {v: 19 - i for i, v in enumerate(_VARS)},
    {v: (3 * i + 5) % 19 + 1 for i, v in enumerate(_VARS)},
]


def _eval_float(node, env):
    """Float evaluator for a probe tree. Mirrors code_eval.eval_prog
    (Call exp via math.exp, Deriv/Let/IfPos) and adds Div (rank 9),
    which eval_prog does not handle. Floats, not exact rationals:
    the probes contain Call("exp", ...) (SYNTH5), which is
    transcendental, so an exact check is impossible; the relative
    tolerance in the caller absorbs float rounding."""
    r = node._rank
    if r == 0:
        return float(node.n)
    if r == 1:
        return float(env[node.name])
    if r == 2:
        return sum(_eval_float(t, env) for t in node.terms)
    if r == 3:
        out = 1.0
        for f in node.factors:
            out *= _eval_float(f, env)
        return out
    if r == 4:
        return _eval_float(node.base, env) ** node.exp
    if r == 5:
        from expr import differentiate
        return _eval_float(differentiate(node.expr, node.var), env)
    if r == 6:
        v = _eval_float(node.val, env)
        env2 = dict(env)
        env2[node.var] = v
        return _eval_float(node.body, env2)
    if r == 7:
        c = _eval_float(node.cond, env)
        return _eval_float(node.then_br if c > 0 else node.else_br, env)
    if r == 8:
        functions = {"float": float, "round": round, "min": min,
                     "max": max, "exp": math.exp}
        if node.name not in functions:
            raise TypeError(f"unsupported Call function {node.name!r}")
        return functions[node.name](*(_eval_float(a, env)
                                      for a in node.args))
    if r == 9:
        return _eval_float(node.num, env) / _eval_float(node.den, env)
    raise TypeError(f"not an expression: {node!r}")


def fitback_pick(seq, probes=None):
    """Check a pick (list/tuple of move names) for fit-back into the
    layer-1 flow. Returns (verdict, reason, report). Verdict is
    "PASS" or "FAIL". The report is JSON-serializable."""
    seq = tuple(seq)
    probes = probes if probes is not None else build_probes()
    report = {"seq": list(seq), "checks": []}

    def fail(reason, detail=""):
        # The reason carries the detail (e.g. "DEAD_MOVE: ASSOCIATE_ADD")
        # so the arena result records it in one string.
        full = f"{reason}: {detail}" if detail else reason
        report["checks"].append((reason, detail))
        return ("FAIL", full, report)

    # --- 1. Every move real and in the algebra VOCAB ---
    try:
        cand = MutationFunction(seq=seq, label="fitback_pick")
    except ValueError as e:
        return fail("UNKNOWN_MOVE", str(e))
    report["checks"].append(("VOCAB", "pass"))

    # --- 2. Forward + alive on all 8 gate probes ---
    ev = evaluate_candidate(seq, probes)
    if not ev["gate_pass"]:
        return fail("GATE", "pick does not run forward + alive on all "
                            "8 gate probes")
    report["checks"].append(("GATE", "pass"))
    report["bounty"] = ev["total_bounty_6"]

    # One round of per-probe applies (fixed probe seeds, the same
    # traces the gate saw) feeds checks 3 and 4.
    traces = {}
    for pname in GATE_PROBES:
        traces[pname] = cand.apply(
            probes[pname], random.Random(PROBE_TEST_SEEDS[pname]))

    # --- 3. No dead moves: every distinct item must change the tree
    # on at least one probe. ---
    fired = set()
    for pname in GATE_PROBES:
        for step in traces[pname]["steps"]:
            if step["changed"]:
                fired.add(step["item"])
    dead = [m for m in dict.fromkeys(seq) if m not in fired]
    if dead:
        return fail("DEAD_MOVE", dead[0])
    report["checks"].append(("DEAD_MOVE", "pass"))

    # --- 4. Value preserved on the probes. ---
    for pname in GATE_PROBES:
        start_tree = probes[pname].equation
        final_tree = traces[pname]["states"][-1]
        for ei, env in enumerate(FITBACK_ENVS):
            try:
                v0 = _eval_float(start_tree, env)
                v1 = _eval_float(final_tree, env)
            except Exception as e:  # noqa: BLE001 - any eval failure is a fail
                return fail("VALUE", f"{pname} env {ei}: evaluation "
                                     f"failed: {e}")
            if not (math.isfinite(v0) and math.isfinite(v1)):
                return fail("VALUE", f"{pname} env {ei}: non-finite "
                                     f"value {v0} -> {v1}")
            if abs(v0 - v1) > VALUE_TOL * max(1.0, abs(v0), abs(v1)):
                return fail("VALUE", f"{pname} env {ei}: value changed "
                                     f"{v0} -> {v1}")
    report["checks"].append(("VALUE", "pass"))

    # --- 5. Mini-run: the stage-one loop still works with the pick
    # as the base. It must name a champion within the capped rounds
    # (via loop or race -- a tie resolved by the race is the loop
    # working, not failing). The global WON list is snapshotted and
    # restored so the mini-run leaves no trace on the main loop. ---
    from layer1_repeat_round import WON, loop_until_pass
    snapshot = list(WON)
    try:
        log = loop_until_pass(seq, probes, rounds=MINI_RUN_ROUNDS)
    finally:
        WON[:] = snapshot
    named = [info.get("champion") for info in log
             if info.get("champion") is not None]
    if not named:
        return fail("MINI_RUN", "loop_until_pass from this pick as base "
                                "named no champion within "
                                f"{MINI_RUN_ROUNDS} round(s)")
    report["checks"].append(("MINI_RUN", "pass"))
    report["mini_run_champion"] = named[0]
    report["mini_run_via"] = log[0].get("via")
    return ("PASS", "all parts pass", report)
