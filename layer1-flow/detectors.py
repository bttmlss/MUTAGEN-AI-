#!/usr/bin/env python3
"""Restart yardstick detectors: FORWARD and KILL, plus COMPLEX and bounty.

NO exams anywhere. What passes a model is "if it can move forward":
it is a TRANSFORMATION model, so pass = it keeps transforming AND
those transformations don't kill it. These are OUR operational
definitions, stated here for Adrian to judge (the task requires them
to be definitions, not discoveries):

FORWARD: the variant's application trace on a probe clone contains at
  least 3 DISTINCT equations AND the final equation differs from the
  initial equation. A stalled variant (1 distinct state) fails; a
  2-cycle (2 distinct states) fails; a trace that ends where it
  started fails. Longer oscillations that still visit >= 3 distinct
  states and end elsewhere are NOT caught by this rule (stated limit).

KILL: the variant breaks the model during its trace. Any one of:
  (a) a post-initial trace state fails validation (malformed tree,
      too deep, or over the node cap -- i.e. size explosion);
  (b) a post-initial trace state is a bare constant (the equation
      collapsed and lost all its variables/content);
  (c) an exception is raised while applying the variant.
  A bare single variable is NOT a kill (it retains content). A
  fully-simplified equation with no legal move left is NOT a kill
  (that is a legitimate terminal, and shows up as a stall, not
  breakage). An apply step that unexpectedly returns None is treated
  as a stall, not a kill.

COMPLEX (the bounty unit's qualifier): the transformation has at
  least 3 CHANGING steps (steps that actually change the equation),
  spans at least 2 distinct operation types in the EXPANDED sequence
  (a macro counts as the singles it expands into), and ends somewhere
  different
  from where it started. Padding a sequence with no-op steps cannot
  earn complexity, because only changing steps count.

PASS = forward AND NOT kill.
BOUNTY = 0.5 per transformation that passes AND is complex, 0.25 if it
passes but is simple, else 0. (Halved 2026-11-09, Adrian's call: the
current layer's bounty is now half the new layer's, whose scale is
0, 0.5, 1. Count only, per the 2026-11-03 simplification: no dollars, no
fines, no verdict -- the count feeds the progress record only.)
"""

import random

from expr import Const, validate
from moves import apply_sequence, expand_sequence

# Current-layer bounty prices, halved 2026-11-09 (Adrian's call). The new
# (self-doctoring) layer uses its own scale of 0, 0.5, 1 -- twice these.
BOUNTY_PER_COMPLEX = 0.5
BOUNTY_PER_SIMPLE = 0.25
FORWARD_MIN_DISTINCT = 3
COMPLEX_MIN_CHANGING = 3
COMPLEX_MIN_TYPES = 2


def assess_trace(trace, seq):
    """Assess one application trace. seq = the variant's ORIGINAL
    sequence; types are counted from the EXPANDED singles (a macro
    counts as the singles it expands into), so a single macro with
    >=2 distinct singles can be complex. (2026-11-07 trial, Adrian's
    go: the call of progress.)"""
    states = trace["states"]
    steps = trace["steps"]
    distinct = len(set(states))
    changing = sum(1 for s in steps if s["changed"])
    final_changed = len(states) > 1 and states[-1] != states[0]

    # FORWARD
    if distinct < FORWARD_MIN_DISTINCT:
        forward, forward_reason = False, (
            f"only {distinct} distinct state(s) (stalled)" if distinct <= 1
            else f"only {distinct} distinct states (cycle, needs >= 3)")
    elif not final_changed:
        forward, forward_reason = False, "final equals initial (no net movement)"
    else:
        forward, forward_reason = True, (
            f"{distinct} distinct states, final differs from initial")

    # KILL
    kill, kill_reason = False, ""
    stopped_at = trace.get("stopped_at")
    if stopped_at and len(stopped_at) >= 3 and stopped_at[2] == "exception":
        kill, kill_reason = True, f"application raised during {stopped_at[1]}"
    if not kill:
        for i, st in enumerate(states[1:], start=1):
            ok, why = validate(st)
            if not ok:
                kill, kill_reason = True, f"state {i} invalid: {why}"
                break
            if isinstance(st, Const):
                kill, kill_reason = True, f"state {i} collapsed to constant {st.n}"
                break

    # COMPLEX (expanded types)
    types = set(expand_sequence(list(seq)))
    if changing < COMPLEX_MIN_CHANGING:
        complex_, complex_reason = False, f"only {changing} changing step(s)"
    elif len(types) < COMPLEX_MIN_TYPES:
        complex_, complex_reason = False, f"only {len(types)} operation type(s)"
    elif not final_changed:
        complex_, complex_reason = False, "final equals initial"
    else:
        complex_, complex_reason = True, (
            f"{changing} changing steps, {len(types)} types")

    passed = bool(forward and not kill)
    bounty = (
        BOUNTY_PER_COMPLEX
        if (passed and complex_)
        else (BOUNTY_PER_SIMPLE if passed else 0)
    )
    return {
        "distinct": distinct,
        "changing_steps": changing,
        "total_steps": len(steps),
        "final_changed": bool(final_changed),
        "forward": forward,
        "forward_reason": forward_reason,
        "kill": kill,
        "kill_reason": kill_reason,
        "complex": complex_,
        "complex_reason": complex_reason,
        "pass": passed,
        "bounty": bounty,
        "stopped": trace["stopped"],
        "stopped_at": list(stopped_at) if stopped_at else None,
    }


def test_variant(variant, probe_clone, rng_seed, keep_final=False):
    """Full B-Doctor test of one variant on one probe clone. Returns a
    JSON-serializable assessment including the rendered trace."""
    rng = random.Random(rng_seed)
    trace = variant.apply(probe_clone, rng)
    result = assess_trace(trace, list(variant.seq))
    result.update({
        "variant": variant.label,
        "parent": variant.parent,
        "seq": list(variant.seq),
        "probe": probe_clone.label,
        "trace": trace["rendered"],
        "steps": trace["steps"],
    })
    if keep_final:
        # SPEED: evaluate_candidate needs the final tree; handing it back
        # here avoids re-applying the identical sequence (same seed).
        result["_final"] = trace["states"][-1]
    return result
