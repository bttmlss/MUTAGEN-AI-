#!/usr/bin/env python3
"""Fit-back gate for Mutagen.

Design: Claude, v2 (2026-11-10), verified by Muse (see MUTAGEN-PROTOCOL.md).
A variant passes the existing gate if it moves a probe equation through
>=3 forms, ends somewhere new, and nothing breaks. The fit-back gate
adds: the completed equation must fit BACK into the model, in the place
where it applies, and the model must still work with it.

Build order (design section 10): priority slot first, then M0.
New-node slots (clamp, log, tanh, softmax, matmul) wait.

Design-to-code notes (Muse, 2026-11-10):
- The live model stores the priority equation as a Python method
  (Market.profit = bounty - avg_cost), not an expression tree. The gate
  represents it as an expr tree and evaluates candidate trees against
  it. C3a (bit-for-bit) confirms the original tree matches
  Market.profit exactly on the weight-set inputs.
- C3 mini-run calls the existing loop functions directly (micro_phase /
  macro_phase with a CandidateMarket for priority; run_round with the
  candidate as base for M0). No shipped code was modified.
- Held-out steps are evaluated but excluded from the report.
- The design's section 10 says "six worked cases" but section 6 holds
  eight (4 priority + 4 M0). The acceptance test covers all eight.
"""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from expr import Add, Const, Mul, Pow, Var, node_count, normalize, preorder_nodes
from code_eval import eval_prog
from mutation import MutationFunction
from detectors import test_variant
from run_design_b import (build_probes, PROBE_TEST_SEEDS, PROBE_ORDER,
                          run_round, test_on_all)
from marketplace import Marketplace
from macro_bank import MacroBank

# --------------------------------------------------------------------------
# Slot register (design section 3.1)
# --------------------------------------------------------------------------
# Priority: PROFIT = bounty - avg_cost. Mode: improve. Inputs: bounty,
# avg_cost. Output: one finite number, used to rank candidates.
# M0: the mutation function, a move-list. Mode: improve. Anchors E0, E1, E2.
ANCHORS = ("E0", "E1", "E2")

# Original priority as an expr tree: bounty - avg_cost.
ORIGINAL_PRIORITY = normalize(
    Add(terms=(Var("bounty"),
               Mul(factors=(Const(-1), Var("avg_cost"))))))
PRIORITY_VARS = ("bounty", "avg_cost")

# Weight-set ladders for priority (design section 4.1). Bounty spans the
# real range (0 to max 4.0 across 8 probes at 0.5/probe, current halved
# scale). Cost spans the real range (1.0 base price to 21.4 max seen in
# logs, final prices to 25.2).
BOUNTY_LADDER = [0, 0.25, 0.5, 1, 2, 3, 4]
COST_LADDER = [1.0, 1.2, 2.0, 5.0, 10.0, 21.4, 25.0]
COST_BASELINE = 2.0
BOUNTY_BASELINE = 1.0

# Fixed input vectors for checking value preservation on the anchors
# (variables wh, wg, dc, ng, dh, lift).
ANCHOR_INPUTS = [
    {"wh": 1, "wg": 2, "dc": 1, "ng": 2, "dh": 1, "lift": 2},
    {"wh": 2, "wg": 1, "dc": 3, "ng": 1, "dh": 2, "lift": 1},
    {"wh": 0, "wg": 1, "dc": 2, "ng": 0, "dh": 3, "lift": 1},
]

# Bloated limit (design section 5, edge case 7): final node count may not
# exceed this multiple of the starting node count on any anchor.
BLOAT_FACTOR = 1.5
# Global tolerance for the C3 mini-run (design section 11): candidate
# mini-run mean champion bounty must not fall below the original's by
# more than this.
GLOBAL_TOL = 1.0
# Equivalence tolerance for FITS_BUT_EQUIVALENT (design section 5.1).
EQUIV_TOL = 1e-9
# Flat tolerance for DEGENERATE_FLAT (design section 5.3).
FLAT_PCT = 0.01


def build_weight_set():
    """Priority weight set (design section 4): one-at-a-time sweeps,
    combined runs, edge cases. Every third step is held out (evaluated
    but excluded from the report). Returns a list of step dicts."""
    steps = []

    def add(inputs, kind):
        steps.append({"inputs": dict(inputs), "kind": kind,
                      "held_out": (len(steps) % 3 == 2)})

    # One-at-a-time sweeps (design 4.2): one variable climbs its ladder
    # while the other sits at a fixed baseline. Kind names use the
    # variable name, so A3 can match sweeps to variables.
    for b in BOUNTY_LADDER:
        add({"bounty": b, "avg_cost": COST_BASELINE}, "sweep-bounty")
    for c in COST_LADDER:
        add({"bounty": BOUNTY_BASELINE, "avg_cost": c}, "sweep-avg_cost")
    # Combined runs: fixed (bounty, avg_cost) pairs.
    for b, c in [(0, 1.0), (0, 5.0), (0.25, 1.0), (0.5, 2.0), (1, 1.0),
                 (1, 10.0), (2, 3.0), (4, 21.4), (4, 1.0)]:
        add({"bounty": b, "avg_cost": c}, "combined")
    # Edge cases: zero bounty, max values, low bounty with high cost.
    add({"bounty": 0, "avg_cost": 25.0}, "edge")
    add({"bounty": 4, "avg_cost": 25.0}, "edge")
    add({"bounty": 0.25, "avg_cost": 21.4}, "edge")
    return steps


def _vars_used(tree):
    """Variable names used by an expr tree."""
    return {n.name for _, n in preorder_nodes(tree) if n._rank == 1}


def _tree_ok(tree):
    """True if every node in the tree is valid (design A5)."""
    return all(n._ok for _, n in preorder_nodes(tree))


def _eval_all(tree, steps):
    """Evaluate a tree on every weight-set step. Returns a list of
    (step, value-or-None, error-or-None)."""
    out = []
    for st in steps:
        try:
            v = eval_prog(tree, st["inputs"])
            out.append((st, v, None))
        except Exception as e:  # noqa: BLE001 - any eval failure is a B1 fail
            out.append((st, None, e))
    return out


# --------------------------------------------------------------------------
# Priority slot: Parts A, B, C (design sections 2, 4, 5)
# --------------------------------------------------------------------------
def _live_vars(tree, steps):
    """Variables that are live in the ORIGINAL: changing the variable,
    with the others held fixed, changes the answer on at least one
    sweep step (design A3). Uses the one-at-a-time sweeps."""
    live = set()
    sweeps = [s for s in steps if s["kind"].startswith("sweep-")]
    for var in _vars_used(tree):
        vals = set()
        for st in sweeps:
            if st["kind"] == f"sweep-{var}":
                try:
                    vals.add(eval_prog(tree, st["inputs"]))
                except Exception:
                    pass
        if len(vals) > 1:
            live.add(var)
    return live


def _check_priority(candidate):
    """Run the fit-back gate on a priority candidate (an expr tree).
    Returns (verdict, reason, report). Verdict is PASS or FAIL, or one
    of FITS_BUT_UNCHANGED / FITS_BUT_EQUIVALENT (counted as FAIL for
    promotion)."""
    report = {"slot": "priority", "checks": []}

    def fail(reason, detail=""):
        report["checks"].append((reason, detail))
        return ("FAIL", reason, report)

    steps = build_weight_set()
    orig = ORIGINAL_PRIORITY

    # --- Part A: same plugs ---
    # A5 first: an invalid tree cannot be evaluated or compared.
    if not _tree_ok(candidate):
        return fail("A5", "candidate tree has an invalid node "
                          "(e.g. Pow exponent out of range 0..4, "
                          "or a Call with the wrong arity)")
    # --- Trivial checks (design section 5.1) ---
    if normalize(candidate) == normalize(orig):
        return fail("FITS_BUT_UNCHANGED",
                    "candidate is the original after tidy-up")
    cand_vars = _vars_used(candidate)
    orig_vars = _vars_used(orig)
    if not cand_vars <= orig_vars:
        return fail("A2", f"candidate uses new variables: "
                          f"{sorted(cand_vars - orig_vars)}")
    live = _live_vars(orig, steps)
    # A3: every live variable must still move the candidate's answer.
    for var in sorted(live):
        sweep_vals = set()
        for st in steps:
            if st["kind"] == f"sweep-{var}":
                try:
                    sweep_vals.add(eval_prog(candidate, st["inputs"]))
                except Exception:
                    pass
        if len(sweep_vals) <= 1:
            return fail("A3", f"dropped live variable `{var}`")
    report["checks"].append(("A", "pass"))

    # --- Part B: same kind of output ---
    evals = _eval_all(candidate, steps)
    for st, v, err in evals:
        if err is not None:
            return fail("B1", f"evaluation failed on {st['inputs']}: {err}")
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return fail("B1", f"non-finite output on {st['inputs']}: {v}")
    # B3: no new ties on ordered pairs (design section 2, B3).
    for b1 in BOUNTY_LADDER:
        for b2 in BOUNTY_LADDER:
            if b1 <= b2:
                continue
            o1 = eval_prog(orig, {"bounty": b1, "avg_cost": COST_BASELINE})
            o2 = eval_prog(orig, {"bounty": b2, "avg_cost": COST_BASELINE})
            if o1 != o2:
                c1 = eval_prog(candidate, {"bounty": b1, "avg_cost": COST_BASELINE})
                c2 = eval_prog(candidate, {"bounty": b2, "avg_cost": COST_BASELINE})
                if c1 == c2:
                    return fail("B3", "candidate ties bounty values the "
                                      "original distinguishes")
    report["checks"].append(("B", "pass"))

    # --- Degenerate checks (design section 5.3) ---
    vals = [v for _, v, _ in evals]
    if len(set(vals)) == 1:
        return fail("DEGENERATE_CONSTANT",
                    "candidate returns the same value on every input")
    mean = sum(vals) / len(vals)
    if max(vals) - min(vals) <= FLAT_PCT * max(1.0, abs(mean)):
        return fail("DEGENERATE_FLAT",
                    "candidate's answers barely vary across inputs")
    # FITS_BUT_EQUIVALENT: agrees with the original within tolerance on
    # every step, including held-out ones.
    if all(abs(c - eval_prog(orig, st["inputs"])) <= EQUIV_TOL
           for st, c, _ in evals):
        return fail("FITS_BUT_EQUIVALENT",
                    "candidate is numerically the original everywhere")

    # --- Part C: the model still works with it ---
    # C1 (improve mode): ordering preserved on declared ordered pairs.
    for b1 in BOUNTY_LADDER:
        for b2 in BOUNTY_LADDER:
            if b1 <= b2:
                continue
            c1 = eval_prog(candidate, {"bounty": b1, "avg_cost": COST_BASELINE})
            c2 = eval_prog(candidate, {"bounty": b2, "avg_cost": COST_BASELINE})
            if not c1 > c2:
                return fail("C1", "ordering broken: higher bounty does not "
                                  "give higher priority")
    for c1 in COST_LADDER:
        for c2 in COST_LADDER:
            if c1 >= c2:
                continue
            v1 = eval_prog(candidate, {"bounty": BOUNTY_BASELINE, "avg_cost": c1})
            v2 = eval_prog(candidate, {"bounty": BOUNTY_BASELINE, "avg_cost": c2})
            if not v1 > v2:
                return fail("C1", "ordering broken: lower cost does not "
                                  "give higher priority")
    # C2 invariants (design section 6a).
    for c in COST_LADDER:
        if not eval_prog(candidate, {"bounty": 0, "avg_cost": c}) <= 0:
            return fail("C2", "zero bounty with positive cost is not "
                              "non-positive")
    # C1's sweeps already cover "rises with bounty" and "falls with
    # cost" on the ladders; C2's zero-bounty check is the third invariant.
    report["checks"].append(("C1-C2", "pass"))

    # C3: whole-model test.
    # C3a: the original tree is faithful to the priority formula
    # (bounty - avg_cost), i.e. splicing the original back gives
    # bit-for-bit the same output (design section 10, step 3).
    for st, _, _ in evals:
        b, c = st["inputs"]["bounty"], st["inputs"]["avg_cost"]
        tree_val = eval_prog(orig, {"bounty": b, "avg_cost": c})
        if tree_val != b - c:
            return fail("C3", "original tree does not match the priority formula")
    # C3b: short fixed-seed mini-run with the candidate substituted.
    ok, detail = _mini_run_priority(candidate)
    if not ok:
        return fail("C3", detail)
    report["checks"].append(("C3", "pass"))

    # Report excludes held-out steps (design section 4.3).
    report["visible_steps"] = [s for s in steps if not s["held_out"]]
    report["held_out_count"] = sum(1 for s in steps if s["held_out"])
    return ("PASS", "all parts pass", report)


class CandidateMarket(Marketplace):
    """A Marketplace whose profit() evaluates a candidate priority tree
    instead of bounty - avg_cost. Used only for the C3 mini-run, on a
    fresh instance that is thrown away."""

    def __init__(self, candidate_tree):
        super().__init__()
        self.candidate_tree = candidate_tree

    def profit(self, bounty, seq):
        avg = self.avg_cost(seq)
        return eval_prog(self.candidate_tree,
                         {"bounty": bounty, "avg_cost": avg})


def _mini_run_priority(candidate, rounds=3, seed=11):
    """Short fixed-seed mini-run of the marketplace loop with the
    candidate profit substituted. Returns (ok, detail). The candidate's
    mean champion bounty must not fall below the original's by more
    than GLOBAL_TOL."""
    probes = build_probes()

    def run(market):
        bank = MacroBank(cap=8, prefix="CRUNCH")
        rng = random.Random(seed)
        base = BASES["m0"]
        bounties = []
        for rno in range(1, rounds + 1):
            micro_vars, micro_champ = micro_phase(base, probes, rng, rno,
                                                  bank, market)
            macro_vars, macro_champ = macro_phase(probes, bank, market)
            champ = macro_champ if macro_champ is not None else micro_champ
            if champ is not None:
                bounties.append(champ["bounty"])
                base = ((champ["seq"][0],) if macro_champ is not None
                        else tuple(champ["seq"]))
        return bounties

    orig_b = run(Marketplace())
    cand_b = run(CandidateMarket(candidate))
    if not cand_b:
        return False, "mini-run produced no champion"
    if not orig_b:
        return False, "original mini-run produced no champion (harness fault)"
    mean_o = sum(orig_b) / len(orig_b)
    mean_c = sum(cand_b) / len(cand_b)
    if mean_c < mean_o - GLOBAL_TOL:
        return False, (f"mini-run mean champion bounty {mean_c:.2f} fell "
                       f"below the original's {mean_o:.2f} by more than "
                       f"{GLOBAL_TOL}")
    return True, f"mini-run mean bounty {mean_c:.2f} vs original {mean_o:.2f}"


# --------------------------------------------------------------------------
# M0 slot: move-list replacement (design sections 3.2, 5.7, 6b)
# --------------------------------------------------------------------------
def _check_m0(candidate_seq):
    """Run the fit-back gate on an M0 candidate (a tuple/list of move
    names). Returns (verdict, reason, report). The existing forward +
    alive gate runs first; fit-back never runs on a list it rejects."""
    report = {"slot": "M0", "checks": []}

    def fail(reason, detail=""):
        report["checks"].append((reason, detail))
        return ("FAIL", reason, report)

    # Part A: every move must be real (MutationFunction enforces this).
    try:
        cand = MutationFunction(seq=tuple(candidate_seq), label="fitback",
                                parent="fitback")
    except ValueError as e:
        return fail("A", str(e))
    orig = MutationFunction(seq=tuple(BASES["m0"]), label="orig", parent="orig")
    report["checks"].append(("A", "pass"))

    # Existing gate first: forward + alive on the anchors.
    probes = build_probes()
    per_anchor = {}
    for p in ANCHORS:
        t = test_variant(cand, probes[p], PROBE_TEST_SEEDS[p])
        per_anchor[p] = t
    if not all(t["pass"] for t in per_anchor.values()):
        return fail("GATE", "existing forward + alive gate rejects this "
                            "list; fit-back does not run on it")
    # The original must pass every anchor the candidate is judged on.
    orig_per = {}
    for p in ANCHORS:
        orig_per[p] = test_variant(orig, probes[p], PROBE_TEST_SEEDS[p])
    if not all(orig_per[p]["pass"] for p in ANCHORS):
        return fail("GATE", "original M0 does not pass an anchor (harness fault)")
    report["checks"].append(("GATE", "pass"))

    # FITS_BUT_UNCHANGED: same list as the original (after dropping
    # moves that change nothing on every anchor).
    if tuple(candidate_seq) == tuple(BASES["m0"]):
        return fail("FITS_BUT_UNCHANGED", "candidate list is the original")

    # DEAD_MOVE (design section 5.7): a move the run stops at on EVERY
    # anchor has no legal site anywhere.
    stopped_moves = [t["stopped_at"][1] for t in per_anchor.values()
                     if t["stopped"] and t["stopped_at"]]
    for m in set(stopped_moves):
        if all(t["stopped"] and t["stopped_at"]
               and t["stopped_at"][1] == m for t in per_anchor.values()):
            return fail("DEAD_MOVE", f"move {m} has no legal site on any "
                                     "anchor and cuts off the moves after it")
    # BLOATED (design section 5.7): final node count over 1.5x start.
    for p in ANCHORS:
        tr = cand.apply(probes[p], random.Random(PROBE_TEST_SEEDS[p]))
        start = node_count(probes[p].equation)
        final = node_count(tr["states"][-1])
        if final > BLOAT_FACTOR * start:
            return fail("BLOATED", f"{p}: final {final} nodes is over "
                                   f"{BLOAT_FACTOR}x the starting {start}")
    report["checks"].append(("DEAD_MOVE/BLOATED", "pass"))

    # C2: the result keeps the starting equation's numeric value.
    for p in ANCHORS:
        tr = cand.apply(probes[p], random.Random(PROBE_TEST_SEEDS[p]))
        start_tree = probes[p].equation
        final_tree = tr["states"][-1]
        for env in ANCHOR_INPUTS:
            v0 = eval_prog(start_tree, env)
            v1 = eval_prog(final_tree, env)
            if abs(v0 - v1) > 1e-9:
                return fail("C2", f"{p}: value changed on {env}: "
                                  f"{v0} -> {v1}")
    report["checks"].append(("C2-value", "pass"))

    # C3: short fixed-seed mini-run with the candidate as the base.
    ok, detail = _mini_run_m0(cand)
    if not ok:
        return fail("C3", detail)
    report["checks"].append(("C3", "pass"))
    return ("PASS", "all parts pass", report)


def _mini_run_m0(candidate, rounds=2, seed=11):
    """Short fixed-seed mini-run with the candidate as the base line.
    Returns (ok, detail)."""
    probes = build_probes()
    orig = MutationFunction(seq=tuple(BASES["m0"]), label="orig", parent="orig")

    def run(base):
        rng = random.Random(seed)
        champ_bounties = []
        cur = base
        for rno in range(1, rounds + 1):
            # run_round returns (round_dict, champ, champ6). champ is
            # the PROBE_ORDER champion (includes the C6b wall probe,
            # which M0 does not pass); champ6 is the 8-probe gate
            # champion (PROBE_ORDER_6: SYNTH..E2), which is the
            # documented gate. Use champ6.
            rd, champ, champ6 = run_round("fitback", cur, probes, rng, rno)
            use = champ6 if champ6 is not None else champ
            if use is not None:
                champ_bounties.append(test_on_all(use, probes)["total_bounty"])
                cur = use
        return champ_bounties

    orig_b = run(orig)
    cand_b = run(candidate)
    if not cand_b:
        return False, "mini-run produced no champion"
    if not orig_b:
        return False, "original mini-run produced no champion (harness fault)"
    mean_o = sum(orig_b) / len(orig_b)
    mean_c = sum(cand_b) / len(cand_b)
    if mean_c < mean_o - GLOBAL_TOL:
        return False, (f"mini-run mean champion bounty {mean_c:.2f} fell "
                       f"below the original's {mean_o:.2f} by more than "
                       f"{GLOBAL_TOL}")
    return True, f"mini-run mean bounty {mean_c:.2f} vs original {mean_o:.2f}"


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def fitback_check(slot, candidate):
    """Check a candidate against a slot. slot is 'priority' (candidate
    is an expr tree) or 'M0' (candidate is a move-list). Returns
    (verdict, reason, report)."""
    if slot == "priority":
        return _check_priority(candidate)
    if slot == "M0":
        return _check_m0(candidate)
    raise ValueError(f"unknown slot: {slot!r}")
