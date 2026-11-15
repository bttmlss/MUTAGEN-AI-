#!/usr/bin/env python3
"""Inception-sandbox mutation rate (claude-prompt-inception.md).

A candidate equation (= a mutation-function move sequence) does not get
graded by itself. It is dropped into a small sandbox, the net spawns
variants of it for a fixed budget, and we count how many DISTINCT results
still run. That count is the mutation rate. Same sandbox, old equation,
the higher rate wins; ties do not replace.

Sandbox (identical for A and B except the starting equation):
  - one FRESH MovePickerPolicy, same seed, NO training inside
  - 3 sequences, up to 5 new picks each (net_picks_move.build_sequence,
    STOP allowed after the first pick, yardstick flag 'fat')
  - the net picks BEFORE anything is measured; its state sees only the
    base equation's stats (that is how the starting equation reaches the net)
  - the graded object is  equation + picks  (picks are APPENDED)
  - "still runs" = the existing gate (forward+alive on the 8 gate probes,
    abc_tournament.evaluate_candidate -> gate_pass). No new yardstick.
  - a result = the tuple of final trees over the 8 gate probes; a result
    counts once per sandbox (same tree twice = once).
  - rate = number of distinct results that still ran (0 if none)

New file only; nothing existing is edited.
Run:  PYTHONHASHSEED=0 python3 inception_rate.py
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from abc_tournament import evaluate_candidate, GATE_PROBES, macros_sig
from moves import VOCAB
from mutation import SEED_M0, MutationFunction
from net_picks_move import MovePickerPolicy, build_sequence, base_stats_of
from run_design_b import build_probes, PROBE_TEST_SEEDS
from expr import normalize

SANDBOX_SEED = 7          # policy init seed AND sampling seed, same in A and B
N_SEQUENCES = 100  # Step 4 (2026-11-13, Adrian's call): budget 200 -> 100; max repeats 199 -> 99, BAR 0.50 now needs 50 copies
MAX_NEW_PICKS = 5
YARDSTICK = "fat"
BATCH_N = 15              # random search stays small; the budget is the sequences
BATCH_SEED = 20261112


def results_key(full_seq, probes, cached_trees=None):
    """The result of one finished sequence: final tree on each gate probe.
    Level A (2026-11-14): when cached_trees (evaluate_candidate's
    final_trees) is given, reuse it instead of re-applying the sequence
    to all 8 gate probes. Callers without cached trees are unaffected."""
    if cached_trees is not None:
        return tuple(repr(cached_trees[p]) for p in GATE_PROBES)
    v = MutationFunction(seq=tuple(full_seq), label="inc")
    out = []
    for p in GATE_PROBES:
        tr = v.apply(probes[p], random.Random(PROBE_TEST_SEEDS[p]))
        out.append(repr(tr["states"][-1]))
    return tuple(out)


def _sandbox_rate_uncached(equation, probes, seed=SANDBOX_SEED):
    """Mutation rate of `equation`: distinct surviving results of
    equation + net picks, fixed budget, no training."""
    equation = tuple(equation)
    policy = MovePickerPolicy(seed=seed)            # fresh, untrained
    rng = random.Random(seed)
    stats = base_stats_of(equation, probes)         # base conditioning only
    seen, detail = set(), []
    for i in range(N_SEQUENCES):
        picks, _ = build_sequence(policy, stats, YARDSTICK,
                                  max_len=MAX_NEW_PICKS, rng=rng)
        full = equation + tuple(picks)              # APPEND: the graded object
        ev = evaluate_candidate(full, probes, label=f"inc{i}")
        status, counted = "crashed/stalled", False
        if ev["gate_pass"]:
            # Level A: reuse the final trees evaluate_candidate already built.
            key = results_key(full, probes, cached_trees=ev["final_trees"])
            if key in seen:
                status = "copy"
            else:
                seen.add(key)
                status, counted = "counted", True
        detail.append({"picks": picks, "gate_pass": ev["gate_pass"],
                       "status": status, "counted": counted})
    return len(seen), detail


_SANDBOX_CACHE = {}       # SPEED: pure function of (equation, probes, seed)


def sandbox_rate(equation, probes, seed=SANDBOX_SEED):
    """Memoised wrapper. Fresh policy + fresh Random(seed) + no training
    inside, so the same (equation, probes, seed) always gives the same
    (rate, detail). The fit-back loop re-scores the same sequences many
    times per generation; this makes repeats free."""
    key = (tuple(equation), seed, id(probes), N_SEQUENCES, MAX_NEW_PICKS,
           YARDSTICK, macros_sig())
    hit = _SANDBOX_CACHE.get(key)
    if hit is None:
        rate, detail = _sandbox_rate_uncached(equation, probes, seed)
        hit = (probes, rate, detail)
        _SANDBOX_CACHE[key] = hit
    return hit[1], [dict(d) for d in hit[2]]


def compare(current, candidate, probes):
    ra, da = sandbox_rate(current, probes)
    rb, db = sandbox_rate(candidate, probes)
    if ra == 0 and rb == 0:
        verdict = "stalled"
    elif rb > ra:
        verdict = "REPLACES"
    else:
        verdict = "no (tie)" if rb == ra else "no"
    return ra, rb, verdict, da, db


def find_better(current, probes, ra):
    """Small batch search for a sequence whose sandbox rate beats current."""
    rnd = random.Random(BATCH_SEED)
    best = None
    for _ in range(BATCH_N):
        cand = tuple(rnd.choice(VOCAB) for _ in range(rnd.randint(3, 5)))
        rb, _ = sandbox_rate(cand, probes)
        if rb > ra and (best is None or rb > best[1]):
            best = (cand, rb)
    return best


def main():
    probes = build_probes()
    current = SEED_M0
    ra0, _ = sandbox_rate(current, probes)
    print(f"current equation: {current}  ({ra0}/{N_SEQUENCES} = {100.0*ra0/N_SEQUENCES:.0f}%)")
    print(f"budget: {N_SEQUENCES} sequences, max {MAX_NEW_PICKS} new picks, "
          f"seed {SANDBOX_SEED}, no training, yardstick '{YARDSTICK}'\n")

    found = find_better(current, probes, ra0)
    cands = [("1 current equation itself", current),
             ("2 known staller", ("COMBINE_POW",))]
    if found:
        cands.append((f"3 batch find (rate {found[1]})", found[0]))
    for name, cand in cands:
        ra, rb, verdict, da, db = compare(current, cand, probes)
        print(f"[{name}] seq={cand}")
        print(f"   sandbox A {ra}/{N_SEQUENCES} ({100.0*ra/N_SEQUENCES:.0f}%)   "
              f"sandbox B {rb}/{N_SEQUENCES} ({100.0*rb/N_SEQUENCES:.0f}%)   "
              f"replaced: {verdict}")
        for tag, d in (("A", da), ("B", db)):
            for k, x in enumerate(d):
                print(f"     {tag}{k}: picks={x['picks']} gate={x['gate_pass']} {x['status']}")
    if not found:
        print(f"[3 batch find] none of {BATCH_N} random sequences beat "
              f"sandbox A rate {ra0}. Nothing raised the rate; rule not loosened.")

    # checks the prompt asks for
    r1 = compare(current, current, probes)
    r2 = compare(current, ("COMBINE_POW",), probes)
    assert r1[2] != "REPLACES", "current equation replaced itself: check is wrong"
    if r2[2] == "REPLACES":
        print("CHECK WRONG: a stalling sequence posted a higher rate")
        sys.exit(1)
    print("\nchecks: current does not replace itself; staller does not replace it.")


if __name__ == "__main__":
    main()
