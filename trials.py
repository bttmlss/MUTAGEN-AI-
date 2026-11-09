#!/usr/bin/env python3
"""Restart trial machinery: micro sandbox, macro real-time.

Flow (per the sketch):
  MICRO (sandbox), chain a -> b -> c with a b -> a failure loop:
    a (A-Doctor): generate K parallel mutation-function variants of
       the base (mix-and-match PEMDAS on the base sequence).
    b (B-Doctor): test each variant (forward + alive). Survivors are
       those that pass; each surviving COMPLEX variant counts 1
       toward bounty (count only -- see ledger.py).
    c: survivors. Zero survivors -> loop back to a (fresh batch), up
       to max_attempts; then micro STALLS.
  MACRO (real time), chain A -> B -> C with a B -> A failure loop
  and a C -> A dashed success loop:
    B IS micro C (key link, asserted): macro's first input set is
       exactly the micro survivors, no substitution.
    Each champion is MUTATED (point edit / crossover) and re-tested.
    C: the winner = the passing mutated champion that moved forward
       the most (most distinct states, then most changing steps,
       then earliest). No winner -> loop back to A (a fresh batch
       from the incumbent becomes the new B input), up to
       max_attempts; then macro STALLS.
    C -> A (success loop): the winner becomes the next round's
       incumbent base (loop-back, demonstrated by the demo's Round 2).

Competition lives ONLY here: B-Doctor survival selection + macro
champion re-competition ("which one wins again"). There is NO
separate rivalry system, no twin lineages, no got-beat, no fines,
no verdict (scope change 2026-11-03). The progress record only
counts qualifying transformations over cycles.
"""

import random

from detectors import test_variant
from mutation import MutationFunction, generate_batch, mutate


def _test_batch(variants, probe_clone, rng):
    """Test one batch; returns list of test dicts (with index)."""
    tests = []
    for i, v in enumerate(variants):
        seed = rng.randrange(1 << 30)
        t = test_variant(v, probe_clone, seed)
        t["index"] = i
        t["test_seed"] = seed
        tests.append(t)
    return tests


def _count_bounty(record, stage, tests, attempt):
    """Count 1 per passing COMPLEX variant. Returns the count earned."""
    earned = 0
    for t in tests:
        if t["pass"] and t["complex"] and t["bounty"] > 0:
            record.count(stage, "bounty",
                         detail=f"variant {t['variant']} complex+forward+alive",
                         key=(attempt, t["variant"]))
            earned += 1
    return earned


def micro_run(base_variant, probe_clone, rng, record, k=12,
              max_attempts=3, donor_seq=None, stage="micro",
              batch_fn=None):
    """Run the micro sandbox from base_variant. Returns
    (record_dict, survivor_variants). record_dict is JSON-serializable.
    batch_fn (test injection only) replaces generate_batch with the
    same call signature; production always uses generate_batch."""
    donor_seq = donor_seq if donor_seq is not None else base_variant.seq
    gen = batch_fn or generate_batch
    attempts = []
    fails = 0
    bounty_total = 0
    survivors = []
    survivor_variants = []
    stalled = False
    for attempt in range(1, max_attempts + 1):
        batch = gen(base_variant.seq, donor_seq, rng, k,
                    base_variant.label)
        tests = _test_batch(batch, probe_clone, rng)
        passing = [t for t in tests if t["pass"]]
        earned = _count_bounty(record, stage, tests, attempt)
        bounty_total += earned
        variant_by_label = {v.label: v for v in batch}
        att = {
            "attempt": attempt,
            "batch_size": len(batch),
            "batch": [v.seq for v in batch],
            "tests": tests,
            "survivors": [t["variant"] for t in passing],
            "bounty_count": earned,
        }
        attempts.append(att)
        if passing:
            survivors = [t["variant"] for t in passing]
            survivor_variants = [variant_by_label[t["variant"]] for t in passing]
            break
        fails += 1
    else:
        stalled = True
    record_dict = {
        "base": base_variant.label,
        "base_seq": list(base_variant.seq),
        "attempts": attempts,
        "survivors": survivors,
        "stalled": stalled,
        "fails": fails,
        "bounty_count": bounty_total,
    }
    return record_dict, survivor_variants


def pick_winner(passing_tests):
    """Macro winner: most distinct states, then most changing steps,
    then earliest. This is 'which one wins again' under forward+alive:
    the mutated champion that moved forward the most."""
    return max(passing_tests,
               key=lambda t: (t["distinct"], t["changing_steps"], -t["index"]))


def macro_run(micro_champions, incumbent_variant, probe_clone, rng,
              record, k=8, max_attempts=2, stage="macro",
              mutate_fn=None):
    """Run macro real-time. micro_champions = the micro survivors
    (KEY LINK: attempt 1's B input is exactly this set). Returns
    (record_dict, winner_variant or None). mutate_fn (test injection
    only) replaces mutate with the same call signature."""
    mut = mutate_fn or mutate
    key_link = {
        "macro_B_input_attempt1": [v.label for v in micro_champions],
        "micro_survivors": [v.label for v in micro_champions],
        "equal": True,  # by construction: attempt 1 mutates exactly these
    }
    attempts = []
    fails = 0
    bounty_total = 0
    winner = None
    winner_variant = None
    b_input = list(micro_champions)
    for attempt in range(1, max_attempts + 1):
        mutated = []
        for j, ch in enumerate(b_input):
            donor = b_input[(j + 1) % len(b_input)].seq if len(b_input) > 1 \
                else incumbent_variant.seq
            new_seq = mut(ch.seq, donor, rng)
            mutated.append(MutationFunction(
                seq=new_seq, label=f"{ch.label}~m{attempt}", parent=ch.label))
        tests = _test_batch(mutated, probe_clone, rng) if mutated else []
        passing = [t for t in tests if t["pass"]]
        earned = _count_bounty(record, stage, tests, attempt)
        bounty_total += earned
        variant_by_label = {v.label: v for v in mutated}
        att = {
            "attempt": attempt,
            "b_input": [v.label for v in b_input],
            "mutated": [v.seq for v in mutated],
            "tests": tests,
            "passing": [t["variant"] for t in passing],
            "winner": None,
            "bounty_count": earned,
        }
        if passing:
            w = pick_winner(passing)
            att["winner"] = w["variant"]
            winner = w
            winner_variant = variant_by_label[w["variant"]]
            attempts.append(att)
            break
        attempts.append(att)
        fails += 1
        if attempt < max_attempts:
            # B -> A failure loop: fresh batch from the incumbent
            # becomes the next attempt's B input. Its surviving
            # complex variants count like any micro survivors.
            fresh = generate_batch(incumbent_variant.seq,
                                   incumbent_variant.seq, rng, k,
                                   incumbent_variant.label)
            fresh_tests = _test_batch(fresh, probe_clone, rng)
            fresh_passing = [t for t in fresh_tests if t["pass"]]
            fresh_by_label = {v.label: v for v in fresh}
            earned_lb = _count_bounty(record, stage + "_loopback",
                                      fresh_tests, attempt)
            bounty_total += earned_lb
            b_input = [fresh_by_label[t["variant"]] for t in fresh_passing]
            attempts[-1]["loop_back_batch"] = {
                "batch_size": len(fresh),
                "survivors": [t["variant"] for t in fresh_passing],
                "bounty_count": earned_lb,
            }
    stalled = winner is None
    record_dict = {
        "key_link": key_link,
        "attempts": attempts,
        "winner": winner["variant"] if winner else None,
        "winner_seq": list(winner_variant.seq) if winner_variant else None,
        "stalled": stalled,
        "fails": fails,
        "bounty_count": bounty_total,
    }
    return record_dict, winner_variant
