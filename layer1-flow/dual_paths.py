#!/usr/bin/env python3
"""Checkpoint vs scorched earth. The winner of the face-off is the
only one allowed onto layer 2. Separate from the brute-force prune."""
import os
import random
import sys

sys.path.insert(0, "/workspace/mutagen")
os.chdir("/workspace/mutagen")

from abc_tournament import _drop_one_variants, evaluate_candidate
from calc_abc_tournament import calc_gate_from_eval
from moves import DRAW_BANK
from mutation import SEED_M0, point_edit
from run_design_b import build_probes
from run_engine_e import build_calc7, evaluate_calc, rank_calc

CALC = ("DERIV_EXPAND", "DERIV_MERGE", "DERIV_LIFT", "MACRO13", "MACRO14")
DUAL_BANK = DRAW_BANK

# The sequence that already cleared algebra and calculus.
VIABLE = (
    "EXPAND_POW", "DISTRIBUTE", "BRANCH_HOIST", "EXPAND_SQUARE",
    "MACRO13", "MACRO4", "MACRO10", "EXP_POW", "MACRO13",
)
# The cut that failed: dropping a MACRO13. Checkpoint must not retry it.
FAIL_DROP = "MACRO13"
N_FRESH = 40


def grade(seq, math, calc):
    ev = evaluate_candidate(seq, math)
    calc_ev = evaluate_calc(seq, calc)
    ok, why = calc_gate_from_eval(calc_ev)
    return {
        "seq": tuple(seq),
        "math": bool(ev["gate_pass"]),
        "calc": bool(ok),
        "why": why,
        "calc_ev": calc_ev,
    }


def better(a, b):
    """Layer-2 face-off. Both must still run on algebra. Then the
    calculus yardstick. A pass beats a fail."""
    if a["math"] != b["math"]:
        return a if a["math"] else b
    if a["calc"] != b["calc"]:
        return a if a["calc"] else b
    return a if rank_calc(a["calc_ev"]) <= rank_calc(b["calc_ev"]) else b


def checkpoint_branch(math, calc):
    """Different branch of the viable sequence. Skip the cut that failed."""
    seen = set()
    cands = []
    for cand in _drop_one_variants(VIABLE, k=len(VIABLE)):
        t = tuple(cand)
        if t == VIABLE or t in seen:
            continue
        seen.add(t)
        # which move left
        dropped = []
        left = list(t)
        for m in VIABLE:
            if m in left:
                left.remove(m)
            else:
                dropped.append(m)
        if dropped == [FAIL_DROP]:
            continue
        row = grade(t, math, calc)
        row["dropped"] = dropped
        if row["math"]:
            cands.append(row)
    if not cands:
        return None
    best = cands[0]
    for row in cands[1:]:
        best = better(best, row)
    return best


def fresh_edit(rng):
    """A brand new sequence, grown from the seed, moves from the dual bank."""
    seq = list(SEED_M0)
    for _ in range(rng.randint(1, 4)):
        child = list(point_edit(seq, rng))
        if not child:
            child = [rng.choice(DUAL_BANK)]
        i = rng.randrange(len(child))
        child[i] = rng.choice(DUAL_BANK)
        seq = child
    return tuple(seq)


def scorched(math, calc, rng):
    seen = {tuple(SEED_M0), VIABLE}
    rows = []
    tries = 0
    while len(rows) < N_FRESH and tries < N_FRESH * 20:
        tries += 1
        seq = fresh_edit(rng)
        if seq in seen:
            continue
        seen.add(seq)
        rows.append(grade(seq, math, calc))
    live = [r for r in rows if r["math"]]
    pool = live or rows
    best = pool[0]
    for row in pool[1:]:
        best = better(best, row)
    return best, rows


def main():
    math = build_probes()
    calc = build_calc7()
    rng = random.Random(7)
    print("checkpoint: viable sequence, different branch, not the failed cut")
    ck = checkpoint_branch(math, calc)
    if ck is None:
        print("  no other branch still runs")
    else:
        print(f"  dropped {ck['dropped']}")
        print(f"  algebra {ck['math']}  calc {ck['calc']}  "
              f"score {ck['calc_ev']['calc_score']:.3f}  {ck['why'] or ''}")
        print(f"  {list(ck['seq'])}")
    print("scorched earth: new sequences from the seed")
    sc, rows = scorched(math, calc, rng)
    n_both = sum(1 for r in rows if r["math"] and r["calc"])
    n_math = sum(1 for r in rows if r["math"])
    print(f"  field {len(rows)}  algebra {n_math}  both {n_both}")
    print(f"  best algebra {sc['math']}  calc {sc['calc']}  "
          f"score {sc['calc_ev']['calc_score']:.3f}  clean "
          f"{sc['calc_ev']['deriv_resolved']:.2f}  {sc['why'] or ''}")
    print(f"  {list(sc['seq'])}")
    print("face-off")
    if ck is None:
        winner, name = sc, "scorched earth"
    else:
        winner = better(ck, sc)
        name = "checkpoint" if winner is ck else "scorched earth"
    if winner["math"] and winner["calc"]:
        print(f"  {name} passes to layer 2")
        print(f"  {list(winner['seq'])}")
    else:
        print(f"  {name} wins the face-off but does not clear layer 2")
        print(f"  algebra {winner['math']}  calc {winner['calc']}  "
              f"{winner['why'] or ''}")
        print(f"  {list(winner['seq'])}")


if __name__ == "__main__":
    main()
