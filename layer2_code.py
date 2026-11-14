#!/usr/bin/env python3
"""Layer 2 is coding. The calculus winner is the parent.

Checkpoint tries a different branch of that line, adding a code move.
Scorched earth throws the line out and grows a new sequence from the
seed. They face off. Only a sequence that still runs on algebra and
clears the coding gate (behavior and scope on all 7 probes) passes.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

from abc_tournament import evaluate_candidate
from layer1_repeat_round import regular_prune
from moves import DRAW_BANK
from mutation import SEED_M0, point_edit
from run_design_b import build_probes
from run_engine_g import CODE_ORDER, build_code7, evaluate_code, rank_code

CODE_MOVES = ("INLINE_LET", "EXTRACT_CSE", "BRANCH_HOIST", "BRANCH_FOLD")
CALC = ("DERIV_EXPAND", "DERIV_MERGE", "DERIV_LIFT", "MACRO13", "MACRO14")
DUAL_BANK = DRAW_BANK

# The sequence that cleared calculus.
PARENT = (
    "EXPAND_POW", "DISTRIBUTE", "EXPAND_SQUARE", "MACRO13",
    "MACRO4", "MACRO10", "EXP_POW", "MACRO13",
)
N_FIELD = 40


def clean_of(ev):
    """Fraction of coding probes that run, keep the answer, and keep scope."""
    n = 0
    for p in CODE_ORDER:
        row = ev["per"][p]
        if row["pass"] and row["behavior_ok"] and row["scope_ok"]:
            n += 1
    return n / float(len(CODE_ORDER))


def code_gate_from_eval(ev):
    """(ok, reason). Behavior and scope are reported before a plain miss."""
    bad_beh = [p for p in CODE_ORDER if not ev["per"][p]["behavior_ok"]]
    if bad_beh:
        return False, "behavior: " + ",".join(bad_beh)
    bad_scope = [p for p in CODE_ORDER if not ev["per"][p]["scope_ok"]]
    if bad_scope:
        return False, "scope: " + ",".join(bad_scope)
    failed = [p for p in CODE_ORDER if not ev["per"][p]["pass"]]
    if failed:
        return False, "probe_fail: " + ",".join(failed)
    return True, None


def grade(seq, math, code):
    ev = evaluate_candidate(seq, math)
    code_ev = evaluate_code(seq, code)
    ok, why = code_gate_from_eval(code_ev)
    return {
        "seq": tuple(seq),
        "math": bool(ev["gate_pass"]),
        "code": bool(ok),
        "clean": clean_of(code_ev),
        "why": why,
        "code_ev": code_ev,
    }


def better(a, b):
    """Coding face-off. Algebra must still run. A code pass beats a fail.
    Then the coding yardstick."""
    if a["math"] != b["math"]:
        return a if a["math"] else b
    if a["code"] != b["code"]:
        return a if a["code"] else b
    return a if rank_code(a["code_ev"]) <= rank_code(b["code_ev"]) else b


def dual_edit(seq, rng):
    """One point edit. The new move is drawn from the dual bank,
    so a code move has the same chance as an algebra move."""
    child = list(point_edit(seq, rng))
    if not child:
        return (rng.choice(DUAL_BANK),)
    child[rng.randrange(len(child))] = rng.choice(DUAL_BANK)
    return tuple(child)


def dual_field(parent, math, code, rng, n=N_FIELD):
    parent = tuple(parent)
    seen = {parent}
    field = []
    tries = 0
    while len(field) < n and tries < n * 50:
        tries += 1
        child = dual_edit(parent, rng)
        if child in seen:
            continue
        seen.add(child)
        field.append(child)
    rows = [grade(seq, math, code) for seq in field]
    live = [r for r in rows if r["math"]]
    live.sort(key=lambda r: (-r["clean"], -r["code"], r["seq"]))
    return rows, live


def fresh_edit(rng):
    seq = list(SEED_M0)
    for _ in range(rng.randint(1, 4)):
        child = list(point_edit(seq, rng))
        if not child:
            child = [rng.choice(DUAL_BANK)]
        i = rng.randrange(len(child))
        child[i] = rng.choice(DUAL_BANK)
        seq = child
    return tuple(seq)


def scorched(math, code, rng):
    seen = {tuple(SEED_M0), PARENT}
    rows = []
    tries = 0
    while len(rows) < N_FIELD and tries < N_FIELD * 20:
        tries += 1
        seq = fresh_edit(rng)
        if seq in seen:
            continue
        seen.add(seq)
        rows.append(grade(seq, math, code))
    live = [r for r in rows if r["math"]]
    pool = live or rows
    best = pool[0]
    for row in pool[1:]:
        best = better(best, row)
    return best, rows


def main():
    math = build_probes()
    code = build_code7()
    rng = random.Random(7)
    print(f"bank: {len(DUAL_BANK)} algebra moves, no calculus, no coding")
    print("parent (calculus winner)")
    parent = grade(PARENT, math, code)
    print(f"  algebra {parent['math']}  code {parent['code']}  "
          f"clean {parent['clean']:.2f}  {parent['why'] or ''}")
    print(f"field: {N_FIELD} variants of the parent")
    rows, live = dual_field(PARENT, math, code, rng)
    print(f"  algebra pass {len(live)}  coding pass "
          f"{sum(1 for r in rows if r['code'])}")
    print("top by coding, among those that still run on algebra:")
    for r in live[:8]:
        flag = " BOTH" if r["code"] else ""
        print(f"  clean {r['clean']:.2f}{flag}  {list(r['seq'])}")
    if not live:
        print("nobody ran on algebra")
        return
    champ = live[0]
    pruned, _scored = regular_prune(champ["seq"], math)
    print("regular prune of the top:")
    print("  in ", list(champ["seq"]))
    print("  out", list(pruned) if pruned else None)
    if champ["code"]:
        print("  field passed coding")
        if pruned:
            after = grade(tuple(pruned), math, code)
            print(f"  after prune: algebra {after['math']}  "
                  f"code {after['code']}  clean {after['clean']:.2f}  "
                  f"{after['why'] or ''}")
        return
    print("scorched earth: new sequences from the seed")
    sc, fresh = scorched(math, code, rng)
    print(f"  field {len(fresh)}  algebra {sum(1 for r in fresh if r['math'])}  "
          f"both {sum(1 for r in fresh if r['math'] and r['code'])}")
    print(f"  best clean {sc['clean']:.2f}  algebra {sc['math']}  "
          f"code {sc['code']}  {sc['why'] or ''}")
    print(f"  {list(sc['seq'])}")
    print("face-off")
    winner = better(champ, sc)
    name = "checkpoint" if winner is champ else "scorched earth"
    if winner["math"] and winner["code"]:
        print(f"  {name} passes layer 2")
    else:
        print(f"  {name} wins the face-off but does not clear coding")
        print(f"  algebra {winner['math']}  code {winner['code']}  "
              f"clean {winner['clean']:.2f}  {winner['why'] or ''}")
    print(f"  {list(winner['seq'])}")


if __name__ == "__main__":
    main()
