#!/usr/bin/env python3
"""One engine per lifted equation.

Same shape as the priority engine: variants of a sequence, the real
moves, the real check (forward and alive), the real marketplace
(least total wins). Extra gate: the rewritten equation must still
equal the original formula. A change that runs but changes the number
is refused.

Engines: price, profit, total, calc2. Physics is not here.
Three rounds, six variants, seed 11. New file. The shipped loops
are not modified.

Usage: PYTHONHASHSEED=0 python3 run_gained_engines.py
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from detectors import assess_trace
from expr import render
from fastmoves import apply_sequence_fast
from gained_equations import EQUATIONS, _val
from marketplace import Marketplace
from mutation import SEED_M0, point_edit

RESULTS = os.path.join(HERE, "gained_engines_results.json")
ROUNDS = 3
VARIANTS = 6
SEED = 11
VALUE_TRIALS = 12


def value_holds(eq, formula, names, trials, seed):
    rng = random.Random(seed)
    for _ in range(trials):
        env = {n: rng.randint(-5, 5) for n in names}
        try:
            got = _val(eq, env)
        except Exception:
            return False
        if got != formula(env):
            return False
    return True


def evaluate_seq(seq, eq, formula, names, seed):
    tr = apply_sequence_fast(eq, list(seq), random.Random(seed),
                             track_idx=True, illegal="skip",
                             hard_stop=True, render_states=True)
    a = assess_trace(tr, list(seq))
    final = tr["states"][-1]
    holds = value_holds(final, formula, names, VALUE_TRIALS, seed + 17)
    return {
        "seq": tuple(seq),
        "pass": bool(a["pass"]),
        "holds": holds,
        "gate": bool(a["pass"]) and holds,
        "bounty": a["bounty"],
        "distinct": a["distinct"],
        "kill": bool(a["kill"]),
        "changed": final != eq,
        "final": render(final),
    }


def run_engine(name, build, formula, probes_names, rng):
    clone = build()
    eq = clone.equation
    market = Marketplace()
    base = tuple(SEED_M0)
    rounds = []
    start = render(eq)
    for rno in range(1, ROUNDS + 1):
        variants = [point_edit(base, rng) for _ in range(VARIANTS)]
        scored = []
        for seq in variants:
            row = evaluate_seq(seq, eq, formula, probes_names, SEED + rno)
            market.record(seq)
            row["total"] = round(market.total(row["bounty"], seq), 4)
            scored.append(row)
        ok = [r for r in scored if r["gate"]]
        ok.sort(key=lambda r: (r["total"], -r["distinct"], len(r["seq"])))
        champ = ok[0] if ok else None
        if champ is not None:
            base = champ["seq"]
        rounds.append({
            "round": rno,
            "tried": len(scored),
            "through": len(ok),
            "champion": list(champ["seq"]) if champ else None,
            "total": champ["total"] if champ else None,
            "changed": bool(champ["changed"]) if champ else False,
            "holds": bool(champ["holds"]) if champ else False,
        })
        tag = list(champ["seq"]) if champ else None
        print(f"  {name} round {rno}: {len(ok)}/{len(scored)} through  {tag}",
              flush=True)
    last = evaluate_seq(tuple(base), eq, formula, probes_names, SEED)
    return {
        "engine": name,
        "start": start,
        "rounds": rounds,
        "ended_on": list(base),
        "final_equation": last["final"],
        "value_held": last["holds"],
        "prices": market.snapshot(),
    }


def main():
    names = {
        "price": ["base", "usage", "step"],
        "profit": ["bounty", "cost"],
        "total": ["bounty", "cost"],
        "calc2": ["res", "passed", "shrink"],
    }
    rng = random.Random(SEED)
    out = {"seed": SEED, "rounds": ROUNDS, "variants": VARIANTS, "engines": []}
    for key, (build, formula) in EQUATIONS.items():
        print(key)
        out["engines"].append(run_engine(key, build, formula, names[key], rng))
    json.dump(out, open(RESULTS, "w"), indent=1)
    print("wrote", RESULTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
