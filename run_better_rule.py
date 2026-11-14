#!/usr/bin/env python3
"""Try mutated ranking rules on a real short tournament.

Baseline is least total (bounty + cost). The mutations change that
answer: cost counts double, bounty counts double, rank by profit,
rank by cheapest. A mutation is kept only when no rubric cell drops
and at least one rises.

Cells: micro and macro for math, calculus, and code, and the net.
Two probes per engine. Seed 11. Physics is not run.

Usage: PYTHONHASHSEED=0 python3 run_better_rule.py
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from code_eval import behavior_ok, scope_ok
from detectors import assess_trace
from expr import Deriv, preorder_nodes
from fastmoves import apply_sequence_fast
from marketplace import Marketplace
from mutation import SEED_M0, point_edit, seed_probe_clones
from run_engine_e import build_calc7
from run_engine_g import build_code7
import better_rule as br

RESULTS = os.path.join(HERE, "better_rule_results.json")
VARIANTS = 4
SEED = 11


def _one(eq, seq, seed):
    tr = apply_sequence_fast(eq, list(seq), random.Random(seed),
                             track_idx=True, illegal="skip",
                             hard_stop=True, render_states=True)
    a = assess_trace(tr, list(seq))
    return bool(a["pass"]), a["bounty"], tr["states"][-1]


def evaluate(engine, seq, bundles):
    bounty = 0.0
    came = True
    if engine == "math":
        pairs = (("E0", 11), ("E1", 22))
        probes = bundles["math"]
        for name, seed in pairs:
            ok, b, _ = _one(probes[name].equation, seq, seed)
            bounty += b
            came = came and ok
    elif engine == "calculus":
        probes = bundles["calculus"]
        for name, seed in (("CALC1", 31), ("CALC2", 32)):
            ok, b, final = _one(probes[name].equation, seq, seed)
            bounty += b
            gone = not any(isinstance(n, Deriv) for _, n in preorder_nodes(final))
            came = came and ok and gone
    else:
        probes = bundles["code"]
        for name, seed in (("CODE1", 41), ("CODE5", 42)):
            eq = probes[name].equation
            ok, b, final = _one(eq, seq, seed)
            bounty += b
            bok, _ = behavior_ok(eq, final)
            sok, _ = scope_ok(final)
            came = came and ok and bok and sok
    return {"seq": tuple(seq), "gate": came, "bounty": bounty}


def _cost(rows):
    market = Marketplace()
    for row in rows:
        market.record(row["seq"])
    for row in rows:
        row["cost"] = market.avg_cost(row["seq"]) if row["seq"] else 0.0
    return rows


def _variants(base, rng):
    return [point_edit(tuple(base), rng) for _ in range(VARIANTS)]


def score_rule(name, micro, macro_rows):
    key = br.RULES[name]
    scores = {}
    hits = []
    for engine in ("math", "calculus", "code"):
        chosen_m = br.pick(micro[engine], key)
        scores[(engine, "micro")] = br.grade_micro(chosen_m)
        hits.append(br.net_hit(micro[engine], chosen_m, br.grade_micro))
        chosen_a = br.pick(macro_rows[engine], key)
        scores[(engine, "macro")] = br.grade_macro(chosen_a)
        hits.append(br.net_hit(macro_rows[engine], chosen_a, br.grade_macro))
    scores[("net", "pick")] = sum(hits) / len(hits)
    return scores


def main():
    bundles = {
        "math": seed_probe_clones(),
        "calculus": build_calc7(),
        "code": build_code7(),
    }
    rng = random.Random(SEED)
    base = tuple(SEED_M0)
    micro = {}
    for engine in ("math", "calculus", "code"):
        micro[engine] = _cost([evaluate(engine, seq, bundles) for seq in _variants(base, rng)])
        print(f"micro {engine}: {sum(r['gate'] for r in micro[engine])}/{len(micro[engine])} through",
              flush=True)

    board = {}
    kept = []
    for name in br.RULES:
        key = br.RULES[name]
        macro = {}
        for engine in ("math", "calculus", "code"):
            champ = br.pick(micro[engine], key)
            parent = champ["seq"] if champ else base
            child = random.Random(f"{SEED}:{name}:{engine}")
            macro[engine] = _cost([evaluate(engine, seq, bundles)
                                   for seq in _variants(parent, child)])
        board[name] = score_rule(name, micro, macro)
        print(name, {f"{a}/{b}": round(v, 3) for (a, b), v in board[name].items()},
              flush=True)

    before = board[br.BASELINE]
    decisions = []
    for name, after in board.items():
        if name == br.BASELINE:
            continue
        keep, why, cells = br.decide(before, after)
        decisions.append({"rule": name, "keep": keep, "why": why,
                          "cells": [f"{a}/{b}" for a, b in cells]})
        if keep:
            kept.append(name)
        print(f"{name}: {'KEPT' if keep else 'refused'} ({why})")

    out = {
        "baseline": br.BASELINE,
        "scores": {name: {f"{a}/{b}": v for (a, b), v in scores.items()}
                   for name, scores in board.items()},
        "decisions": decisions,
        "kept": kept,
    }
    json.dump(out, open(RESULTS, "w"), indent=1)
    print("kept:", kept or "none")
    print("wrote", RESULTS)
    return 0


if __name__ == "__main__":
    main()
