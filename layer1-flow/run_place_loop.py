#!/usr/bin/env python3
"""A few real rounds, written onto the place chart.

Each variant is a real edit of a real sequence, run through the real
machine. A move is marked only when both are true: that move changed
the equation on at least one probe, and the sequence came back out.

  math      forward and alive on E0 and E1
  calculus  forward and alive, and the derivative is gone, on CALC1 and CALC2
  code      forward and alive, same answers, still in scope, on CODE1 and CODE5
  physics   forward and alive, and the dimensions still match, on P1 and P2

Micro is the first edit. Macro edits the micro champion, and only a
micro sequence that came through is allowed to be that champion.
Three rounds. Seed 11.

Usage: PYTHONHASHSEED=0 python3 run_place_loop.py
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
from mutation import SEED_M0, point_edit, seed_probe_clones
from place_chart import PlaceChart
from run_engine_e import build_calc7
from run_engine_g import build_code7
from run_engine_p import build_phys7, dimension_of

RESULTS = os.path.join(HERE, "place_loop_results.json")
ROUNDS = 3
VARIANTS = 4
SEED = 11


def _one(eq, seq, seed):
    """One probe. Returns whether it passed, the final state, and the
    sequence indexes whose step actually changed the equation."""
    tr = apply_sequence_fast(eq, list(seq), random.Random(seed),
                             track_idx=True, illegal="skip",
                             hard_stop=True, render_states=True)
    a = assess_trace(tr, list(seq))
    worked = set()
    for step in tr["steps"]:
        if step.get("changed") and "idx" in step:
            worked.add(step["idx"])
    return bool(a["pass"]), tr["states"][-1], worked


def math_result(seq, probes):
    came, worked = True, set()
    for name, seed in (("E0", 11), ("E1", 22)):
        ok, _, w = _one(probes[name].equation, seq, seed)
        worked |= w
        came = came and ok
    return came, worked


def calc_result(seq, probes):
    came, worked = True, set()
    for name, seed in (("CALC1", 31), ("CALC2", 32)):
        ok, final, w = _one(probes[name].equation, seq, seed)
        worked |= w
        gone = not any(isinstance(n, Deriv) for _, n in preorder_nodes(final))
        came = came and ok and gone
    return came, worked


def code_result(seq, probes):
    came, worked = True, set()
    for name, seed in (("CODE1", 41), ("CODE5", 42)):
        eq = probes[name].equation
        ok, final, w = _one(eq, seq, seed)
        worked |= w
        bok, _ = behavior_ok(eq, final)
        sok, _ = scope_ok(final)
        came = came and ok and bok and sok
    return came, worked


def phys_result(seq, probes, expected):
    came, worked = True, set()
    for name, seed in (("P1", 51), ("P2", 52)):
        ok, final, w = _one(probes[name].equation, seq, seed)
        worked |= w
        dim = dimension_of(final)
        came = came and ok and dim is not None and dim == expected[name]
    return came, worked


def _result(engine, seq, bundles):
    if engine == "math":
        return math_result(seq, bundles["math"])
    if engine == "calculus":
        return calc_result(seq, bundles["calculus"])
    if engine == "code":
        return code_result(seq, bundles["code"])
    probes, expected = bundles["physics"]
    return phys_result(seq, probes, expected)


def _note(chart, seq, engine, layer, round_no, came, worked):
    for i, move in enumerate(seq):
        rec = chart.stamp(move, engine, layer, round_no=round_no)
        chart.through(rec["id"], came, i in worked)


def _show(rows):
    if not rows:
        return "(empty)"
    return ", ".join(f"{r['move']} {r['share']:.2f}" for r in rows)


def run():
    bundles = {
        "math": seed_probe_clones(),
        "calculus": build_calc7(),
        "code": build_code7(),
        "physics": build_phys7(),
    }
    chart = PlaceChart()
    rng = random.Random(SEED)
    engines = ("math", "calculus", "code", "physics")
    base = {name: tuple(SEED_M0) for name in engines}
    log = []
    for rno in range(1, ROUNDS + 1):
        for engine in engines:
            parent = base[engine]
            micro = [point_edit(parent, rng) for _ in range(VARIANTS)]
            micro_ok = []
            for seq in micro:
                came, worked = _result(engine, seq, bundles)
                _note(chart, seq, engine, "micro", rno, came, worked)
                if came:
                    micro_ok.append(seq)
            micro_champ = micro_ok[0] if micro_ok else parent
            macro = [point_edit(micro_champ, rng) for _ in range(VARIANTS)]
            macro_ok = []
            for seq in macro:
                came, worked = _result(engine, seq, bundles)
                _note(chart, seq, engine, "macro", rno, came, worked)
                if came:
                    macro_ok.append(seq)
            if macro_ok:
                base[engine] = macro_ok[0]
            elif micro_ok:
                base[engine] = micro_champ
            log.append({
                "round": rno, "engine": engine,
                "micro_through": len(micro_ok),
                "macro_through": len(macro_ok),
                "micro_tried": len(micro),
                "macro_tried": len(macro),
            })
            print(f"round {rno} {engine}: "
                  f"micro {len(micro_ok)}/{len(micro)} through, "
                  f"macro {len(macro_ok)}/{len(macro)} through",
                  flush=True)
    places = {}
    for engine in engines:
        for layer in ("micro", "macro"):
            rows = chart.chart(engine, layer)
            leaders = chart.leaders(engine, layer)
            rec = {
                "recommend": chart.recommend(engine, layer),
                "leaders": leaders,
                "chart": [{**r, "share": round(r["share"], 3)} for r in rows],
            }
            places[f"{engine}/{layer}"] = rec
            tag = rec["recommend"] if rec["recommend"] else (
                "tie: " + ", ".join(leaders) if leaders else None)
            print(f"{engine}/{layer}: {_show(rows)} -> {tag}")
    out = {"rounds": ROUNDS, "variants": VARIANTS, "seed": SEED,
           "probes": {"math": ["E0", "E1"], "calculus": ["CALC1", "CALC2"],
                      "code": ["CODE1", "CODE5"], "physics": ["P1", "P2"]},
           "log": log, "global_winner": chart.global_winner(),
           "places": places}
    json.dump(out, open(RESULTS, "w"), indent=1)
    print("global winner, not used by the chart:", chart.global_winner())
    print("wrote", RESULTS)
    return out


if __name__ == "__main__":
    run()
