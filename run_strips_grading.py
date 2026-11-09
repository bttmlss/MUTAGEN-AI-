#!/usr/bin/env python3
"""Strips grading: run every self-doctoring engine's champions through the
four strips (4-axis rubric) and report the grades.

Each strip is an axis graded 1 to 10 (scorer_rubric.py):
  A: bounty   (gate bounty / 7)
  B: transfer (fresh family + gate transfer score)
  C: shape    (balanced shape fitness / 100)
  D: shrink   (bloated probe shrink)
Combined grade = A * B * C * D (product, max 10,000).

What this measures: the champion SEQUENCES the engines found while
doctoring code, graded on how well they transform EQUATIONS. It is a
transfer test (does the code-doctoring taste transfer to the equation
domain?), not a grade of the doctored code itself — that is the doctor
score (behavior/scope/pass) and the golden tests.

The engines are re-run here (deterministic, ~seconds) so the champions
are fresh; the grading setup (probes, bloated, shapes, scorer) uses a
fixed seed so the grades are reproducible.

Usage:
    python3 run_strips_grading.py
Writes strips_grading_results.json.
"""
import json
import random

import run_self_doctor_poc as poc
from run_two_engine_fresh_bank import build_probes
from run_net_engine import Scorer, build_bloated
from run_transfer import TRAIN_BLOCKS, TRAIN_POOL, draw_shapes_by_block
from scorer_rubric import grade_sequence
from run_engine_translator import run_generations as run_gens_translator
from run_engine_expr_core import run_generations as run_gens_expr_core
from run_engine_expr_core import expr_core_patients

SHAPES_SEED = 20261109


def grade_all():
    probes = build_probes()
    bloated = build_bloated(probes)
    rng = random.Random(SHAPES_SEED)
    used = set()
    shapes = draw_shapes_by_block(rng, TRAIN_BLOCKS, 2, used, TRAIN_POOL)
    scorer = Scorer(shapes, probes)

    def grade(seq):
        return grade_sequence(list(seq), probes, bloated, scorer)

    results = {"shapes_seed": SHAPES_SEED, "engines": {}}

    # Baselines for context.
    results["baselines"] = {}
    for label, seq in (("M0", ("EXPAND_POW", "DISTRIBUTE", "COLLECT")),
                       ("empty", ())):
        g = grade(seq)
        results["baselines"][label] = {"seq": list(seq), "axes": g["axes"],
                                       "vector": g["vector"], "combined": g["combined"],
                                       "raw_strips": g["raw_strips"]}

    # Translator engine (4 PoC patients) and shape engine (3 shape patients)
    # share the translator's generation machinery.
    for engine_name, patient_names in (
        ("translator", ("raw_compact", "raw_symmetry", "preset_total", "norm_pow")),
        ("shape", ("raw_compact", "raw_symmetry", "preset_total")),
    ):
        results["engines"][engine_name] = {}
        for patient in poc.patients():
            if patient.name not in patient_names:
                continue
            best, _history = run_gens_translator(patient, 3)
            if best is None:
                results["engines"][engine_name][patient.name] = {"champion": None}
                continue
            g = grade(best["seq"])
            results["engines"][engine_name][patient.name] = {
                "seq": list(best["seq"]), "seed": best["seed"],
                "doctor_score": best["doctor_score"], "bounty": best["bounty"],
                "axes": g["axes"], "vector": g["vector"],
                "combined": g["combined"], "raw_strips": g["raw_strips"],
            }

    # Expression core engine (norm_deriv new + norm_pow baseline).
    results["engines"]["expr_core"] = {}
    for patient in expr_core_patients():
        best, _history = run_gens_expr_core(patient, 3)
        if best is None:
            results["engines"]["expr_core"][patient.name] = {"champion": None}
            continue
        g = grade(best["seq"])
        results["engines"]["expr_core"][patient.name] = {
            "seq": list(best["seq"]), "seed": best["seed"],
            "doctor_score": best["doctor_score"], "bounty": best["bounty"],
            "axes": g["axes"], "vector": g["vector"],
            "combined": g["combined"], "raw_strips": g["raw_strips"],
        }
    return results


def main():
    results = grade_all()
    json.dump(results, open("strips_grading_results.json", "w"), indent=2)
    print("=== baselines ===")
    for label, b in results["baselines"].items():
        print(f"  {label:8s} axes={b['vector']} combined={b['combined']} raw={b['raw_strips']}")
    for engine, patients in results["engines"].items():
        print(f"\n=== {engine} ===")
        for name, r in patients.items():
            if "seq" not in r or r["seq"] is None:
                print(f"  {name:14s} no champion")
                continue
            print(f"  {name:14s} axes={r['vector']} combined={r['combined']} "
                  f"raw={r['raw_strips']} (doctor={r['doctor_score']:.3f}, "
                  f"bounty={r['bounty']}, seed={r['seed']})")
            print(f"      seq={r['seq']}")


if __name__ == "__main__":
    main()
