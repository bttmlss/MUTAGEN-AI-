#!/usr/bin/env python3
"""Engine Shape — shape fitness engine v1 (self-doctoring, generation chaining).

The shape fitness part is shape_fitness.py. Its three metric functions
(raw_compact, raw_symmetry, preset_total) are already PoC patients, so
this engine chains generations over them with the same generation
machinery as the translator engine (imported, not duplicated).

Yardstick (2026-11-09, Adrian's correction): "make it run and not break",
not shrink. A generation is adopted iff behavior and scope hold and the
trace is forward+alive (pass). Best is the verified champion with the
highest bounty. New-layer bounty scale is 0, 0.5, 1.

Usage:
    python3 run_engine_shape.py            # all 3 patients, 3 gens
    python3 run_engine_shape.py raw_compact 2
"""
import sys

import run_self_doctor_poc as poc
from run_self_doctor_poc import _compile_and_check, _patient_source
from run_engine_translator import run_generations
from expr import node_count

SHAPE_PATIENTS = ("raw_compact", "raw_symmetry", "preset_total")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    wanted = args[0] if args else None
    max_gens = int(args[1]) if len(args) > 1 else 3
    patients = [p for p in poc.patients() if p.name in SHAPE_PATIENTS]
    for patient in patients:
        if wanted and patient.name != wanted:
            continue
        best, history = run_generations(patient, max_gens)
        print(f"\n=== {patient.name} (shape engine, {len(history)} generation(s)) ===")
        for h in history:
            print(f"  gen {h['gen']}: {h['init_nodes']} -> {h['final_nodes']} nodes, "
                  f"doctor_score={h['doctor_score']:.3f}, bounty={h['bounty']}, "
                  f"verified={h['verified']}, shrank={h['shrank']}, seed={h['seed']}")
        if best is None:
            print("  no verified champion; nothing adopted")
            continue
        orig_nodes = node_count(patient.initial)
        print(f"  total: {orig_nodes} -> {best['final_nodes']} nodes "
              f"(doctor_score={best['doctor_score']:.3f}, bounty={best['bounty']}, "
              f"seed={best['seed']})")
        source = _patient_source(patient, best)
        try:
            _compile_and_check(source, "doctored_" + patient.name)
            compile_status = "yes; zero unbound names"
        except Exception as exc:
            compile_status = f"NO: {exc}"
        print(f"  compile={compile_status}")


if __name__ == "__main__":
    main()
