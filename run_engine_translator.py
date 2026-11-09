#!/usr/bin/env python3
"""Engine T — translator engine v1 (self-doctoring, generation chaining).

The translator engine specializes in the translation part of the code
(run_self_doctor_poc.py): it doctors functions by translating them to
equations, mutating, scoring by the doctor score, and translating back.

v1: generation chaining over the four verified PoC patients. Each generation
runs the PoC loop on the current initial equation; the champion's final
equation becomes the next generation's initial. Generations stop when one
fails verification; the best verified champion is kept.

Yardstick (2026-11-09, Adrian's correction): "make it run and not break",
not shrink. A generation is adopted iff behavior and scope hold and the
trace is forward+alive (pass). Best is the verified champion with the
highest bounty (count of forward-alive complex transformations). Shrink is
reported, not scored, and is no longer the stopping rule.

Soundness: every generation's champion is verified against the ORIGINAL
patient (behavior_ok, scope_ok, and the back-translation roundtrip, which
executes the generated Python against the original function). Each
generation preserves behavior on the patient inputs relative to the
previous generation, so the chain holds by transitivity.

Usage:
    python3 run_engine_translator.py               # all 4 patients, 3 gens
    python3 run_engine_translator.py raw_compact 2 # one patient, 2 gens
    python3 run_engine_translator.py --quick       # smoke: 1 seed, 2 rounds

New file only. No existing file is modified.
"""
import sys

import run_self_doctor_poc as poc
from run_self_doctor_poc import Patient, _compile_and_check, _patient_source
from run_self_doctor_poc import _roundtrip_ok, _run_patient, patients
from expr import node_count

MAX_GENERATIONS = 3
# New-layer bounty scale (2026-11-09, Adrian's call): 0, 0.5, 1. The
# assess_trace bounty was halved for the current layer (0, 0.25, 0.5), so
# the engine rescales it by 2x for this layer.
LAYER_BOUNTY_SCALE = 2


def run_generations(original, max_generations=MAX_GENERATIONS):
    """Chain doctoring generations for one patient. Returns (best, history)."""
    current = original
    best = None
    history = []
    for gen in range(1, max_generations + 1):
        winner = _run_patient(current)
        init_nodes = node_count(current.initial)
        verified = (
            winner["behavior_ok"] == 1.0
            and winner["scope_ok"] == 1.0
            and winner["pass"] == 1.0
            and _roundtrip_ok(original, winner)
        )
        shrank = winner["final_nodes"] < init_nodes
        layer_bounty = winner["bounty"] * LAYER_BOUNTY_SCALE
        history.append({
            "gen": gen, "init_nodes": init_nodes,
            "final_nodes": winner["final_nodes"],
            "doctor_score": winner["doctor_score"],
            "bounty": layer_bounty,
            "verified": bool(verified), "shrank": bool(shrank),
            "seed": winner["seed"], "seq": list(winner["seq"]),
        })
        if not verified:
            break
        if (best is None or layer_bounty > best["bounty"]
                or (layer_bounty == best["bounty"]
                    and winner["final_nodes"] < best["final_nodes"])):
            best = dict(winner)
            best["bounty"] = layer_bounty
        # Chain on while generations keep verifying (forward+alive); shrink
        # is no longer the stopping rule.
        current = Patient(
            name=original.name, initial=winner["expr"],
            inputs=original.inputs, seed_sequence=original.seed_sequence,
            translator=original.translator,
            parameters=original.parameters,
            output_scale=original.output_scale,
            preferred_sequence=(),
        )
    return best, history


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    quick = "--quick" in sys.argv
    if quick:
        poc.SEEDS = (11,)
        poc.ROUNDS = 2
    wanted = args[0] if args else None
    max_gens = int(args[1]) if len(args) > 1 else MAX_GENERATIONS
    for patient in patients():
        if wanted and patient.name != wanted:
            continue
        best, history = run_generations(patient, max_gens)
        print(f"\n=== {patient.name} (translator engine, {len(history)} generation(s)) ===")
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
            compile_status = f"no: {type(exc).__name__}: {exc}"
        print(f"  compile={compile_status}")
        print("  back-translated Python:")
        print(source.rstrip())


if __name__ == "__main__":
    main()
