#!/usr/bin/env python3
"""Product checks. New file. Does not edit the engines.

Math's product is a mutation sequence. It counts only if physics
grades it strictly higher than the current physics champion.

Code's product is a rewritten program. It counts only if two things
hold: the code gate (behavior and scope) passes, and a math sequence
paired with it gets a cleaner physics grade. The code rewrite does
not edit the math sequence. The pairing is the rule: code is not a
product on its own. It is a product only when the equation side it
is supposed to help actually got better on physics.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from code_abc_tournament import code_gate, code_micro_candidates
from mutation import DONOR_D0
from phys_abc_tournament import phys_base_for_seed, phys_micro_candidates
from phys_grade import grade_sequence
from run_engine_g import build_code7
from run_engine_p import build_phys7


def physics_champion(seed=11):
    probes, expected = build_phys7()
    base = phys_base_for_seed(seed, probes, expected)
    graded = grade_sequence(base, probes, expected)
    return probes, expected, graded


def math_counts(seq, champ_grade, probes, expected):
    """A math product counts only if physics grades it higher."""
    graded = grade_sequence(tuple(seq), probes, expected)
    if not graded["gate"] or graded["grade"] is None:
        return {"counts": False, "why": "physics gate failed", "grade": None}
    if graded["grade"] > champ_grade:
        return {"counts": True, "why": "physics grade rose",
                "grade": graded["grade"]}
    if graded["grade"] == champ_grade:
        return {"counts": False, "why": "tied the physics champion",
                "grade": graded["grade"]}
    return {"counts": False, "why": "physics grade fell",
            "grade": graded["grade"]}


def code_counts(base_prog, cand, math_results):
    """A code product counts only if its gate passes and at least one
    paired math sequence raised the physics grade.

    math_results is a list of math_counts dicts already computed, so
    the physics grade is not re-run per code candidate.
    """
    ok, why = code_gate(base_prog, cand)
    if not ok:
        return {"counts": False, "why": why, "math": None}
    raised = [r for r in math_results if r["counts"]]
    if raised:
        return {"counts": True, "why": "gate passed and math raised physics",
                "math": raised[0]["grade"]}
    if not math_results:
        return {"counts": False, "why": "gate passed, no math sequence to check",
                "math": None}
    return {"counts": False,
            "why": "gate passed, math did not raise the physics grade",
            "math": math_results[0]["grade"]}


def main():
    probes, expected, champ = physics_champion(11)
    print(f"physics champion grade {champ['grade']}  seq len {len(champ['seq'])}")

    rng = random.Random(11)
    math_seqs = [tuple(champ["seq"])]
    math_seqs += [tuple(s) for s in phys_micro_candidates(
        champ["seq"], DONOR_D0, rng, k=4)]
    seen, math_results = set(), []
    for seq in math_seqs:
        if seq in seen:
            continue
        seen.add(seq)
        rec = math_counts(seq, champ["grade"], probes, expected)
        rec["seq"] = seq
        math_results.append(rec)
        print(f"  math len {len(seq)}  {rec['why']}  grade {rec['grade']}")
    print(f"{sum(r['counts'] for r in math_results)} of {len(math_results)} "
          f"math products counted")

    code_base = build_code7()["CODE1"].equation
    cands = code_micro_candidates(code_base, rng, k=4)
    print(f"code candidates {len(cands)}")
    counted = 0
    for i, cand in enumerate(cands):
        rec = code_counts(code_base, cand, math_results)
        counted += rec["counts"]
        print(f"  code {i}  {rec['why']}")
    print(f"{counted} of {len(cands)} code products counted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
