#!/usr/bin/env python3
"""The exam is the rubric, not a made-up quiz.

Each question has three real sequences. Each sequence is run on math,
calculus, and code. Six cells are graded 1 to 10:

  math, first layer (did it pass, and how much)
  math, second layer (did it pass, and is it short)
  calculus, first layer (did the derivative come out)
  calculus, second layer (same, and is it short)
  code, first layer (does it still behave)
  code, second layer (same, and is it short)

The grade is the product of those six, from 1 to 1,000,000. The right
answer on a question is the sequence with the highest product. A net's
score is the average grade of the sequences it picks.
"""
import random

import numpy as np

from mutation import SEED_M0, point_edit, seed_probe_clones
from run_better_rule import evaluate
from run_engine_e import build_calc7
from run_engine_g import build_code7
from scorer_rubric import axis_grade


def _bundles():
    return {
        "math": seed_probe_clones(),
        "calculus": build_calc7(),
        "code": build_code7(),
    }


def grade_sequence(seq, bundles):
    """Six rubric cells, then their product.

    A cell that did not pass grades as 1, the bottom of the 1-to-10
    scale. A pass grades by how much it did, or by how short it is.
    """
    math = evaluate("math", seq, bundles)
    calc = evaluate("calculus", seq, bundles)
    code = evaluate("code", seq, bundles)
    length = 1.0 / len(seq) if seq else 0.0
    raw = [
        min(1.0, math["bounty"] if math["gate"] else 0.0),
        min(1.0, length if math["gate"] else 0.0),
        min(1.0, calc["bounty"] if calc["gate"] else 0.0),
        min(1.0, length if calc["gate"] else 0.0),
        min(1.0, code["bounty"] if code["gate"] else 0.0),
        min(1.0, length if code["gate"] else 0.0),
    ]
    grades = [axis_grade(x) for x in raw]
    product = 1
    for g in grades:
        product *= g
    return raw, product


def best_index(grades):
    return max(range(len(grades)), key=lambda i: (grades[i], -i))


def build_exam(n_items=6, seed=11):
    bundles = _bundles()
    rng = random.Random(seed)
    items = []
    for _ in range(n_items):
        seqs = [tuple(point_edit(tuple(SEED_M0), rng)) for _ in range(3)]
        raws, grades = [], []
        for seq in seqs:
            raw, grade = grade_sequence(seq, bundles)
            raws.append(raw)
            grades.append(grade)
        items.append({
            "cands": [np.asarray(r, dtype=float) for r in raws],
            "best": best_index(grades),
            "grades": grades,
        })
    return items


def rubric_score(net, exam):
    """Average rubric grade of the sequences this net picks."""
    total = 0.0
    for item in exam:
        scores = [net.score(c) for c in item["cands"]]
        pick = max(range(len(scores)), key=lambda i: (scores[i], -i))
        total += item["grades"][pick]
    return total / len(exam)


def ceiling(exam):
    """Average grade if every question's best sequence is picked."""
    return sum(max(item["grades"]) for item in exam) / len(exam)
