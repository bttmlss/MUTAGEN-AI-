#!/usr/bin/env python3
"""A mutated ranking rule is kept only when the tournament gets better.

The answer is allowed to change. The rule is refused if any score
drops. Scores are the rubric cells: micro and macro for math,
calculus, and code, plus whether the rule's pick was the best
real result in that cell (the net).

Higher is better on every cell. Physics is not scored.
"""
CELLS = [(engine, layer)
         for engine in ("math", "calculus", "code")
         for layer in ("micro", "macro")] + [("net", "pick")]


def decide(before, after):
    """Keep only when nothing fell and at least one cell rose."""
    worse = [c for c in before if after[c] < before[c]]
    better = [c for c in before if after[c] > before[c]]
    if worse:
        return False, "worse", worse
    if not better:
        return False, "same", []
    return True, "better", better


def grade_micro(row):
    if row is None or not row["gate"]:
        return 0.0
    return float(row["bounty"])


def grade_macro(row):
    if row is None or not row["gate"]:
        return 0.0
    return 1.0 / len(row["seq"])


def pick(rows, key):
    """Least key wins, among rows that passed. None if nobody passed."""
    ok = [r for r in rows if r["gate"]]
    if not ok:
        return None
    ok.sort(key=lambda r: (key(r), r["seq"]))
    return ok[0]


def net_hit(rows, chosen, grade):
    """1 if the chosen row is as good as the best real grade in rows."""
    if not rows:
        return 0.0
    best = max(grade(r) for r in rows)
    if chosen is None:
        return 1.0 if best == 0.0 else 0.0
    return 1.0 if grade(chosen) == best else 0.0


RULES = {
    "total": lambda r: (r["bounty"] + r["cost"],),
    "cost_heavy": lambda r: (r["bounty"] + 2.0 * r["cost"],),
    "bounty_heavy": lambda r: (2.0 * r["bounty"] + r["cost"],),
    "profit": lambda r: (-(r["bounty"] - r["cost"]),),
    "cheapest": lambda r: (r["cost"],),
}
BASELINE = "total"
